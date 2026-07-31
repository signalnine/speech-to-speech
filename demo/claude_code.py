"""Dispatch coding tasks to Claude Code from the voice conversation.

The voice model (whatever the s2s backend is running) calls a `claude_code`
tool; this module runs `claude -p --output-format stream-json` in a background
thread and keeps the job's state so the browser can poll it.

**Why it's a job, not a call.** A voice turn budgets about a second. A Claude
Code run takes tens of seconds to many minutes, so dispatch has to return
immediately and the result gets spoken later. The realtime engine's tool-call
flow documents this shape: the assistant speaks a lead-in, the tool returns at
once, and the client injects the outcome as a fresh conversation item when it
lands.

**The boundary.** The model picks a *project name*, never a path. Names come
from `CLAUDE_CODE_ROOTS` and resolve to exactly one configured root, so no
string the model produces is ever joined onto a filesystem path. Unset roots
disable the feature outright, the same way a missing SERPER_API_KEY disables
search.
"""

import json
import logging
import os
import subprocess
import threading
import time
import uuid
from typing import Any, Optional

logger = logging.getLogger("s2s.claude_code")

# Voice context is small and the result is spoken aloud; a long summary wastes
# the model's window and takes forever to hear.
MAX_SUMMARY_CHARS = 1200
DEFAULT_TIMEOUT_S = 600.0
DEFAULT_MAX_JOBS = 20
# `plan` makes no edits. Dispatching writes by voice means acting on a
# transcript nobody proofread, so opting into that is deliberate, not default.
DEFAULT_PERMISSION_MODE = "plan"
PERMISSION_MODES = ("plan", "acceptEdits", "auto", "bypassPermissions", "manual", "dontAsk")

RUNNING = "running"
DONE = "done"
FAILED = "failed"
CANCELLED = "cancelled"
TIMEOUT = "timeout"


def load_projects(roots: str) -> dict[str, str]:
    """Parse `CLAUDE_CODE_ROOTS` into {project name -> absolute root}.

    Colon-separated absolute paths; each is keyed by its basename, which is
    what the model says out loud. Missing paths are dropped (a stale entry
    shouldn't take the whole feature down), but duplicate names raise: with
    two roots called "api" the model's choice would be silently arbitrary.
    """
    projects: dict[str, str] = {}
    for raw in (roots or "").split(":"):
        entry = raw.strip()
        if not entry:
            continue
        real = os.path.realpath(os.path.expanduser(entry))
        if not os.path.isdir(real):
            logger.warning("CLAUDE_CODE_ROOTS: skipping %s (not a directory)", entry)
            continue
        name = os.path.basename(entry.rstrip("/")) or os.path.basename(real)
        if name in projects:
            raise ValueError(
                f"CLAUDE_CODE_ROOTS has two projects named {name!r}; "
                "project names must be unique because the model selects by name."
            )
        projects[name] = real
    return projects


def resolve_project(name: str, projects: dict[str, str]) -> str:
    """Map a model-supplied project name to its root, or raise.

    Deliberately a dict lookup and nothing else. Anything path-shaped is
    rejected rather than normalised, so there is no join, no `..` handling,
    and no symlink question to get wrong.
    """
    candidate = (name or "").strip()
    if not candidate:
        raise ValueError("No project given. Say which project to work in.")
    if candidate not in projects:
        known = ", ".join(sorted(projects)) or "none configured"
        raise ValueError(f"Unknown project {candidate!r}. Available projects: {known}.")
    return projects[candidate]


def build_argv(
    *,
    claude_bin: str,
    task: str,
    workdir: str,
    permission_mode: str,
    model: Optional[str],
) -> list[str]:
    """Build the `claude` argv. Never a shell string: the task is one element,
    so shell metacharacters in a transcript stay inert text."""
    argv = [
        claude_bin,
        "-p",
        task,
        "--output-format",
        "stream-json",
        "--verbose",
        "--permission-mode",
        permission_mode,
        "--add-dir",
        workdir,
    ]
    if model:
        argv += ["--model", model]
    return argv


class StreamState:
    """Incremental parser for `--output-format stream-json` (JSONL).

    Only two event types matter here: `assistant` messages give a progress
    line for status polls, and the terminal `result` event carries the
    outcome. Everything else (hooks, init, rate limits) is skipped, and
    unparseable lines are ignored rather than failing the job.
    """

    def __init__(self) -> None:
        self.result = ""
        self.last_message = ""
        self.is_error = False
        self.saw_result = False
        self.subtype = ""
        self.session_id = ""
        self.num_turns = 0
        self.total_cost_usd = 0.0
        self.duration_ms = 0

    def feed(self, line: str) -> None:
        line = (line or "").strip()
        if not line:
            return
        try:
            event = json.loads(line)
        except ValueError:
            return
        if not isinstance(event, dict):
            return

        kind = event.get("type")
        if kind == "result":
            self.saw_result = True
            self.result = event.get("result") or ""
            self.is_error = bool(event.get("is_error"))
            self.subtype = event.get("subtype") or ""
            self.session_id = event.get("session_id") or ""
            self.num_turns = int(event.get("num_turns") or 0)
            self.total_cost_usd = float(event.get("total_cost_usd") or 0.0)
            self.duration_ms = int(event.get("duration_ms") or 0)
        elif kind == "assistant":
            text = _assistant_text(event)
            if text:
                self.last_message = text

    def summary(self) -> str:
        return _truncate(self.result)


def _assistant_text(event: dict) -> str:
    message = event.get("message")
    if not isinstance(message, dict):
        return ""
    parts = [
        block.get("text", "")
        for block in message.get("content") or []
        if isinstance(block, dict) and block.get("type") == "text"
    ]
    return " ".join(p for p in parts if p).strip()


def _truncate(text: str) -> str:
    text = (text or "").strip()
    if len(text) <= MAX_SUMMARY_CHARS:
        return text
    return text[: MAX_SUMMARY_CHARS - 3].rstrip() + "..."


class JobManager:
    """Runs Claude Code jobs in background threads and remembers the results."""

    def __init__(
        self,
        *,
        claude_bin: str = "claude",
        permission_mode: str = DEFAULT_PERMISSION_MODE,
        model: Optional[str] = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_jobs: int = DEFAULT_MAX_JOBS,
    ) -> None:
        self._claude_bin = claude_bin
        self._permission_mode = permission_mode
        self._model = model
        self._timeout_s = timeout_s
        self._max_jobs = max(1, max_jobs)
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._order: list[str] = []

    def start(self, task: str, workdir: str) -> str:
        job_id = uuid.uuid4().hex[:8]
        job = {
            "id": job_id,
            "task": task,
            "workdir": workdir,
            "status": RUNNING,
            "summary": "",
            "progress": "",
            "session_id": "",
            "started_at": time.time(),
            "finished_at": None,
            "cost_usd": 0.0,
            "num_turns": 0,
            # Created before the worker starts so a cancel arriving in the
            # window before Popen still lands; the worker checks it as soon
            # as it has a process to kill.
            "cancel_event": threading.Event(),
        }
        with self._lock:
            self._jobs[job_id] = job
            self._order.append(job_id)
            self._evict_locked()
        thread = threading.Thread(target=self._run, args=(job_id, task, workdir), daemon=True)
        thread.start()
        return job_id

    def get(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def latest(self) -> Optional[dict[str, Any]]:
        with self._lock:
            if not self._order:
                return None
            return dict(self._jobs[self._order[-1]])

    def latest_running(self) -> Optional[dict[str, Any]]:
        with self._lock:
            for job_id in reversed(self._order):
                job = self._jobs[job_id]
                if job["status"] == RUNNING:
                    return dict(job)
        return None

    def running(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(self._jobs[j]) for j in self._order if self._jobs[j]["status"] == RUNNING]

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job["status"] != RUNNING:
                return False
            job["cancelled"] = True
            job["cancel_event"].set()
            process = job.get("process")
        # If Popen hasn't happened yet there is nothing to signal here; the
        # worker sees the event the moment it has a handle.
        if process is not None:
            _kill(process)
        return True

    # -- internals ---------------------------------------------------------

    def _evict_locked(self) -> None:
        """Drop the oldest finished jobs past the cap.

        Two exclusions make the cap a soft bound. Running jobs are never
        evicted: that would orphan a live subprocess with no way left to
        cancel it. Neither is the newest job, so a result that just landed is
        always readable at least once -- otherwise a single long-running job
        sitting at the cap would swallow every result that finished behind it.
        """
        while len(self._order) > self._max_jobs:
            newest = self._order[-1]
            victim = next(
                (j for j in self._order if j != newest and self._jobs[j]["status"] != RUNNING),
                None,
            )
            if victim is None:
                return
            self._order.remove(victim)
            self._jobs.pop(victim, None)

    def _update(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job.update(fields)

    def _run(self, job_id: str, task: str, workdir: str) -> None:
        argv = build_argv(
            claude_bin=self._claude_bin,
            task=task,
            workdir=workdir,
            permission_mode=self._permission_mode,
            model=self._model,
        )
        state = StreamState()
        try:
            process = subprocess.Popen(  # noqa: S603 - argv list, shell=False, no user-supplied binary
                argv,
                cwd=workdir,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        except OSError as exc:
            self._finish(job_id, FAILED, f"Could not start Claude Code: {exc}", state)
            return

        self._update(job_id, process=process)
        with self._lock:
            job = self._jobs.get(job_id)
            already_cancelled = bool(job and job["cancel_event"].is_set())
        if already_cancelled:
            # Cancel landed between start() and Popen; kill it now.
            _kill(process)

        # A watchdog, not a check inside the read loop: a job that produces no
        # output blocks on read forever, so an inline deadline never fires.
        timed_out = threading.Event()

        def _on_timeout() -> None:
            timed_out.set()
            _kill(process)

        watchdog = threading.Timer(self._timeout_s, _on_timeout)
        watchdog.daemon = True
        watchdog.start()

        try:
            assert process.stdout is not None
            for line in process.stdout:
                state.feed(line)
                if state.last_message:
                    self._update(job_id, progress=_truncate(state.last_message))
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("job %s: error reading stream: %r", job_id, exc)
        finally:
            watchdog.cancel()

        try:
            process.wait(timeout=10.0)
        except subprocess.TimeoutExpired:  # pragma: no cover - kill already sent
            _kill(process)
            process.wait(timeout=5.0)

        stderr = ""
        if process.stderr is not None:
            try:
                stderr = process.stderr.read() or ""
            except Exception:  # pragma: no cover - stream already closed
                stderr = ""

        with self._lock:
            cancelled = bool(self._jobs.get(job_id, {}).get("cancelled"))

        if cancelled:
            self._finish(job_id, CANCELLED, "Cancelled.", state)
        elif timed_out.is_set():
            self._finish(job_id, TIMEOUT, f"Timed out after {int(self._timeout_s)}s.", state)
        elif state.saw_result and not state.is_error:
            self._finish(job_id, DONE, state.summary(), state)
        elif state.saw_result:
            self._finish(job_id, FAILED, state.summary() or "Claude Code reported an error.", state)
        else:
            detail = _truncate(stderr) or f"Claude Code exited with status {process.returncode}."
            self._finish(job_id, FAILED, detail, state)

    def _finish(self, job_id: str, status: str, summary: str, state: StreamState) -> None:
        self._update(
            job_id,
            status=status,
            summary=summary,
            session_id=state.session_id,
            cost_usd=state.total_cost_usd,
            num_turns=state.num_turns,
            finished_at=time.time(),
            process=None,
        )
        with self._lock:
            self._evict_locked()
        logger.info("job %s finished: %s", job_id, status)


def _kill(process: subprocess.Popen) -> None:
    """Terminate, then kill if it doesn't go. Claude Code spawns children, so
    the grace period matters."""
    if process.poll() is not None:
        return
    try:
        process.terminate()
    except OSError:
        return
    try:
        process.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        try:
            process.kill()
        except OSError:
            pass


def public_view(job: dict[str, Any]) -> dict[str, Any]:
    """Job state safe to hand to the browser (drops the Popen handle)."""
    return {
        "job_id": job["id"],
        "status": job["status"],
        "task": job["task"],
        "summary": job["summary"],
        "progress": job.get("progress", ""),
        "session_id": job.get("session_id", ""),
        "cost_usd": round(float(job.get("cost_usd") or 0.0), 4),
        "num_turns": job.get("num_turns", 0),
        "elapsed_s": round((job.get("finished_at") or time.time()) - job["started_at"], 1),
    }
