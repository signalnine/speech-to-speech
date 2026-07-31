"""Job manager behind the voice-dispatched Claude Code tool.

Jobs are exercised against a fake `claude` executable that emits the real
`--output-format stream-json` schema, so the parser is tested against the
shape the CLI actually produces rather than a guess at it.
"""

import importlib
import os
import stat
import sys
import time
from pathlib import Path

import pytest

DEMO_DIR = Path(__file__).resolve().parents[1] / "demo"
sys.path.insert(0, str(DEMO_DIR))
cc = importlib.import_module("claude_code")


# --------------------------------------------------------------------------
# Fake `claude` binaries. Each emits the genuine stream-json event shapes.
# --------------------------------------------------------------------------

RESULT_LINE = (
    '{{"is_error":{is_error},"num_turns":1,"session_id":"sess-abc","subtype":"{subtype}",'
    '"result":{result},"type":"result","duration_ms":1665,"total_cost_usd":0.135}}'
)
ASSISTANT_LINE = (
    '{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"working on it"}]}}'
)


def _write_fake_claude(tmp_path: Path, body: str, name: str = "claude") -> Path:
    """Create an executable stub that mimics `claude`.

    `name` keeps stubs distinct: a test needing two different fakes would
    otherwise have the second overwrite the first.
    """
    path = tmp_path / name
    path.write_text("#!/usr/bin/env python3\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC | stat.S_IRWXU)
    return path


def _fake_success(tmp_path: Path, text: str = "all done", name: str = "claude") -> Path:
    line = RESULT_LINE.format(is_error="false", subtype="success", result=f'"{text}"')
    return _write_fake_claude(
        tmp_path,
        f"import sys\nprint({ASSISTANT_LINE!r}, flush=True)\nprint({line!r}, flush=True)\nsys.exit(0)\n",
        name=name,
    )


def _fake_error(tmp_path: Path) -> Path:
    line = RESULT_LINE.format(is_error="true", subtype="error_during_execution", result='"blew up"')
    return _write_fake_claude(tmp_path, f"print({line!r}, flush=True)\n")


def _fake_crash(tmp_path: Path) -> Path:
    return _write_fake_claude(
        tmp_path,
        "import sys\nsys.stderr.write('boom: not authenticated\\n')\nsys.exit(1)\n",
    )


def _fake_hang(tmp_path: Path, name: str = "claude") -> Path:
    return _write_fake_claude(tmp_path, "import time\ntime.sleep(60)\n", name=name)


def _manager(tmp_path: Path, fake: Path, **kw):
    kw.setdefault("timeout_s", 10.0)
    return cc.JobManager(claude_bin=str(fake), **kw)


def _wait(mgr, job_id, timeout=15.0):
    """Block until the job leaves `running`, then return it."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = mgr.get(job_id)
        assert job is not None
        if job["status"] != "running":
            return job
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} never finished: {mgr.get(job_id)}")


# --------------------------------------------------------------------------
# Config: CLAUDE_CODE_ROOTS -> named projects
# --------------------------------------------------------------------------


def test_no_roots_configured_disables_the_feature():
    assert cc.load_projects("") == {}
    assert cc.load_projects("   ") == {}


def test_roots_become_projects_keyed_by_basename(tmp_path):
    (tmp_path / "q27").mkdir()
    (tmp_path / "web").mkdir()

    projects = cc.load_projects(f"{tmp_path / 'q27'}:{tmp_path / 'web'}")

    assert set(projects) == {"q27", "web"}
    assert projects["q27"] == str((tmp_path / "q27").resolve())


def test_duplicate_project_names_are_a_config_error(tmp_path):
    (tmp_path / "a" / "api").mkdir(parents=True)
    (tmp_path / "b" / "api").mkdir(parents=True)

    with pytest.raises(ValueError, match="api"):
        cc.load_projects(f"{tmp_path / 'a' / 'api'}:{tmp_path / 'b' / 'api'}")


def test_missing_or_non_directory_roots_are_dropped(tmp_path):
    (tmp_path / "real").mkdir()
    (tmp_path / "afile").write_text("x")

    projects = cc.load_projects(f"{tmp_path / 'real'}:{tmp_path / 'nope'}:{tmp_path / 'afile'}")

    assert set(projects) == {"real"}


def test_symlinked_root_resolves_to_its_real_path(tmp_path):
    (tmp_path / "actual").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "actual")

    projects = cc.load_projects(str(tmp_path / "link"))

    assert projects == {"link": str((tmp_path / "actual").resolve())}


# --------------------------------------------------------------------------
# Project resolution: the security boundary
# --------------------------------------------------------------------------


def test_known_project_resolves_to_its_root(tmp_path):
    (tmp_path / "q27").mkdir()
    projects = cc.load_projects(str(tmp_path / "q27"))

    assert cc.resolve_project("q27", projects) == str((tmp_path / "q27").resolve())


def test_unknown_project_is_rejected_without_leaking_paths(tmp_path):
    (tmp_path / "q27").mkdir()
    projects = cc.load_projects(str(tmp_path / "q27"))

    with pytest.raises(ValueError) as exc:
        cc.resolve_project("secrets", projects)

    assert str(tmp_path) not in str(exc.value)


@pytest.mark.parametrize("name", ["../etc", "q27/../..", "/etc", "q27/sub", "./q27", "", "   "])
def test_traversal_and_empty_project_names_are_rejected(tmp_path, name):
    (tmp_path / "q27").mkdir()
    projects = cc.load_projects(str(tmp_path / "q27"))

    with pytest.raises(ValueError):
        cc.resolve_project(name, projects)


def test_resolved_workdir_is_always_exactly_a_configured_root(tmp_path):
    """A symlink *inside* a root must not widen the boundary: resolution only
    ever returns a configured root, never a path derived from user input."""
    (tmp_path / "q27").mkdir()
    (tmp_path / "outside").mkdir()
    (tmp_path / "q27" / "escape").symlink_to(tmp_path / "outside")
    projects = cc.load_projects(str(tmp_path / "q27"))

    assert cc.resolve_project("q27", projects) in projects.values()
    with pytest.raises(ValueError):
        cc.resolve_project("q27/escape", projects)


# --------------------------------------------------------------------------
# argv construction
# --------------------------------------------------------------------------


def test_argv_defaults_to_plan_mode_and_never_uses_a_shell(tmp_path):
    argv = cc.build_argv(
        claude_bin="/usr/bin/claude",
        task="rm -rf /; `whoami`",
        workdir=str(tmp_path),
        permission_mode="plan",
        model=None,
    )

    assert argv[0] == "/usr/bin/claude"
    assert "--permission-mode" in argv
    assert argv[argv.index("--permission-mode") + 1] == "plan"
    assert "--output-format" in argv
    assert argv[argv.index("--output-format") + 1] == "stream-json"
    # The task travels as one argv element, so shell metacharacters are inert.
    assert "rm -rf /; `whoami`" in argv
    assert argv[argv.index("-p") + 1] == "rm -rf /; `whoami`"


def test_argv_scopes_add_dir_to_the_project_root_only(tmp_path):
    argv = cc.build_argv(
        claude_bin="claude",
        task="t",
        workdir=str(tmp_path),
        permission_mode="plan",
        model=None,
    )

    assert argv[argv.index("--add-dir") + 1] == str(tmp_path)
    assert sum(1 for a in argv if a == "--add-dir") == 1


def test_argv_includes_model_only_when_configured(tmp_path):
    without = cc.build_argv(claude_bin="c", task="t", workdir=str(tmp_path), permission_mode="plan", model=None)
    with_model = cc.build_argv(claude_bin="c", task="t", workdir=str(tmp_path), permission_mode="plan", model="sonnet")

    assert "--model" not in without
    assert with_model[with_model.index("--model") + 1] == "sonnet"


# --------------------------------------------------------------------------
# stream-json parsing
# --------------------------------------------------------------------------


def test_result_line_supplies_the_summary_and_metadata():
    state = cc.StreamState()
    state.feed(ASSISTANT_LINE)
    state.feed(RESULT_LINE.format(is_error="false", subtype="success", result='"finished the refactor"'))

    assert state.result == "finished the refactor"
    assert state.is_error is False
    assert state.session_id == "sess-abc"
    assert state.num_turns == 1
    assert state.total_cost_usd == 0.135


def test_assistant_text_updates_last_message_for_status_polls():
    state = cc.StreamState()
    state.feed(ASSISTANT_LINE)

    assert state.last_message == "working on it"


def test_non_json_lines_are_ignored():
    state = cc.StreamState()
    state.feed("not json at all")
    state.feed("")
    state.feed(RESULT_LINE.format(is_error="false", subtype="success", result='"ok"'))

    assert state.result == "ok"


def test_null_result_still_completes():
    state = cc.StreamState()
    state.feed(RESULT_LINE.format(is_error="false", subtype="success", result="null"))

    assert state.saw_result is True
    assert state.result == ""


def test_summary_is_truncated_before_it_reaches_the_model():
    state = cc.StreamState()
    long = "x" * 10_000
    state.feed(RESULT_LINE.format(is_error="false", subtype="success", result=f'"{long}"'))

    assert len(state.summary()) <= cc.MAX_SUMMARY_CHARS
    assert state.summary().endswith("...")


# --------------------------------------------------------------------------
# Job lifecycle
# --------------------------------------------------------------------------


def test_start_returns_immediately_and_reports_running(tmp_path):
    mgr = _manager(tmp_path, _fake_hang(tmp_path))

    t0 = time.time()
    job_id = mgr.start("do a thing", str(tmp_path))
    elapsed = time.time() - t0

    assert elapsed < 2.0
    assert mgr.get(job_id)["status"] == "running"
    mgr.cancel(job_id)


def test_successful_job_reports_done_with_the_result_text(tmp_path):
    mgr = _manager(tmp_path, _fake_success(tmp_path, "refactor complete"))

    job = _wait(mgr, mgr.start("refactor it", str(tmp_path)))

    assert job["status"] == "done"
    assert job["summary"] == "refactor complete"
    assert job["session_id"] == "sess-abc"


def test_is_error_result_reports_failed(tmp_path):
    mgr = _manager(tmp_path, _fake_error(tmp_path))

    job = _wait(mgr, mgr.start("t", str(tmp_path)))

    assert job["status"] == "failed"
    assert "blew up" in job["summary"]


def test_nonzero_exit_without_a_result_line_reports_failed_with_stderr(tmp_path):
    mgr = _manager(tmp_path, _fake_crash(tmp_path))

    job = _wait(mgr, mgr.start("t", str(tmp_path)))

    assert job["status"] == "failed"
    assert "not authenticated" in job["summary"]


def test_cancel_stops_a_running_job(tmp_path):
    mgr = _manager(tmp_path, _fake_hang(tmp_path))
    job_id = mgr.start("t", str(tmp_path))

    assert mgr.cancel(job_id) is True

    assert _wait(mgr, job_id)["status"] == "cancelled"


def test_cancel_of_unknown_job_returns_false(tmp_path):
    mgr = _manager(tmp_path, _fake_success(tmp_path))

    assert mgr.cancel("nope") is False


def test_timeout_kills_the_process_and_reports_timeout(tmp_path):
    mgr = _manager(tmp_path, _fake_hang(tmp_path), timeout_s=0.5)

    job = _wait(mgr, mgr.start("t", str(tmp_path)))

    assert job["status"] == "timeout"


def test_unknown_job_id_returns_none(tmp_path):
    mgr = _manager(tmp_path, _fake_success(tmp_path))

    assert mgr.get("nope") is None


def test_history_is_capped_evicting_the_oldest_finished_job(tmp_path):
    mgr = _manager(tmp_path, _fake_success(tmp_path), max_jobs=2)

    first = mgr.start("a", str(tmp_path))
    _wait(mgr, first)
    second = mgr.start("b", str(tmp_path))
    _wait(mgr, second)
    third = mgr.start("c", str(tmp_path))
    _wait(mgr, third)

    assert mgr.get(first) is None
    assert mgr.get(second) is not None
    assert mgr.get(third) is not None


def test_running_jobs_are_never_evicted(tmp_path):
    """With the cap already reached by a *running* job, a newer finished job
    must not push it out -- evicting it would orphan a live subprocess."""
    mgr = cc.JobManager(claude_bin=str(_fake_hang(tmp_path, name="hang")), timeout_s=10.0, max_jobs=1)
    running = mgr.start("long", str(tmp_path))

    mgr._claude_bin = str(_fake_success(tmp_path, name="quick"))
    _wait(mgr, mgr.start("quick", str(tmp_path)))

    assert mgr.get(running) is not None
    assert mgr.get(running)["status"] == "running"
    mgr.cancel(running)


def test_latest_returns_the_most_recently_started_job(tmp_path):
    mgr = _manager(tmp_path, _fake_success(tmp_path))

    first = mgr.start("a", str(tmp_path))
    _wait(mgr, first)
    second = mgr.start("b", str(tmp_path))
    _wait(mgr, second)

    assert mgr.latest()["id"] == second


def test_latest_is_none_when_nothing_has_run(tmp_path):
    mgr = _manager(tmp_path, _fake_success(tmp_path))

    assert mgr.latest() is None


def test_job_runs_in_the_requested_workdir(tmp_path):
    workdir = tmp_path / "proj"
    workdir.mkdir()
    probe = _write_fake_claude(
        tmp_path,
        "import os\n"
        'print(\'{"type":"result","is_error":false,"subtype":"success","result":"\' + os.getcwd() + \'"}\', flush=True)\n',
        name="cwdprobe",
    )
    mgr = _manager(tmp_path, probe)

    job = _wait(mgr, mgr.start("t", str(workdir)))

    assert job["summary"] == str(workdir.resolve())
    assert os.getcwd() != str(workdir.resolve())
