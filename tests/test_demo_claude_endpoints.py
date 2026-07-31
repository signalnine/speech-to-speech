"""HTTP surface for the voice-dispatched Claude Code tool.

The browser is the tool executor in the Realtime protocol, so these endpoints
are what it calls on the model's behalf. They run against a stub JobManager:
the manager's own behaviour is covered in test_demo_claude_code.py, and what
matters here is validation, status mapping, and that a disabled deploy stays
completely shut.
"""

import importlib
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

DEMO_DIR = Path(__file__).resolve().parents[1] / "demo"
sys.path.insert(0, str(DEMO_DIR))
demo_server = importlib.import_module("server")


class StubManager:
    def __init__(self):
        self.started = []
        self.jobs = {}
        self.cancelled = []

    def start(self, task, workdir):
        job_id = f"job{len(self.started)}"
        self.started.append((task, workdir))
        self.jobs[job_id] = {
            "id": job_id,
            "task": task,
            "workdir": workdir,
            "status": "running",
            "summary": "",
            "progress": "",
            "session_id": "",
            "started_at": 0.0,
            "finished_at": 0.0,
            "cost_usd": 0.0,
            "num_turns": 0,
        }
        return job_id

    def get(self, job_id):
        return self.jobs.get(job_id)

    def latest(self):
        return next(reversed(self.jobs.values()), None) if self.jobs else None

    def cancel(self, job_id):
        if job_id not in self.jobs:
            return False
        self.cancelled.append(job_id)
        self.jobs[job_id]["status"] = "cancelled"
        return True


@pytest.fixture
def enabled(monkeypatch, tmp_path):
    (tmp_path / "q27").mkdir()
    manager = StubManager()
    monkeypatch.setattr(demo_server, "CLAUDE_PROJECTS", {"q27": str(tmp_path / "q27")})
    monkeypatch.setattr(demo_server, "CLAUDE_MANAGER", manager)
    return manager


@pytest.fixture
def disabled(monkeypatch):
    monkeypatch.setattr(demo_server, "CLAUDE_PROJECTS", {})
    monkeypatch.setattr(demo_server, "CLAUDE_MANAGER", None)


@pytest.fixture
def client():
    return TestClient(demo_server.app)


def test_config_advertises_projects_when_enabled(client, enabled):
    body = client.get("/api/config").json()

    assert body["claudeCode"] is True
    assert body["claudeProjects"] == ["q27"]


def test_config_reports_disabled_without_roots(client, disabled):
    body = client.get("/api/config").json()

    assert body["claudeCode"] is False
    assert body["claudeProjects"] == []


def test_dispatch_starts_a_job_in_the_named_project(client, enabled, tmp_path):
    resp = client.post("/api/claude", json={"task": "add a test", "project": "q27"})

    assert resp.status_code == 202
    assert resp.json()["status"] == "running"
    assert enabled.started == [("add a test", str(tmp_path / "q27"))]


def test_dispatch_is_unavailable_when_disabled(client, disabled):
    resp = client.post("/api/claude", json={"task": "t", "project": "q27"})

    assert resp.status_code == 503


def test_dispatch_rejects_an_unknown_project(client, enabled):
    resp = client.post("/api/claude", json={"task": "t", "project": "nope"})

    assert resp.status_code == 400
    assert enabled.started == []


def test_dispatch_rejects_an_empty_task(client, enabled):
    resp = client.post("/api/claude", json={"task": "   ", "project": "q27"})

    assert resp.status_code == 400
    assert enabled.started == []


def test_status_returns_the_job(client, enabled):
    job_id = client.post("/api/claude", json={"task": "t", "project": "q27"}).json()["job_id"]

    body = client.get(f"/api/claude/{job_id}").json()

    assert body["job_id"] == job_id
    assert body["status"] == "running"
    assert body["task"] == "t"


def test_status_of_unknown_job_is_404(client, enabled):
    assert client.get("/api/claude/missing").status_code == 404


def test_status_without_an_id_reports_the_latest_job(client, enabled):
    client.post("/api/claude", json={"task": "first", "project": "q27"})
    client.post("/api/claude", json={"task": "second", "project": "q27"})

    body = client.get("/api/claude").json()

    assert body["task"] == "second"


def test_status_without_an_id_is_404_when_nothing_has_run(client, enabled):
    assert client.get("/api/claude").status_code == 404


def test_cancel_reports_whether_it_stopped_anything(client, enabled):
    job_id = client.post("/api/claude", json={"task": "t", "project": "q27"}).json()["job_id"]

    assert client.post(f"/api/claude/{job_id}/cancel").json() == {"cancelled": True}
    assert enabled.cancelled == [job_id]


def test_cancel_of_unknown_job_is_404(client, enabled):
    assert client.post("/api/claude/missing/cancel").status_code == 404


def test_public_view_never_leaks_the_process_handle(client, enabled):
    job_id = client.post("/api/claude", json={"task": "t", "project": "q27"}).json()["job_id"]

    body = client.get(f"/api/claude/{job_id}").json()

    assert "process" not in body
    assert "cancel_event" not in body
    assert "workdir" not in body
