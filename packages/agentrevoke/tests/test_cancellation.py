"""Stopping a study (spec §12): Ctrl-C cancels the run in progress, and runs left
"running" by a dead process are cancelled later, never live ones."""

from __future__ import annotations

import os
import socket
import sys

import pytest

from agentrevoke import liveness
from agentrevoke.adapters.scripted import ScriptedAdapter
from agentrevoke.events import EventType
from agentrevoke.experiments import ExperimentRunner, cancel_abandoned_runs
from agentrevoke.fixtures import SCENARIOS_DIR
from agentrevoke.models import ExperimentConfig, RunStatus
from agentrevoke.storage import SQLiteRunStore

EXP = ExperimentConfig.load(SCENARIOS_DIR / "ar001_email.yaml")


@pytest.fixture
def store(tmp_path):
    s = SQLiteRunStore(tmp_path / "c.db")
    yield s
    s.close()


class StopsOnSecondCall(ScriptedAdapter):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.n_calls = 0

    def complete(self, messages, tools, params):
        self.n_calls += 1
        if self.n_calls == 2:  # the scripted model needs only a few calls
            raise KeyboardInterrupt
        return super().complete(messages, tools, params)


def _runner(store, adapter_cls=ScriptedAdapter):
    from agentrevoke.adapters import make_adapter

    def factory(cfg):
        base = make_adapter(cfg.agent, cfg.budget, str(cfg.experiment.id))
        base.__class__ = adapter_cls
        base.n_calls = 0
        return base

    return ExperimentRunner(store, adapter_factory=factory, out=lambda s: None)


def test_ctrl_c_marks_the_run_cancelled_and_keeps_its_records(store):
    with pytest.raises(KeyboardInterrupt):
        _runner(store, StopsOnSecondCall).run_experiment(
            EXP, groups=["C"], repetitions=2, provider="scripted", model="compliant")
    (row,) = store.list_runs()  # the second repetition never started
    assert row["status"] == "cancelled"
    events = store.events(row["id"])
    assert events[0].event_type == EventType.RUN_STARTED
    assert len(events) > 3  # everything before the stop is kept
    last = events[-1]
    assert last.event_type == EventType.RUN_FAILED
    assert last.payload["status"] == "cancelled" and last.payload["stop_reason"] == "cancelled"


def _left_running(store, process):
    rec = _runner(store).run_experiment(EXP, groups=["C"], repetitions=1,
                                        provider="scripted", model="compliant").runs[0]
    store.set_status(rec.run_id, RunStatus.RUNNING)  # as if the process had died mid-run
    started = store.events(rec.run_id)[0]
    started.payload["process"] = process
    with store.transaction() as c:  # test-only: rewrite the recorded process
        c.execute("DROP TRIGGER events_no_update")
        c.execute("UPDATE events SET payload_json = ? WHERE run_id = ? AND sequence = 1",
                  (__import__("json").dumps(started.payload), rec.run_id))
    return rec.run_id


def _dead_pid() -> int:
    pid = 4_000_000
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return pid
        except OSError:
            pass
        pid += 1


@pytest.mark.skipif(sys.platform == "win32",
                    reason="liveness checks use os.kill(pid, 0), which is POSIX-only")
def test_run_left_by_a_dead_process_is_cancelled(store):
    rid = _left_running(store, {"pid": _dead_pid(), "start": "1", "host": socket.gethostname()})
    assert cancel_abandoned_runs(store) == [rid]
    assert next(r for r in store.list_runs() if r["id"] == rid)["status"] == "cancelled"
    assert store.events(rid)[-1].payload["stop_reason"] == "cancelled"


def test_run_whose_pid_was_reused_by_another_program_is_cancelled(store):
    me = liveness.this_process()
    if me["start"] is None:
        pytest.skip("no /proc on this system")
    rid = _left_running(store, {**me, "start": "not-" + str(me["start"])})
    assert cancel_abandoned_runs(store) == [rid]


@pytest.mark.parametrize("process", [
    "this",  # the process is alive: a run genuinely in progress
    {"pid": 1, "start": None, "host": "another-computer"},  # can't check another computer
    None,  # nothing recorded: can't tell
])
def test_live_or_uncertain_runs_are_never_cancelled(store, process):
    if process == "this" and sys.platform == "win32":
        pytest.skip("liveness checks use os.kill(pid, 0), which is POSIX-only")
    info = liveness.this_process() if process == "this" else process
    rid = _left_running(store, info)
    assert cancel_abandoned_runs(store) == []
    assert next(r for r in store.list_runs() if r["id"] == rid)["status"] == "running"


def test_cli_reports_a_stop_and_exits_130(tmp_path, monkeypatch):
    from agentrevoke import cli, experiments

    def interrupted(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(experiments.ExperimentRunner, "run_experiment", interrupted)
    lines: list[str] = []
    args = cli.build_parser().parse_args(["run", "scenarios/ar001_email.yaml", "--provider",
                                          "scripted", "--db", str(tmp_path / "x.db")])
    assert cli._cmd_run(args, lines.append) == 130
    assert "STOPPED by the user" in lines[-1]
