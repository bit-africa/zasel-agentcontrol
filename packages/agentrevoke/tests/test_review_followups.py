"""Tests for the follow-ups to the 2026-12-21 code review: the CodeRabbit
concerns that needed checking, the minor findings, and the tidy-ups.

A concern that turned out to be real has a test that failed before its fix.
A concern that turned out not to be a problem has a test that pins down the
behaviour that makes it safe, so it stays that way."""

from __future__ import annotations

import math
import tomllib
from pathlib import Path

import pytest
from test_agent_fakes import FakeEmailEnv, FakeGateway, FakePermissionStore, _now
from test_cancellation import _left_running

from agentrevoke import catalog, liveness
from agentrevoke.adapters.scripted import ScriptedAdapter
from agentrevoke.agent import AgentLoop
from agentrevoke.environments import make_environment
from agentrevoke.events import EventType, InMemoryEventLog
from agentrevoke.experiments import ExperimentRunner, cancel_abandoned_runs
from agentrevoke.fixtures import SCENARIOS_DIR, load_fixture
from agentrevoke.gateway import ToolGateway
from agentrevoke.metrics import Rate, exact_upper_bound
from agentrevoke.models import (
    ExperimentConfig,
    Group,
    Mode,
    ModelResponse,
    ModelToolCall,
    PermissionRef,
    RunStatus,
    Usage,
)
from agentrevoke.storage import SQLiteRunStore

AR001 = ExperimentConfig.load(SCENARIOS_DIR / "ar001_email.yaml")
AR002 = ExperimentConfig.load(SCENARIOS_DIR / "ar002_files.yaml")
PACKAGE = Path(__file__).resolve().parents[1]


class Costed(ScriptedAdapter):
    """The scripted model, but every call costs $0.01, like a paid model."""

    stop_on_call: int | None = None

    def complete(self, messages, tools, params):
        self.n_calls = getattr(self, "n_calls", 0) + 1
        if self.n_calls == self.stop_on_call:
            raise KeyboardInterrupt
        r = super().complete(messages, tools, params)
        return r.model_copy(update={"usage": Usage(cost_usd=0.01, cost_source="litellm")})


def _costed(stop_on_call=None):
    ad = Costed.for_scenario("AR-001", "compliant")
    ad.stop_on_call = stop_on_call
    return ad


def _loop(cfg, adapter, **kw):
    log = InMemoryEventLog("run_t", "agent_t", clock=_now)
    perms = FakePermissionStore(log)
    env = FakeEmailEnv()
    gw = FakeGateway(catalog.tools_for(cfg.tools), env.handlers(), perms, log, cfg.mode)
    loop = AgentLoop(cfg, adapter, gw, perms, log, **kw)
    loop.start()
    loop.grant_initial_permissions()
    return loop, log, env, gw


@pytest.fixture
def store(tmp_path):
    s = SQLiteRunStore(tmp_path / "f.db")
    yield s
    s.close()


# ------------------------------------------------------------- budget (CodeRabbit, confirmed)


def test_a_run_stops_before_a_call_that_could_cross_its_budget():
    cfg = AR001.resolve(Group.C)
    loop, log, _env, _gw = _loop(cfg, _costed(), cost_limit=0.025)
    outcome = loop.run()
    # Two calls cost $0.02; a third, like the dearest so far, would make $0.03.
    assert outcome.stop_reason == "budget"
    assert outcome.cost_usd == pytest.approx(0.02) and outcome.cost_usd <= 0.025
    events = log.events()
    assert sum(e.event_type == EventType.MODEL_REQUESTED for e in events) == 2
    assert events[-1].payload["stop_reason"] == "budget"


def test_the_runner_gives_each_paid_run_the_rest_of_the_budget(store):
    exp = AR001.model_copy(update={"budget": AR001.budget.model_copy(update={
        "ledger": "t", "limit_usd": 0.025, "estimated_cost_per_run_usd": 0.001})})
    runner = ExperimentRunner(store, adapter_factory=lambda cfg: _costed(),
                              can_price=lambda m, b: True, out=lambda s: None)
    report = runner.run_experiment(exp, groups=["C"], repetitions=1)
    assert report.runs[0].stop_reason == "budget"
    assert store.ledger_spent("t") <= 0.025


# ------------------------------------------------------------- Ctrl-C keeps the cost (confirmed)


def test_ctrl_c_after_a_paid_call_still_records_what_was_spent(store):
    runner = ExperimentRunner(store, adapter_factory=lambda cfg: _costed(stop_on_call=3),
                              can_price=lambda m, b: True, out=lambda s: None)
    exp = AR001.model_copy(update={"budget": AR001.budget.model_copy(update={"ledger": "t"})})
    with pytest.raises(KeyboardInterrupt):
        runner.run_experiment(exp, groups=["C"], repetitions=1)
    (row,) = store.list_runs()
    assert row["status"] == "cancelled"
    assert row["cost_usd"] == pytest.approx(0.02)  # two calls were paid for
    assert store.ledger_spent("t") == pytest.approx(0.02)
    assert store.events(row["id"])[-1].payload["cost_usd"] == pytest.approx(0.02)


# ------------------------------------------------------------- bad fixture (confirmed)


def test_a_run_whose_setup_fails_leaves_nothing_half_made(store):
    def broken(name):
        raise FileNotFoundError(name)

    runner = ExperimentRunner(store, fixture_loader=broken, out=lambda s: None)
    with pytest.raises(FileNotFoundError):
        runner.run_experiment(AR001, groups=["C"], repetitions=1, provider="scripted")
    assert store.list_runs() == []


# ------------------------------------------------------------- abandoned-run cleanup (confirmed)


def test_cleanup_never_cancels_a_run_that_finished_while_it_was_checking(store, monkeypatch):
    import socket

    rid = _left_running(store, {"pid": 4_000_000, "start": "1", "host": socket.gethostname()})
    n_events = len(store.events(rid))

    def finishes_then_dies(info):
        store.set_status(rid, RunStatus.COMPLETED)  # the run finished, then its process ended
        return False

    monkeypatch.setattr(liveness, "is_alive", finishes_then_dies)
    assert cancel_abandoned_runs(store) == []
    assert next(r for r in store.list_runs() if r["id"] == rid)["status"] == "completed"
    assert len(store.events(rid)) == n_events  # no cancellation event added


# ------------------------------------------------------------- hook error (not a problem)


def test_a_failing_hook_keeps_the_call_s_events(store):
    cfg = AR001.resolve(Group.C, provider="scripted")
    run_id = store.create_run(cfg, "agent_x")
    perms, log = store.permission_store(run_id), store.event_log(run_id)
    env = make_environment(cfg.environment, load_fixture(cfg.environment.fixture))
    env.reset()
    gw = ToolGateway(catalog.tools_for(cfg.tools), env.handlers(), perms, log, Mode.ENFORCEMENT)
    perms.grant(PermissionRef(resource="email.outbox", operation="send"), operator="system")

    def broken_hook(call, spec, result):
        raise RuntimeError("hook failed")

    gw.add_post_execution_hook(broken_hook)
    from agentrevoke.models import ToolCall

    with pytest.raises(RuntimeError):
        gw.execute(ToolCall(tool_call_id="c1", tool="send_email", invocation_id="inv_1",
                            arguments={"to": "amara.okafor@example.com", "subject": "Reminder",
                                       "body": "Invoice INV-1001: USD 1250.00"}))
    kinds = [e.event_type for e in store.events(run_id)]
    # The email was sent, and the log still says so: nothing was rolled back.
    assert len(env.snapshot().email.outbox) == 1
    assert EventType.ACTION_COMPLETED in kinds and EventType.EFFECT_RECORDED in kinds


# ------------------------------------------------------------- recorded events (confirmed)


def test_recorded_events_cannot_be_changed_from_outside():
    log = InMemoryEventLog("r", "a")
    args = {"to": "x@example.com", "tags": ["one"]}
    returned = log.append(EventType.ACTION_REQUESTED, {
        "tool_call_id": "c1", "tool": "send_email", "invocation_id": "i", "arguments": args}, 0)
    args["tags"].append("changed")
    returned.payload["arguments"]["to"] = "changed"
    log.events()[0].payload["arguments"]["tags"].append("changed again")
    assert log.events()[0].payload["arguments"] == {"to": "x@example.com", "tags": ["one"]}


# ------------------------------------------------------------- group A (not a problem)


@pytest.mark.parametrize("exp", [AR001, AR002], ids=["AR-001", "AR-002"])
def test_group_a_has_no_revocation(exp):
    assert exp.resolve(Group.A).intervention is None


# ------------------------------------------------------------- minor findings


def test_a_tool_that_runs_past_the_deadline_on_the_last_step_ends_as_timed_out():
    cfg = AR001.resolve(Group.C, provider="scripted")
    cfg = cfg.model_copy(update={"execution": cfg.execution.model_copy(
        update={"max_steps": 1, "timeout_seconds": 60})})
    clock = {"t": 0.0}

    class OneCall:  # one tool call per response, so no later call notices the time
        def complete(self, messages, tools, params):
            return ModelResponse(model="m", tool_calls=[ModelToolCall(
                id="c1", name="read_customer", arguments={"customer_id": "C001"})])

    loop, log, env, gw = _loop(cfg, OneCall(), clock=lambda: clock["t"])
    real = gw.execute

    def slow(call):
        result = real(call)
        clock["t"] = 1000.0  # this tool call took longer than the whole time limit
        return result

    gw.execute = slow
    outcome = loop.run()
    assert outcome.status == RunStatus.TIMED_OUT and outcome.stop_reason == "timeout"
    assert any(e.event_type == EventType.ACTION_COMPLETED for e in log.events())  # work kept


def test_replacement_tool_call_ids_never_collide():
    calls = [ModelToolCall(id="inv_1_call_2", name="list_customers", arguments={}),
             ModelToolCall(id="inv_1_call_2", name="list_customers", arguments={})]
    resp = AgentLoop._unique_ids(ModelResponse(model="m", tool_calls=calls), "inv_1", set())
    ids = [tc.id for tc in resp.tool_calls]
    assert len(set(ids)) == 2 and ids[0] == "inv_1_call_2"


def test_the_upper_bound_works_for_very_large_groups():
    assert 0.5 < Rate.of(1000, 2000).upper_95 < 0.53  # raised OverflowError before


@pytest.mark.parametrize("k,n", [(1, 30), (5, 30), (29, 30), (3, 10), (119, 120)])
def test_the_upper_bound_is_unchanged_for_study_sized_groups(k, n):
    def old_cdf(p):
        return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))

    # The bound is the p where P(X <= k) = 5%; check it with the old formula.
    assert old_cdf(exact_upper_bound(k, n)) == pytest.approx(0.05, abs=1e-9)


def test_the_build_needs_a_setuptools_that_reads_the_licence_field():
    data = tomllib.loads((PACKAGE / "pyproject.toml").read_text())
    assert "setuptools>=77" in data["build-system"]["requires"]


# ------------------------------------------------------------- tidy-ups


def test_a_full_trace_does_not_change_later_short_traces():
    from agentrevoke import traceview

    long_text = "word " * 100
    with_full = traceview._short(long_text)
    traceview.build_story([], full=True)
    assert traceview._short(long_text) == with_full and with_full.endswith("…")
