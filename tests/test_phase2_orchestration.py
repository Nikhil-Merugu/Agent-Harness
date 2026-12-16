"""Comprehensive tests for Phase 2 Advanced Orchestration (2.1 A2A, 2.2 Supervisor, 2.3 HITL, 2.4 Budgets)."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import anyio
import pytest

from harness import (
    A2AAuthError,
    A2AIntent,
    A2AMessage,
    A2ARouter,
    A2ATaskState,
    A2ATimeoutError,
    AgentCard,
    AgentSkillCard,
    ApprovalChoice,
    ApprovalWorkflowManager,
    AuthSchemeConfig,
    BudgetCarveFractions,
    Budgets,
    CredentialVault,
    EmailNotifier,
    FailurePolicy,
    Harness,
    HarnessHaltError,
    InAppNotifier,
    OrchestrationPattern,
    ProviderName,
    ProviderRegistry,
    SideEffect,
    SkillDefinition,
    SkillRegistry,
    SlackNotifier,
    StudioController,
    SubAgentSpawner,
    SupervisorAgent,
    TeamsNotifier,
    WebhookNotifier,
    WorkerAgentSpec,
    get_current_span_context,
    get_telemetry_collector,
    start_span,
)
from harness.providers.vault import ProviderConfig


def test_a2a_agent_cards_oauth_scopes_retries_timeouts_and_tracing() -> None:
    collector = get_telemetry_collector()
    collector.clear()
    router = A2ARouter()
    router.register_token("tok_reader", scopes=["data:read"])
    router.register_token("tok_admin", scopes=["data:read", "funds:transfer"])

    attempts = {"count": 0}

    async def _finance_handler(msg: A2AMessage) -> dict[str, Any]:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("transient upstream blip")
        if msg.context.get("sleep_s"):
            await anyio.sleep(float(msg.context["sleep_s"]))
        cur_span = get_current_span_context()
        return {
            "transferred": msg.context.get("amount"),
            "trace_id": cur_span.trace_id if cur_span else None,
        }

    card = AgentCard(
        agent_id="finance_agent",
        name="Finance Agent",
        description="Executes audited money transfers",
        authentication=AuthSchemeConfig(
            scheme="oauth2",
            issuer="https://auth.internal",
            scopes_supported=("data:read", "funds:transfer"),
        ),
        skills=(
            AgentSkillCard(
                id="transfer",
                name="Transfer Funds",
                description="Wire funds safely",
                required_scopes=("funds:transfer",),
            ),
        ),
    )
    router.register_agent(card, _finance_handler, max_retries=1)

    # /.well-known/agent-card.json discovery
    well_known = router.get_well_known_card("finance_agent")
    assert well_known["agent_id"] == "finance_agent"
    assert len(router.discover(query="transfer")) == 1

    unauthorized = router.client("caller_agent", auth_token="tok_reader")
    authorized = router.client("caller_agent", auth_token="tok_admin")

    async def _run() -> None:
        with pytest.raises(A2AAuthError, match="funds:transfer"):
            await unauthorized.delegate_task(
                "finance_agent",
                "wire money",
                skill_id="transfer",
                context={"amount": 100},
            )

        with start_span("a2a.test.root", component="a2a") as root:
            assert root.context is not None
            # Retry recovers on attempt 2 and propagates parent W3C trace_id
            rec = await authorized.delegate_task(
                "finance_agent",
                "wire money",
                skill_id="transfer",
                context={"amount": 250},
                deadline_ms=1000,
            )
            assert rec.state is A2ATaskState.COMPLETED
            assert rec.attempts == 2
            assert rec.output["transferred"] == 250
            assert rec.output["trace_id"] == root.context.trace_id

            # Async result correlation via reply_to_message_id
            reply_rec = await authorized.send_async_result(
                "finance_agent",
                reply_to_message_id=rec.message_id,
                context={"amount": 99},
            )
            assert reply_rec.reply_to_message_id == rec.message_id
            assert len(router.replies_for(rec.message_id)) == 1

            # Tight deadline triggers A2ATimeoutError
            with pytest.raises(A2ATimeoutError):
                await authorized.delegate_task(
                    "finance_agent",
                    "slow op",
                    skill_id="transfer",
                    context={"sleep_s": 0.2},
                    deadline_ms=20,
                )

    anyio.run(_run)
    spans = collector.spans(component="a2a")
    assert any(s.name == "a2a.delegate_task" for s in spans)
    assert any(s.name == "a2a.handle.finance_agent" for s in spans)


def test_supervisor_sequential_fanout_and_dynamic_with_llm_judge(tmp_path: Path) -> None:
    harness = Harness()

    @harness.tool(side_effect=SideEffect.READ, untrusted=False)
    def search_web(q: str) -> dict[str, Any]:
        return {"notes": f"findings:{q}"}

    @harness.tool(side_effect=SideEffect.WRITE)
    def draft_doc(body: str) -> dict[str, Any]:
        return {"draft": body}

    workers = [
        WorkerAgentSpec(
            role="research",
            description="Gathers facts using search_web",
            allowed_tools=("search_web",),
            budgets=Budgets(max_steps=4, max_tool_calls=4, max_tokens=2000),
        ),
        WorkerAgentSpec(
            role="write",
            description="Drafts text from research",
            allowed_tools=("draft_doc",),
            budgets=Budgets(max_steps=4, max_tool_calls=4, max_tokens=2000),
        ),
        WorkerAgentSpec(
            role="edit",
            description="Polishes drafted text",
            budgets=Budgets(max_steps=4, max_tool_calls=4, max_tokens=2000),
        ),
    ]

    def _run_research(sess: Any, task: str, ctx: dict[str, Any]) -> str:
        res = sess.execute_sync({"tool": "search_web", "args": {"q": task}}, call_id="r1")
        return str(res.value["notes"])

    def _run_write(sess: Any, task: str, ctx: dict[str, Any]) -> str:
        prev = ctx.get("previous_output", "")
        res = sess.execute_sync({"tool": "draft_doc", "args": {"body": f"draft({prev})"}}, call_id="w1")
        return str(res.value["draft"])

    def _run_edit(sess: Any, task: str, ctx: dict[str, Any]) -> str:
        return f"edited({ctx.get('previous_output', '')})"

    # Mock LLM router + judge via FakeHttp on ProviderRegistry
    llm_calls = {"n": 0}

    class _FakeLLM:
        async def post_json(
            self,
            url: str,
            *,
            headers: dict[str, str],
            payload: dict[str, Any],
            timeout_s: float = 30.0,
        ) -> dict[str, Any]:
            del url, headers, timeout_s
            prompt = str(payload["messages"][0]["content"])
            if "Rate worker" in prompt:
                return {
                    "id": "j1",
                    "model": "gpt-4o-mini",
                    "choices": [{"message": {"role": "assistant", "content": json.dumps({"score": 0.92})}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                }
            llm_calls["n"] += 1
            choice = "research" if llm_calls["n"] == 1 else ("write" if llm_calls["n"] == 2 else "DONE")
            return {
                "id": "c1",
                "model": "gpt-4o-mini",
                "choices": [{"message": {"role": "assistant", "content": json.dumps({"role": choice})}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }

    vault = CredentialVault(tmp_path / "vault.json")
    vault.save(ProviderConfig(provider=ProviderName.OPENAI, api_key="sk-test-abcde", default_model="gpt-4o-mini"))
    prov = ProviderRegistry(vault, http_client=_FakeLLM())

    sup = SupervisorAgent(
        harness,
        workers=workers,
        worker_runners={"research": _run_research, "write": _run_write, "edit": _run_edit},
        provider_registry=prov,
        min_quality_score=0.8,
    )

    # 1. Dynamic routing driven by mocked LLM classifier + LLM-as-judge
    dyn = sup.run_sync("summarize Q4 revenue", pattern=OrchestrationPattern.DYNAMIC)
    assert dyn.status == "completed"
    assert dyn.selected_roles == ("research", "write")
    assert dyn.worker_reports[0].quality_score == 0.92
    assert dyn.aggregated_output["final"] == "draft(findings:summarize Q4 revenue)"

    # 2. Sequential pipeline
    seq = sup.run_sync(
        "write launch post",
        pattern=OrchestrationPattern.SEQUENTIAL,
        roles=["research", "write", "edit"],
    )
    assert seq.status == "completed"
    assert seq.aggregated_output["final"] == "edited(draft(findings:write launch post))"

    # 3. Fan-out / fan-in
    fan = sup.run_sync(
        "parallel brief",
        pattern=OrchestrationPattern.FAN_OUT_FAN_IN,
        roles=["research", "edit"],
    )
    assert fan.status == "completed"
    assert set(fan.aggregated_output["results_by_role"]) == {"research", "edit"}

    # 4. Escalate policy on quality failure
    approvals = ApprovalWorkflowManager()
    strict_sup = SupervisorAgent(
        harness,
        workers=workers,
        worker_runners={"research": _run_research, "write": _run_write, "edit": _run_edit},
        quality_judge=lambda _r, _t, _o: 0.1,
        min_quality_score=0.8,
        failure_policy=FailurePolicy.ESCALATE,
        approval_manager=approvals,
    )
    esc = strict_sup.run_sync("test low quality", pattern=OrchestrationPattern.SEQUENTIAL, roles=["research"])
    assert esc.status == "escalated"
    assert len(approvals.list_pending()) == 1


def test_hitl_approval_edit_alternatives_notifications_and_escalation(tmp_path: Path) -> None:
    in_app = InAppNotifier()
    slack = SlackNotifier("https://hooks.slack.test/123")
    teams = TeamsNotifier("https://hooks.teams.test/123")
    email = EmailNotifier(["ops@corp.test"])
    webhook = WebhookNotifier("https://api.corp.test/approval")

    mgr = ApprovalWorkflowManager(
        db_path=tmp_path / "approvals.db",
        notifiers=[in_app, slack, teams, email, webhook],
    )

    async def _run_edit_flow() -> None:
        cp = await mgr.create_checkpoint(
            agent_id="refund_agent",
            run_id="run_hitl_1",
            tool="refund",
            args={"order_id": "ord_9", "amount": 1000},
            reason="Amount exceeds auto-refund cap",
            suggested_action="Approve $500 partial refund",
            alternatives=[
                ApprovalChoice(id="partial", label="Refund $500", decision="edit", edited_args={"order_id": "ord_9", "amount": 500}),
            ],
            checkpoint_id="chk_refund_1",
        )
        assert len(in_app.deliveries) == 1
        assert len(slack.deliveries) == 1
        assert len(teams.deliveries) == 1
        assert len(email.deliveries) == 1
        assert len(webhook.deliveries) == 1

        async def _submit_soon() -> None:
            await anyio.sleep(0.01)
            mgr.submit_decision(
                cp.checkpoint_id,
                decision="edit",
                decided_by="alice@corp.test",
                comment="Approved partial $500 refund",
                edited_args={"order_id": "ord_9", "amount": 500},
            )

        async with anyio.create_task_group() as tg:
            tg.start_soon(_submit_soon)
            decision = await mgr.wait_for_decision(cp)

        assert decision.decision == "edit"
        assert decision.resolved_args == {"order_id": "ord_9", "amount": 500}

        # Verify deadline escalation path
        esc_dec = await mgr.request_approval(
            agent_id="refund_agent",
            run_id="run_hitl_2",
            tool="refund",
            args={"amount": 9000},
            reason="High risk transaction",
            deadline_ms=25,
            escalation_target="vp-finance@corp.test",
            timeout_action="escalate",
        )
        assert esc_dec.decision == "escalated"
        assert esc_dec.escalated_to == "vp-finance@corp.test"

    anyio.run(_run_edit_flow)

    # Audit log query works cleanly from SQLite
    edits = mgr.query_decisions(decision="edit", decided_by="alice@corp.test")
    assert len(edits) == 1
    assert edits[0].original_args["amount"] == 1000
    assert edits[0].resolved_args["amount"] == 500
    assert len(mgr.query_decisions(decision="escalated")) == 1
    mgr.store.close()


def test_bounded_subagent_carving_cost_unused_return_and_taint() -> None:
    harness = Harness()

    @harness.tool(side_effect=SideEffect.READ, untrusted=False)
    def safe_step(x: int) -> int:
        return x + 1

    skills = SkillRegistry()
    skills.register(
        SkillDefinition(
            name="worker_skill",
            description="narrow worker",
            allowed_tools=("safe_step",),
        )
    )

    async def _worker(child_sess: Any, task: str, skill: SkillDefinition) -> dict[str, Any]:
        del task, skill
        await child_sess.execute({"tool": "safe_step", "args": {"x": 1}}, call_id="cs_1")
        child_sess.record_cost(1.25)
        child_sess.mark_tainted("external_snippet")
        return {"ok": True}

    spawner = SubAgentSpawner(
        skill_registry=skills,
        runner=_worker,
        budget_fractions=BudgetCarveFractions(steps=0.4, tokens=0.5, cost_usd=0.4),
        max_depth=2,
    )

    async def _run() -> dict[str, Any]:
        with harness.session(
            run_id="run_carve_parent",
            budgets=Budgets(
                max_steps=100,
                max_tool_calls=100,
                max_tokens=10_000,
                cost_budget_usd=10.0,
            ),
        ) as parent:
            report = await spawner.spawn(
                parent=parent,
                role="analyst",
                task="compute partial metric",
                skill_name="worker_skill",
            )
            assert report["carved_budgets"]["max_steps"] == 40
            assert report["carved_budgets"]["max_tokens"] == 5000
            assert report["carved_budgets"]["cost_budget_usd"] == 4.0
            assert report["steps_taken"] == 1
            assert report["cost_incurred"] == 1.25
            # Unused carved steps (40 - 1 = 39) returned; parent remaining is 100 - 1 = 99
            assert report["unused_returned"]["steps"] == 39
            assert parent.remaining_steps == 99
            assert parent.remaining_cost_usd == pytest.approx(8.75)
            # Child taint propagated upward monotonically to parent
            assert parent.is_tainted is True
            assert "subagent:analyst" in parent.taint_sources
            return report

    res = anyio.run(_run)
    assert res["output"] == {"ok": True}

    # Test escalation_policy="raise" when parent has no budget left
    async def _raise_test() -> None:
        raise_spawner = SubAgentSpawner(
            skill_registry=skills,
            runner=_worker,
            escalation_policy="raise",
            escalate_budget_exceeded=True,
        )
        with (
            harness.session(
                run_id="run_empty_parent",
                budgets=Budgets(max_steps=0, max_tool_calls=10, max_tokens=1000),
            ) as empty_parent,
            pytest.raises(HarnessHaltError),
        ):
            await raise_spawner.spawn(
                parent=empty_parent,
                role="analyst",
                task="fail",
                skill_name="worker_skill",
            )

    anyio.run(_raise_test)


def test_studio_a2a_well_known_and_approvals_endpoints(tmp_path: Path) -> None:
    ctrl = StudioController(workspace_dir=tmp_path)

    async def _echo_a2a(msg: A2AMessage) -> dict[str, Any]:
        return {"ack": msg.task_description, "intent": msg.intent.value}

    ctrl.a2a_router.register_agent(
        AgentCard(
            agent_id="echo_agent",
            name="Echo Agent",
            available_intents=(A2AIntent.DELEGATE_TASK,),
        ),
        _echo_a2a,
    )

    card_payload = ctrl.get_well_known_agent_card()
    assert card_payload["agent_id"] == "echo_agent"

    async def _run() -> None:
        task_out = await ctrl.dispatch_a2a_message(
            {
                "sender_agent_id": "studio_ui",
                "receiver_agent_id": "echo_agent",
                "intent": "delegate_task",
                "task_description": "hello a2a",
            }
        )
        assert task_out["state"] == "completed"
        fetched = ctrl.get_a2a_task(task_out["task_id"])
        assert fetched["output"] == {"ack": "hello a2a", "intent": "delegate_task"}

        cp = await ctrl.approvals.create_checkpoint(
            agent_id="studio_agent",
            tool="send_email",
            args={"to": "all@corp.test"},
            reason="Bulk email approval",
        )
        assert ctrl.list_approvals()["count"] == 1
        dec = ctrl.decide_approval(
            cp.checkpoint_id,
            {"decision": "approve", "decided_by": "admin", "comment": "Looks good"},
        )
        assert dec["decision"] == "approve"
        assert ctrl.query_approval_audit(decision="approve")["count"] == 1
        await ctrl.aclose()

    anyio.run(_run)


def test_hitl_submit_decision_from_worker_and_external_threads(tmp_path: Path) -> None:
    mgr = ApprovalWorkflowManager(db_path=tmp_path / "approvals_threads.db")

    async def _run() -> None:
        # 1. Worker thread via anyio.to_thread.run_sync (matches Studio FastAPI/HTTP path)
        cp1 = await mgr.create_checkpoint(
            agent_id="worker_agent",
            run_id="run_worker_1",
            tool="send_email",
            args={"to": "ops@corp.test"},
            reason="Worker thread wakeup check",
            deadline_ms=2_000,
        )

        async def _submit_in_anyio_worker() -> None:
            await anyio.sleep(0.02)
            await anyio.to_thread.run_sync(
                lambda: mgr.submit_decision(
                    cp1.checkpoint_id,
                    decision="approve",
                    decided_by="worker_thread",
                )
            )

        async with anyio.create_task_group() as tg:
            tg.start_soon(_submit_in_anyio_worker)
            dec1 = await mgr.wait_for_decision(cp1)

        assert dec1.decision == "approve"
        assert dec1.decided_by == "worker_thread"

        # 2. Arbitrary external threading.Thread (outside AnyIO worker pool)
        cp2 = await mgr.create_checkpoint(
            agent_id="worker_agent",
            run_id="run_thread_2",
            tool="refund",
            args={"amount": 50},
            reason="Raw thread wakeup check",
            deadline_ms=2_000,
        )

        def _raw_thread_submit() -> None:
            time.sleep(0.02)
            mgr.submit_decision(
                cp2.checkpoint_id,
                decision="deny",
                decided_by="raw_thread",
            )

        t = threading.Thread(target=_raw_thread_submit, daemon=True)
        t.start()
        dec2 = await mgr.wait_for_decision(cp2)
        t.join(timeout=1.0)

        assert dec2.decision == "deny"
        assert dec2.decided_by == "raw_thread"

    anyio.run(_run)
    mgr.store.close()
