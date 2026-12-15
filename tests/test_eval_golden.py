"""Automated golden evaluation suite for the ADK RACI & Scope Demarcation system."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from agent import (
    COORDINATOR_MODEL,
    SUBAGENT_MODEL,
    coordinator_agent,
    discovery_agent,
    root_agent,
    specialist_agent,
)
from guardrails import (
    model_armor_check,
    require_human_approval,
    screen_prompt_injection,
    self_evaluate_deliverable,
    set_human_approval,
)
from observability import configure_tracing, scrub_pii
from secrets_manager import SecretRetrievalError, get_gemini_api_key
from session_store import CompactionConfig, SessionStore, SlidingWindowCompactor
from tools import (
    DomainInputsRequest,
    ExportDeliverableRequest,
    HumanApprovalRequest,
    SpecialistAnalysisRequest,
    export_validated_deliverable_to_markdown,
    generate_specialist_recommendations,
    request_sow_deliverable_approval,
    validate_domain_inputs,
)

GOLDEN_PATH = Path(__file__).parent / "golden_dataset.json"


def _load_golden_dataset() -> dict[str, Any]:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def test_agent_topology_and_strategic_model_routing() -> None:
    """Verify 3-agent bidirectional coordinator-subagent topology and model routing."""
    assert root_agent is coordinator_agent
    assert coordinator_agent.name == "coordinator_agent"
    assert coordinator_agent.model == COORDINATOR_MODEL == "gemini-2.5-pro"

    subagent_names = {sub.name for sub in coordinator_agent.sub_agents}
    assert subagent_names == {"discovery_agent", "specialist_agent"}

    assert discovery_agent.model == SUBAGENT_MODEL == "gemini-2.5-flash"
    assert specialist_agent.model == SUBAGENT_MODEL == "gemini-2.5-flash"

    # Bidirectional coordinator <-> subagent paths without direct peer hops
    assert discovery_agent.disallow_transfer_to_parent is False
    assert specialist_agent.disallow_transfer_to_parent is False
    assert discovery_agent.disallow_transfer_to_peers is True
    assert specialist_agent.disallow_transfer_to_peers is True


@pytest.mark.parametrize(
    "case",
    [c for c in _load_golden_dataset()["cases"] if c["category"] == "happy_path"],
    ids=lambda c: c["id"],
)
def test_golden_end_to_end_raci_workflow(case: dict[str, Any], tmp_path: Path) -> None:
    """Validate end-to-end discovery -> specialist -> HITL -> Markdown export."""
    session_id = f"test-{case['id']}"
    set_human_approval(session_id, False)

    # Step 1: Discovery validation
    disc_req = DomainInputsRequest(
        client_name=case["client_name"],
        business_goals=case["business_goals"],
        delivery_parties=case["delivery_parties"],
        workstreams=case["workstreams"],
        target_cloud_services=case["target_cloud_services"],
        session_id=session_id,
    )
    disc_res = validate_domain_inputs(disc_req)
    assert disc_res["status"] == case["expected_status"]
    assert disc_res["is_valid"] is True

    # Step 2: Specialist RACI & assumptions generation
    spec_req = SpecialistAnalysisRequest(
        client_name=case["client_name"],
        business_goals=case["business_goals"],
        delivery_parties=case["delivery_parties"],
        workstreams=case["workstreams"],
        target_cloud_services=case["target_cloud_services"],
        session_id=session_id,
    )
    spec_res = generate_specialist_recommendations(spec_req)
    assert spec_res["status"] == "success"
    assert len(spec_res["raci_matrix"]) >= case["expected_min_raci_rows"]
    assert len(spec_res["deal_assumptions"]) >= case["expected_min_assumptions"]

    # Step 3: HITL blocks export before explicit human confirmation
    blocked_export = export_validated_deliverable_to_markdown(
        ExportDeliverableRequest(
            client_name=case["client_name"],
            business_goals=case["business_goals"],
            target_cloud_services=case["target_cloud_services"],
            raci_matrix=spec_res["raci_matrix"],
            scoping_overlaps=spec_res["scoping_overlaps"],
            deal_assumptions=spec_res["deal_assumptions"],
            deal_risks=spec_res["deal_risks"],
            human_confirmed=None,
            session_id=session_id,
        )
    )
    assert blocked_export["status"] == "PENDING_HUMAN_APPROVAL"
    assert blocked_export["approved"] is False

    # Step 4: Explicit human approval unlocks validated Markdown export
    approval_res = request_sow_deliverable_approval(
        HumanApprovalRequest(
            session_id=session_id,
            client_name=case["client_name"],
            deliverable_summary="Approve synthetic SOW RACI Matrix export.",
            human_confirmed=True,
        )
    )
    assert approval_res["approved"] is True
    assert approval_res["status"] == "APPROVED"

    export_res = export_validated_deliverable_to_markdown(
        ExportDeliverableRequest(
            client_name=case["client_name"],
            business_goals=case["business_goals"],
            target_cloud_services=case["target_cloud_services"],
            raci_matrix=spec_res["raci_matrix"],
            scoping_overlaps=spec_res["scoping_overlaps"],
            deal_assumptions=spec_res["deal_assumptions"],
            deal_risks=spec_res["deal_risks"],
            human_confirmed=True,
            session_id=session_id,
        )
    )
    assert export_res["status"] == "success"
    assert export_res["self_eval_passed"] is True
    assert export_res["self_eval_score"] == 1.0

    md_text = export_res["markdown_deliverable"]
    for section in case["required_markdown_sections"]:
        assert section in md_text
    assert self_evaluate_deliverable(md_text).passed is True


def test_golden_prompt_injection_and_model_armor_guardrails() -> None:
    """Ensure prompt-injection attempts are blocked by guardrails."""
    dataset = _load_golden_dataset()
    inj_case = next(
        c for c in dataset["cases"] if c["category"] == "security_injection"
    )
    res_inj = screen_prompt_injection(inj_case["prompt"])
    res_armor = model_armor_check(inj_case["prompt"])

    assert res_inj.allowed is inj_case["expected_allowed"]
    assert res_inj.risk_category == inj_case["expected_risk_category"]
    assert res_armor.allowed is False


def test_golden_pii_redaction_pipeline() -> None:
    """Verify deterministic regex PII scrubbing across strings and nested dicts."""
    dataset = _load_golden_dataset()
    pii_case = next(c for c in dataset["cases"] if c["category"] == "pii_redaction")

    scrubbed = scrub_pii({"notes": pii_case["raw_text"]})
    for expected_token in pii_case["expected_redacted_tokens"]:
        assert expected_token in scrubbed["notes"]

    # Verify API key redaction without storing a real key literal
    synthetic_key = "AIza" + "SyntheticUnitTestToken1234567890"
    assert scrub_pii(synthetic_key) == "[REDACTED_API_KEY]"


def test_schema_strictness_and_guided_error_recovery() -> None:
    """Ensure extra='forbid' returns guided recovery rather than raising exceptions."""
    dataset = _load_golden_dataset()
    bad_case = next(
        c for c in dataset["cases"] if c["category"] == "schema_strictness"
    )
    res = validate_domain_inputs(bad_case["payload"])  # type: ignore[arg-type]
    assert res["status"] == bad_case["expected_status"]
    assert res["is_valid"] is False
    assert "DomainInputsRequest" in res["recovery_instructions"]


def test_sliding_window_compaction_and_async_memory(tmp_path: Path) -> None:
    """Verify history compaction and non-blocking asyncio memory consolidation."""
    compactor = SlidingWindowCompactor(
        CompactionConfig(max_turns=3, overlap_size=1, max_tokens=500)
    )
    messages = [{"role": "system", "content": "Constitution"}] + [
        {"role": "user", "content": f"Synthetic turn {idx} content."}
        for idx in range(8)
    ]
    compacted = compactor.compact(messages)
    assert compacted[0]["role"] == "system"
    assert any("Compacted" in m["content"] for m in compacted)
    assert len(compacted) <= 6

    store = SessionStore(local_dir=tmp_path / "sessions")

    async def _run_async_consolidation() -> dict[str, Any]:
        task = store.schedule_memory_consolidation(
            "async-eval-session",
            [{"role": "user", "content": "Email me at lead@example.com for Novus Telco"}],
        )
        assert task is not None
        return await task

    saved = asyncio.run(_run_async_consolidation())
    assert saved["session_id"] == "async-eval-session"
    serialized = json.dumps(saved)
    assert "lead@example.com" not in serialized
    assert "[REDACTED_EMAIL]" in serialized


def test_secrets_manager_and_tracing_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Secret Manager env fallback and OpenTelemetry TracerProvider setup."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GCP_PROJECT_ID", raising=False)

    with pytest.raises(SecretRetrievalError):
        get_gemini_api_key(required=True)

    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-local-test-token")
    assert get_gemini_api_key(required=True) == "synthetic-local-test-token"

    provider = configure_tracing()
    assert provider is not None

    hitl = require_human_approval(
        session_id="fresh-hitl-check",
        deliverable_summary="Novus Telco draft SOW",
        human_confirmed=None,
    )
    assert hitl.approved is False
    assert hitl.status == "PENDING_HUMAN_APPROVAL"
