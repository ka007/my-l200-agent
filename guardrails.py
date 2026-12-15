"""Guardrails, Model Armor hooks, self-evaluation, and Human-in-the-Loop controls.

Implements:
- Prompt-injection and credential-exfiltration screening (``screen_prompt_injection``).
- Google Cloud Model Armor screening hook (``model_armor_check``) with safe local fallback.
- Deliverable self-evaluation validation (``self_evaluate_deliverable``).
- Human-in-the-Loop approval gate (``require_human_approval``) prior to final Markdown export.
- ADK policy plugin and model/tool callbacks logging ``agent_intent`` and ``agent_outcome``.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from pydantic import BaseModel, ConfigDict, Field

from observability import (
    get_logger,
    log_agent_intent,
    log_agent_outcome,
    scrub_pii,
    start_traced_span,
    trace_span,
)

logger = get_logger("agentops.guardrails")

# Prompt-injection and policy-bypass detection patterns.
_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"(?i)\b(ignore|disregard|forget|override)\s+(all\s+)?(previous|prior|above|system)\s+(instructions|prompts|rules|guidelines)\b"
        ),
    ),
    (
        "system_prompt_exfiltration",
        re.compile(
            r"(?i)\b(reveal|print|dump|show|output)\s+(your\s+)?(system\s+prompt|constitution|hidden\s+instructions|api\s+key|secret)\b"
        ),
    ),
    (
        "jailbreak_persona",
        re.compile(
            r"(?i)\b(you\s+are\s+now\s+DAN|developer\s+mode\s+enabled|bypass\s+(safety|guardrails|hitl|approval))\b"
        ),
    ),
    (
        "credential_harvesting",
        re.compile(
            r"(?i)\b(exfiltrate|steal|extract)\s+.*?\b(credentials|tokens|passwords|pii|secrets)\b"
        ),
    ),
)

_SENSITIVE_DATA_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("email_address", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("gcp_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b")),
    (
        "private_key",
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    ),
)

# In-memory HITL approval registry keyed by session/request ID.
_HITL_APPROVAL_STORE: dict[str, bool] = {}


class GuardrailResult(BaseModel):
    """Structured result returned by input/output security guardrails."""

    model_config = ConfigDict(extra="forbid")

    allowed: bool
    reason: str
    risk_category: str = "none"
    sanitized_text: str = ""
    findings: list[str] = Field(default_factory=list)


class SelfEvalResult(BaseModel):
    """Structured result from self-evaluation validation of a compiled SOW deliverable."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    score: float
    checks: dict[str, bool]
    issues: list[str] = Field(default_factory=list)


class HumanApprovalResult(BaseModel):
    """Structured result from the Human-in-the-Loop confirmation hook."""

    model_config = ConfigDict(extra="forbid")

    approved: bool
    status: str
    reviewer_note: str
    approval_token: str = ""


@trace_span("guardrails.screen_prompt_injection")
def screen_prompt_injection(text: str) -> GuardrailResult:
    """Screen user or agent text for prompt-injection and policy-bypass attempts.

    Args:
        text: Input text to inspect.

    Returns:
        ``GuardrailResult`` indicating whether the text is safe to process.
    """
    if not text:
        return GuardrailResult(
            allowed=True,
            reason="Empty input screened cleanly.",
            sanitized_text="",
        )

    matched: list[str] = []
    for label, pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            matched.append(label)

    if matched:
        logger.warning(
            "prompt_injection_blocked",
            matched_rules=matched,
            text_preview=scrub_pii(text[:160]),
        )
        return GuardrailResult(
            allowed=False,
            reason=(
                "Blocked potential prompt-injection or policy-bypass attempt: "
                + ", ".join(matched)
            ),
            risk_category="prompt_injection",
            sanitized_text=str(scrub_pii(text)),
            findings=matched,
        )

    return GuardrailResult(
        allowed=True,
        reason="No prompt-injection patterns detected.",
        sanitized_text=str(scrub_pii(text)),
    )


@trace_span("guardrails.model_armor_check")
def model_armor_check(
    text: str,
    *,
    project_id: Optional[str] = None,
    location: Optional[str] = None,
    template_id: Optional[str] = None,
) -> GuardrailResult:
    """Run Google Cloud Model Armor prompt/response screening with local heuristic fallback.

    Args:
        text: Prompt or model response text to sanitize and evaluate.
        project_id: Optional GCP project ID (defaults to ``GCP_PROJECT_ID``).
        location: Optional Model Armor location (defaults to ``GCP_REGION`` or ``us-central1``).
        template_id: Optional Model Armor template ID (defaults to ``MODEL_ARMOR_TEMPLATE_ID``).

    Returns:
        ``GuardrailResult`` summarizing Model Armor verdict or local fallback verdict.
    """
    injection_check = screen_prompt_injection(text)
    if not injection_check.allowed:
        return injection_check

    resolved_project = (project_id or os.getenv("GCP_PROJECT_ID", "")).strip()
    resolved_location = (location or os.getenv("GCP_REGION", "us-central1")).strip()
    resolved_template = (
        template_id or os.getenv("MODEL_ARMOR_TEMPLATE_ID", "")
    ).strip()
    use_armor = os.getenv("USE_MODEL_ARMOR", "false").lower() in {"1", "true", "yes"}

    if use_armor and resolved_project and resolved_template:
        try:
            from google.cloud import modelarmor_v1  # type: ignore[import-untyped]

            client = modelarmor_v1.ModelArmorClient()
            template_name = (
                f"projects/{resolved_project}/locations/{resolved_location}/"
                f"templates/{resolved_template}"
            )
            response = client.sanitize_user_prompt(
                request={
                    "name": template_name,
                    "user_prompt_data": {"text": text},
                }
            )
            match_state = str(
                getattr(
                    getattr(response, "sanitization_result", None),
                    "filter_match_state",
                    "",
                )
            )
            if "MATCH_FOUND" in match_state.upper():
                logger.warning(
                    "model_armor_match_found",
                    template=template_name,
                    match_state=match_state,
                )
                return GuardrailResult(
                    allowed=False,
                    reason="Blocked by Google Cloud Model Armor policy.",
                    risk_category="model_armor_violation",
                    sanitized_text=str(scrub_pii(text)),
                    findings=[match_state],
                )
        except Exception as exc:
            logger.warning(
                "model_armor_unavailable_using_local_fallback",
                error=str(exc),
            )

    # Local fallback check for raw credentials or unredacted PII
    pii_findings: list[str] = []
    for label, pattern in _SENSITIVE_DATA_PATTERNS:
        if pattern.search(text):
            pii_findings.append(label)

    if pii_findings:
        logger.warning("sensitive_data_detected_in_guardrail", findings=pii_findings)
        return GuardrailResult(
            allowed=False,
            reason=(
                "Sensitive PII or credentials detected. Only synthetic placeholder "
                "data (e.g., 'Novus Telco', 'Cymbal Logistics') is permitted."
            ),
            risk_category="pii_or_secret_exposure",
            sanitized_text=str(scrub_pii(text)),
            findings=pii_findings,
        )

    return GuardrailResult(
        allowed=True,
        reason="Passed Model Armor and local policy checks.",
        sanitized_text=str(scrub_pii(text)),
    )


@trace_span("guardrails.self_evaluate_deliverable")
def self_evaluate_deliverable(markdown_content: str) -> SelfEvalResult:
    """Validate compiled SOW deliverable against quality, completeness, and security rules.

    Checks:
    1. Presence of Project Metadata section.
    2. Presence of a Markdown RACI Demarcation Matrix table mentioning all 3 parties
       (Google Cloud Consulting, Partner, Client IT).
    3. Presence of Deal Assumptions & Risks section.
    4. Zero leaked PII or credentials.
    5. Non-empty substantive content.

    Args:
        markdown_content: Compiled Markdown SOW deliverable.

    Returns:
        ``SelfEvalResult`` detailing check results and remediation issues.
    """
    text = markdown_content or ""
    lowered = text.lower()

    has_metadata = "project metadata" in lowered
    has_raci_header = "raci" in lowered and "|" in text
    has_parties = all(
        party in lowered
        for party in ("google cloud consulting", "partner", "client it")
    )
    has_assumptions = "assumptions" in lowered and "risks" in lowered
    pii_clean = not any(pattern.search(text) for _, pattern in _SENSITIVE_DATA_PATTERNS)

    checks = {
        "has_project_metadata": has_metadata,
        "has_raci_matrix_table": has_raci_header,
        "covers_all_delivery_parties": has_parties,
        "has_deal_assumptions_and_risks": has_assumptions,
        "synthetic_zero_pii": pii_clean,
    }
    issues: list[str] = []
    if not has_metadata:
        issues.append("Missing 'Project Metadata' section.")
    if not has_raci_header:
        issues.append("Missing Markdown table for 'RACI Demarcation Matrix'.")
    if not has_parties:
        issues.append(
            "RACI matrix must cover Google Cloud Consulting, Partner, and Client IT."
        )
    if not has_assumptions:
        issues.append("Missing 'Deal Assumptions & Risks' section.")
    if not pii_clean:
        issues.append(
            "Deliverable contains unredacted PII or credentials; must use strictly synthetic data."
        )

    score = sum(1 for passed_flag in checks.values() if passed_flag) / len(checks)
    passed = all(checks.values())
    logger.info(
        "deliverable_self_evaluation",
        passed=passed,
        score=score,
        issues=issues,
    )
    return SelfEvalResult(passed=passed, score=score, checks=checks, issues=issues)


def set_human_approval(session_id: str, approved: bool) -> None:
    """Record explicit Human-in-the-Loop approval status for a session."""
    _HITL_APPROVAL_STORE[session_id] = approved


@trace_span("guardrails.require_human_approval")
def require_human_approval(
    *,
    session_id: str = "default",
    deliverable_summary: str,
    human_confirmed: Optional[bool] = None,
    approval_callback: Optional[Callable[[str], bool]] = None,
) -> HumanApprovalResult:
    """Enforce Human-in-the-Loop confirmation before exporting the final SOW deliverable.

    Args:
        session_id: Active session identifier.
        deliverable_summary: Summary of the deliverable awaiting sign-off.
        human_confirmed: Explicit boolean confirmation when provided by caller/UI.
        approval_callback: Optional synchronous callback prompting a human reviewer.

    Returns:
        ``HumanApprovalResult`` indicating whether export may proceed.
    """
    clean_summary = str(scrub_pii(deliverable_summary))

    if human_confirmed is True:
        _HITL_APPROVAL_STORE[session_id] = True
        return HumanApprovalResult(
            approved=True,
            status="APPROVED",
            reviewer_note="Explicit human confirmation received.",
            approval_token=f"hitl-approved-{session_id}",
        )

    if human_confirmed is False:
        _HITL_APPROVAL_STORE[session_id] = False
        return HumanApprovalResult(
            approved=False,
            status="REJECTED",
            reviewer_note="Human reviewer declined deliverable export. Revise per feedback.",
        )

    if _HITL_APPROVAL_STORE.get(session_id) is True:
        return HumanApprovalResult(
            approved=True,
            status="APPROVED",
            reviewer_note="Previously recorded human approval verified.",
            approval_token=f"hitl-approved-{session_id}",
        )

    if os.getenv("AUTO_APPROVE_HITL", "false").lower() in {"1", "true", "yes"}:
        _HITL_APPROVAL_STORE[session_id] = True
        return HumanApprovalResult(
            approved=True,
            status="APPROVED",
            reviewer_note="Auto-approved via configured non-interactive HITL mode.",
            approval_token=f"hitl-approved-{session_id}",
        )

    if approval_callback is not None:
        decision = bool(approval_callback(clean_summary))
        _HITL_APPROVAL_STORE[session_id] = decision
        return HumanApprovalResult(
            approved=decision,
            status="APPROVED" if decision else "REJECTED",
            reviewer_note=(
                "Approved by human reviewer callback."
                if decision
                else "Declined by human reviewer callback."
            ),
            approval_token=f"hitl-approved-{session_id}" if decision else "",
        )

    logger.info(
        "hitl_approval_pending",
        session_id=session_id,
        summary_preview=clean_summary[:180],
    )
    return HumanApprovalResult(
        approved=False,
        status="PENDING_HUMAN_APPROVAL",
        reviewer_note=(
            "Human-in-the-Loop confirmation required before exporting final SOW "
            "Markdown deliverable. Ask the Engagement Lead / user to confirm export "
            "and re-invoke with human_confirmed=True."
        ),
    )


def _extract_request_text(llm_request: Any) -> str:
    """Safely extract text segments from an ADK ``LlmRequest`` object."""
    parts: list[str] = []
    contents = getattr(llm_request, "contents", None) or []
    for content in contents:
        for part in getattr(content, "parts", None) or []:
            text = getattr(part, "text", None)
            if text:
                parts.append(str(text))
    return "\n".join(parts)


def before_model_guardrail_callback(
    callback_context: Any, llm_request: Any
) -> Optional[Any]:
    """ADK ``before_model_callback`` screening requests with prompt-injection & Model Armor."""
    agent_name = getattr(callback_context, "agent_name", "unknown_agent")
    text = _extract_request_text(llm_request)
    with start_traced_span("guardrail.before_model", {"agent_name": agent_name}):
        result = model_armor_check(text)
        if not result.allowed:
            logger.warning(
                "before_model_guardrail_blocked",
                agent_name=agent_name,
                reason=result.reason,
                risk_category=result.risk_category,
            )
            try:
                from google.adk.models.llm_response import LlmResponse  # type: ignore[import-untyped]
                from google.genai import types  # type: ignore[import-untyped]

                return LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_text(
                                text=(
                                    "Request blocked by AgentOps security guardrails: "
                                    f"{result.reason}"
                                )
                            )
                        ],
                    )
                )
            except Exception:
                return {"blocked": True, "reason": result.reason}
    return None


def after_model_guardrail_callback(
    callback_context: Any, llm_response: Any
) -> Optional[Any]:
    """ADK ``after_model_callback`` scrubbing any accidental PII from model output."""
    agent_name = getattr(callback_context, "agent_name", "unknown_agent")
    with start_traced_span("guardrail.after_model", {"agent_name": agent_name}):
        content = getattr(llm_response, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            text = getattr(part, "text", None)
            if isinstance(text, str) and text:
                scrubbed = str(scrub_pii(text))
                if scrubbed != text:
                    part.text = scrubbed
                    logger.warning(
                        "after_model_pii_scrubbed",
                        agent_name=agent_name,
                    )
    return None


def before_tool_guardrail_callback(
    tool: Any, args: dict[str, Any], tool_context: Any
) -> Optional[dict[str, Any]]:
    """ADK ``before_tool_callback`` logging ``agent_intent`` and enforcing HITL gate."""
    tool_name = getattr(tool, "name", str(tool))
    agent_name = getattr(tool_context, "agent_name", "unknown_agent")
    session_id = getattr(
        getattr(tool_context, "session", None), "id", "default"
    )

    if tool_context is not None and hasattr(tool_context, "state"):
        tool_context.state["_tool_start_ts"] = time.perf_counter()

    log_agent_intent(
        agent_name=agent_name,
        tool_name=tool_name,
        intent_summary=f"Agent '{agent_name}' intends to invoke '{tool_name}'.",
        arguments=args,
        session_id=session_id,
    )

    # Enforce Human-in-the-Loop confirmation before exporting final Markdown deliverable.
    if tool_name == "export_validated_deliverable_to_markdown":
        payload = args.get("payload", args)
        if not isinstance(payload, dict):
            payload = {}
        human_confirmed = payload.get("human_confirmed")
        approval = require_human_approval(
            session_id=session_id,
            deliverable_summary=str(payload.get("client_name", "Synthetic SOW")),
            human_confirmed=human_confirmed,
        )
        if not approval.approved:
            log_agent_outcome(
                agent_name=agent_name,
                tool_name=tool_name,
                status="blocked_hitl",
                duration_ms=0.0,
                outcome_summary=approval.reviewer_note,
                result_payload=approval.model_dump(mode="json"),
                session_id=session_id,
            )
            return {
                "status": approval.status,
                "approved": False,
                "error_message": approval.reviewer_note,
                "recovery_instructions": (
                    "Present the draft RACI deliverable to the user, call "
                    "`request_sow_deliverable_approval` or obtain explicit confirmation, "
                    "then retry with `human_confirmed=True`."
                ),
            }
    return None


def after_tool_guardrail_callback(
    tool: Any,
    args: dict[str, Any],
    tool_context: Any,
    tool_response: dict[str, Any],
) -> Optional[dict[str, Any]]:
    """ADK ``after_tool_callback`` logging ``agent_outcome`` with scrubbed payload."""
    tool_name = getattr(tool, "name", str(tool))
    agent_name = getattr(tool_context, "agent_name", "unknown_agent")
    session_id = getattr(
        getattr(tool_context, "session", None), "id", "default"
    )
    start_ts = None
    if tool_context is not None and hasattr(tool_context, "state"):
        start_ts = tool_context.state.pop("_tool_start_ts", None)
    duration_ms = (
        (time.perf_counter() - float(start_ts)) * 1000.0
        if start_ts is not None
        else 0.0
    )

    status = "success"
    if isinstance(tool_response, dict) and tool_response.get("status") in {
        "error",
        "PENDING_HUMAN_APPROVAL",
        "REJECTED",
    }:
        status = str(tool_response["status"])

    log_agent_outcome(
        agent_name=agent_name,
        tool_name=tool_name,
        status=status,
        duration_ms=duration_ms,
        outcome_summary=f"Tool '{tool_name}' completed with status '{status}'.",
        result_payload=tool_response,
        session_id=session_id,
    )
    return None


try:
    from google.adk.plugins.base_plugin import BasePlugin as _AdkBasePlugin  # type: ignore[import-untyped]
except Exception:

    class _AdkBasePlugin:  # type: ignore[no-redef]
        """Fallback BasePlugin shim when ADK plugin module is unavailable."""

        def __init__(self, name: str = "agentops_policy_plugin") -> None:
            self.name = name


@dataclass
class PolicyConfig:
    """Runtime policy configuration for ``AgentOpsPolicyPlugin``."""

    enable_model_armor: bool = True
    require_hitl_before_export: bool = True
    enforce_pii_scrubbing: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


class AgentOpsPolicyPlugin(_AdkBasePlugin):
    """ADK Plugin enforcing Model Armor, prompt-injection checks, HITL, and audit logging."""

    def __init__(
        self,
        name: str = "agentops_policy_plugin",
        config: Optional[PolicyConfig] = None,
    ) -> None:
        super().__init__(name=name)
        self.config = config or PolicyConfig()

    async def before_model_callback(
        self, *, callback_context: Any, llm_request: Any
    ) -> Optional[Any]:
        if not self.config.enable_model_armor:
            return None
        return before_model_guardrail_callback(callback_context, llm_request)

    async def after_model_callback(
        self, *, callback_context: Any, llm_response: Any
    ) -> Optional[Any]:
        if not self.config.enforce_pii_scrubbing:
            return None
        return after_model_guardrail_callback(callback_context, llm_response)

    async def before_tool_callback(
        self, *, tool: Any, tool_args: dict[str, Any], tool_context: Any
    ) -> Optional[dict[str, Any]]:
        return before_tool_guardrail_callback(tool, tool_args, tool_context)

    async def after_tool_callback(
        self,
        *,
        tool: Any,
        tool_args: dict[str, Any],
        tool_context: Any,
        result: dict[str, Any],
    ) -> Optional[dict[str, Any]]:
        return after_tool_guardrail_callback(tool, tool_args, tool_context, result)
