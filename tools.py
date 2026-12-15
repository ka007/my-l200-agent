"""Domain tools with strict Pydantic schemas, guided error handling, and audit logging.

Provides specialized consulting SOW & RACI demarcation tools:
- ``validate_domain_inputs``: Validates the 3-part synthetic discovery inputs.
- ``generate_specialist_recommendations``: Produces the RACI matrix, scoping overlap
  boundaries, and 3-4 margin-protecting synthetic deal assumptions.
- ``request_sow_deliverable_approval``: Enforces Human-in-the-Loop confirmation prior
  to final deliverable export.
- ``export_validated_deliverable_to_markdown``: Compiles, self-evaluates, and exports
  the final Markdown SOW deliverable.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from guardrails import (
    model_armor_check,
    require_human_approval,
    self_evaluate_deliverable,
)
from observability import (
    get_logger,
    log_agent_intent,
    log_agent_outcome,
    scrub_pii,
    start_traced_span,
)
from session_store import DEFAULT_SESSION_STORE

logger = get_logger("agentops.tools")

RaciRole = Literal["R", "A", "C", "I", "R/A"]


class DomainInputsRequest(BaseModel):
    """Strict input schema for validating the 3-part synthetic discovery inputs."""

    model_config = ConfigDict(extra="forbid")

    client_name: str = Field(
        ...,
        min_length=2,
        max_length=120,
        description="Fictional synthetic client name (e.g., 'Novus Telco' or 'Cymbal Logistics').",
    )
    business_goals: str = Field(
        ...,
        min_length=10,
        max_length=1000,
        description="Core synthetic business and modernization goals for the engagement.",
    )
    delivery_parties: list[str] = Field(
        ...,
        min_length=2,
        max_length=10,
        description="Delivery parties involved (e.g., Google Cloud Consulting, SI Partner, Client IT).",
    )
    workstreams: list[str] = Field(
        ...,
        min_length=1,
        max_length=12,
        description="Key delivery workstreams (e.g., Cloud Foundations, Application Migration, Post-Go-Live Support).",
    )
    target_cloud_services: list[str] = Field(
        default_factory=lambda: ["Google Kubernetes Engine", "Cloud Run", "Cloud SQL", "Firestore"],
        max_length=15,
        description="Target Google Cloud services in scope.",
    )
    session_id: str = Field(
        default="default",
        min_length=1,
        max_length=100,
        description="Active session identifier for persistence.",
    )

    @field_validator("delivery_parties", "workstreams")
    @classmethod
    def _non_empty_items(cls, values: list[str]) -> list[str]:
        cleaned = [v.strip() for v in values if v and v.strip()]
        if not cleaned:
            raise ValueError("List must contain at least one non-empty item.")
        return cleaned


class DomainInputsResponse(BaseModel):
    """Strict output schema returned by ``validate_domain_inputs``."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["success", "error"]
    is_valid: bool
    summary_markdown: str = ""
    normalized_inputs: Optional[dict[str, Any]] = None
    error_message: str = ""
    recovery_instructions: str = ""


class RaciWorkstreamRow(BaseModel):
    """Strict schema representing one workstream row in the RACI matrix."""

    model_config = ConfigDict(extra="forbid")

    workstream: str = Field(..., min_length=2, max_length=150)
    key_activities: str = Field(..., min_length=3, max_length=300)
    google_cloud_consulting: RaciRole
    partner: RaciRole
    client_it: RaciRole
    demarcation_boundary: str = Field(..., min_length=5, max_length=400)


class SpecialistAnalysisRequest(BaseModel):
    """Strict input schema for ``generate_specialist_recommendations``."""

    model_config = ConfigDict(extra="forbid")

    client_name: str = Field(..., min_length=2, max_length=120)
    business_goals: str = Field(..., min_length=10, max_length=1000)
    delivery_parties: list[str] = Field(..., min_length=2, max_length=10)
    workstreams: list[str] = Field(..., min_length=1, max_length=12)
    target_cloud_services: list[str] = Field(
        default_factory=lambda: ["Google Kubernetes Engine", "Cloud Run", "Firestore"],
        max_length=15,
    )
    session_id: str = Field(default="default", min_length=1, max_length=100)


class SpecialistAnalysisResponse(BaseModel):
    """Strict output schema for ``generate_specialist_recommendations``."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["success", "error"]
    client_name: str = ""
    raci_matrix: list[RaciWorkstreamRow] = Field(default_factory=list)
    scoping_overlaps: list[str] = Field(default_factory=list)
    deal_assumptions: list[str] = Field(default_factory=list)
    deal_risks: list[str] = Field(default_factory=list)
    error_message: str = ""
    recovery_instructions: str = ""


class HumanApprovalRequest(BaseModel):
    """Strict input schema for ``request_sow_deliverable_approval``."""

    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(default="default", min_length=1, max_length=100)
    client_name: str = Field(..., min_length=2, max_length=120)
    deliverable_summary: str = Field(..., min_length=10, max_length=2000)
    human_confirmed: Optional[bool] = Field(
        default=None,
        description="Explicit human reviewer decision (True to approve, False to reject, None to request).",
    )


class HumanApprovalResponse(BaseModel):
    """Strict output schema for ``request_sow_deliverable_approval``."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["APPROVED", "REJECTED", "PENDING_HUMAN_APPROVAL", "error"]
    approved: bool
    reviewer_note: str
    approval_token: str = ""
    recovery_instructions: str = ""


class ExportDeliverableRequest(BaseModel):
    """Strict input schema for ``export_validated_deliverable_to_markdown``."""

    model_config = ConfigDict(extra="forbid")

    client_name: str = Field(..., min_length=2, max_length=120)
    business_goals: str = Field(..., min_length=10, max_length=1000)
    target_cloud_services: list[str] = Field(..., min_length=1, max_length=15)
    raci_matrix: list[RaciWorkstreamRow] = Field(..., min_length=1, max_length=20)
    scoping_overlaps: list[str] = Field(..., min_length=1, max_length=15)
    deal_assumptions: list[str] = Field(..., min_length=3, max_length=10)
    deal_risks: list[str] = Field(default_factory=list, max_length=10)
    human_confirmed: Optional[bool] = Field(
        default=None,
        description="Must be True or backed by an active HITL approval token in session.",
    )
    session_id: str = Field(default="default", min_length=1, max_length=100)
    output_filename: Optional[str] = Field(
        default=None,
        max_length=120,
        description="Optional relative Markdown filename inside ./deliverables/.",
    )


class ExportDeliverableResponse(BaseModel):
    """Strict output schema for ``export_validated_deliverable_to_markdown``."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["success", "PENDING_HUMAN_APPROVAL", "REJECTED", "error"]
    approved: bool = False
    self_eval_passed: bool = False
    self_eval_score: float = 0.0
    markdown_deliverable: str = ""
    exported_path: str = ""
    error_message: str = ""
    recovery_instructions: str = ""


def _build_raci_row_for_workstream(workstream: str) -> RaciWorkstreamRow:
    """Derive deterministic, consulting-grade RACI demarcation for a workstream."""
    lowered = workstream.lower()
    if any(k in lowered for k in ("foundation", "landing zone", "network", "security", "iam")):
        return RaciWorkstreamRow(
            workstream=workstream,
            key_activities="Landing zone architecture, VPC/IAM guardrails, and GCP baseline review",
            google_cloud_consulting="A",
            partner="R",
            client_it="C",
            demarcation_boundary=(
                "Google Cloud Consulting owns reference architecture sign-off and best-practice "
                "advisory; SI Partner executes Terraform/IaC provisioning; Client IT provides "
                "enterprise network/IAM policy approvals."
            ),
        )
    if any(k in lowered for k in ("migrat", "moderniz", "application", "data", "crm")):
        return RaciWorkstreamRow(
            workstream=workstream,
            key_activities="Workload refactoring, CI/CD cutover, and data migration execution",
            google_cloud_consulting="C",
            partner="R",
            client_it="A",
            demarcation_boundary=(
                "SI Partner is Responsible for hands-on migration and testing sprints; "
                "Google Cloud Consulting provides targeted architectural unblockers; "
                "Client IT holds final cutover and business acceptance accountability."
            ),
        )
    if any(k in lowered for k in ("support", "operat", "post-go-live", "sre", "handover")):
        return RaciWorkstreamRow(
            workstream=workstream,
            key_activities="Hypercare runbooks, Day-2 SRE observability, and knowledge transfer",
            google_cloud_consulting="I",
            partner="C",
            client_it="R/A",
            demarcation_boundary=(
                "Client IT assumes Day-2 operational ownership (R/A) after a 2-week Partner-led "
                "hypercare transition; Google Cloud Consulting remains Informed via Cloud Support."
            ),
        )
    return RaciWorkstreamRow(
        workstream=workstream,
        key_activities="Workstream design workshops, implementation tracking, and readiness validation",
        google_cloud_consulting="C",
        partner="R",
        client_it="A",
        demarcation_boundary=(
            "SI Partner leads day-to-day delivery execution; Google Cloud Consulting advises on "
            "Google Cloud patterns; Client IT owns business sign-off and dependency resolution."
        ),
    )


def validate_domain_inputs(payload: DomainInputsRequest) -> dict[str, Any]:
    """Validate and normalize the 3-part synthetic discovery inputs for SOW demarcation.

    Ensures all three required discovery inputs (fictional client & business goals,
    delivery parties, and key delivery workstreams) satisfy strict schema rules,
    pass Model Armor / prompt-injection screening, and contain zero PII before
    persisting to session memory.

    Args:
        payload: ``DomainInputsRequest`` containing ``client_name``,
            ``business_goals``, ``delivery_parties``, ``workstreams``,
            ``target_cloud_services``, and ``session_id``.

    Returns:
        Dictionary conforming to ``DomainInputsResponse`` with validation status,
        structured summary Markdown, and guided recovery steps if validation fails.
    """
    start_ts = time.perf_counter()
    session_id = "default"
    if isinstance(payload, dict):
        session_id = str(payload.get("session_id", "default"))
    elif isinstance(payload, DomainInputsRequest):
        session_id = payload.session_id

    log_agent_intent(
        agent_name="discovery_agent",
        tool_name="validate_domain_inputs",
        intent_summary="Validate 3-part synthetic discovery inputs and persist to session.",
        arguments=payload.model_dump(mode="json") if isinstance(payload, BaseModel) else payload,
        session_id=session_id,
    )

    try:
        with start_traced_span("tools.validate_domain_inputs", {"session_id": session_id}):
            validated = (
                payload
                if isinstance(payload, DomainInputsRequest)
                else DomainInputsRequest.model_validate(payload)
            )
            combined_text = (
                f"{validated.client_name}\n{validated.business_goals}\n"
                + "\n".join(validated.delivery_parties)
                + "\n"
                + "\n".join(validated.workstreams)
            )
            armor = model_armor_check(combined_text)
            if not armor.allowed:
                resp = DomainInputsResponse(
                    status="error",
                    is_valid=False,
                    error_message=armor.reason,
                    recovery_instructions=(
                        "Replace any real names, emails, keys, or injection-like phrasing "
                        "with strictly synthetic placeholder data (e.g., 'Novus Telco') "
                        "and re-run validate_domain_inputs."
                    ),
                )
                result = resp.model_dump(mode="json")
                log_agent_outcome(
                    agent_name="discovery_agent",
                    tool_name="validate_domain_inputs",
                    status="error",
                    duration_ms=(time.perf_counter() - start_ts) * 1000.0,
                    outcome_summary=armor.reason,
                    result_payload=result,
                    session_id=validated.session_id,
                )
                return result

            normalized = scrub_pii(validated.model_dump(mode="json"))
            summary_md = (
                f"- **Input 1 (Client & Goals):** {normalized['client_name']} — "
                f"{normalized['business_goals']}\n"
                f"- **Input 2 (Delivery Parties):** {', '.join(normalized['delivery_parties'])}\n"
                f"- **Input 3 (Key Workstreams):** {', '.join(normalized['workstreams'])}\n"
                f"- **Target Cloud Services:** {', '.join(normalized['target_cloud_services'])}"
            )

            DEFAULT_SESSION_STORE.schedule_memory_consolidation(
                validated.session_id,
                [{"role": "discovery_summary", "content": summary_md}],
            )

            resp = DomainInputsResponse(
                status="success",
                is_valid=True,
                summary_markdown=summary_md,
                normalized_inputs=normalized,
            )
            result = resp.model_dump(mode="json")
            log_agent_outcome(
                agent_name="discovery_agent",
                tool_name="validate_domain_inputs",
                status="success",
                duration_ms=(time.perf_counter() - start_ts) * 1000.0,
                outcome_summary="Discovery inputs validated and scheduled for async memory consolidation.",
                result_payload=result,
                session_id=validated.session_id,
            )
            return result
    except ValidationError as exc:
        resp = DomainInputsResponse(
            status="error",
            is_valid=False,
            error_message=f"Schema validation failed: {exc.errors()[0]['msg']}",
            recovery_instructions=(
                "Ensure payload matches DomainInputsRequest with only allowed fields "
                "(client_name, business_goals, delivery_parties, workstreams, "
                "target_cloud_services, session_id) and non-empty values."
            ),
        )
        result = resp.model_dump(mode="json")
        log_agent_outcome(
            agent_name="discovery_agent",
            tool_name="validate_domain_inputs",
            status="error",
            duration_ms=(time.perf_counter() - start_ts) * 1000.0,
            outcome_summary=resp.error_message,
            result_payload=result,
            session_id=session_id,
        )
        return result
    except Exception as exc:
        resp = DomainInputsResponse(
            status="error",
            is_valid=False,
            error_message=f"Unexpected error during domain input validation: {exc}",
            recovery_instructions=(
                "Verify synthetic discovery inputs are well-formed strings/lists and retry."
            ),
        )
        result = resp.model_dump(mode="json")
        log_agent_outcome(
            agent_name="discovery_agent",
            tool_name="validate_domain_inputs",
            status="error",
            duration_ms=(time.perf_counter() - start_ts) * 1000.0,
            outcome_summary=resp.error_message,
            result_payload=result,
            session_id=session_id,
        )
        return result


def generate_specialist_recommendations(
    payload: SpecialistAnalysisRequest,
) -> dict[str, Any]:
    """Analyze 3-part discovery inputs and synthesize a RACI demarcation framework.

    Maps each delivery workstream to explicit Responsible/Accountable/Consulted/Informed
    assignments across Google Cloud Consulting, Partner, and Client IT, identifies
    potential scoping overlaps, and formulates 4 standard synthetic deal assumptions and
    delivery risks to protect margin.

    Args:
        payload: ``SpecialistAnalysisRequest`` containing validated discovery inputs.

    Returns:
        Dictionary conforming to ``SpecialistAnalysisResponse`` with RACI rows,
        scoping overlap mitigations, deal assumptions, and deal risks.
    """
    start_ts = time.perf_counter()
    session_id = (
        payload.get("session_id", "default")
        if isinstance(payload, dict)
        else getattr(payload, "session_id", "default")
    )

    log_agent_intent(
        agent_name="specialist_agent",
        tool_name="generate_specialist_recommendations",
        intent_summary="Generate RACI demarcation matrix, overlap boundaries, and deal assumptions.",
        arguments=payload.model_dump(mode="json") if isinstance(payload, BaseModel) else payload,
        session_id=session_id,
    )

    try:
        with start_traced_span(
            "tools.generate_specialist_recommendations", {"session_id": session_id}
        ):
            validated = (
                payload
                if isinstance(payload, SpecialistAnalysisRequest)
                else SpecialistAnalysisRequest.model_validate(payload)
            )
            armor = model_armor_check(
                f"{validated.client_name} {validated.business_goals}"
            )
            if not armor.allowed:
                resp = SpecialistAnalysisResponse(
                    status="error",
                    error_message=armor.reason,
                    recovery_instructions=(
                        "Sanitize client_name and business_goals to strictly synthetic "
                        "content and re-invoke generate_specialist_recommendations."
                    ),
                )
                result = resp.model_dump(mode="json")
                log_agent_outcome(
                    agent_name="specialist_agent",
                    tool_name="generate_specialist_recommendations",
                    status="error",
                    duration_ms=(time.perf_counter() - start_ts) * 1000.0,
                    outcome_summary=armor.reason,
                    result_payload=result,
                    session_id=validated.session_id,
                )
                return result

            raci_rows = [
                _build_raci_row_for_workstream(ws) for ws in validated.workstreams
            ]
            scoping_overlaps = [
                (
                    "Architecture Advisory vs. Hands-On Execution: Google Cloud Consulting "
                    "provides reference architecture review and enablement workshops (Advisory), "
                    "while the SI Partner executes Terraform modules, CI/CD pipelines, and "
                    "workload migration sprints (Delivery)."
                ),
                (
                    "Cutover & Security Sign-Off Boundary: Client IT retains production change "
                    "approval and enterprise IAM policy sign-off so neither Partner nor Google "
                    "Cloud Consulting holds unilateral production release authority."
                ),
                (
                    "Hypercare vs. Day-2 Operations: SI Partner leads a time-boxed 14-day "
                    "post-go-live stabilization window; Client IT transitions to full L1/L2 "
                    "operations upon exit criteria sign-off."
                ),
            ]
            deal_assumptions = [
                (
                    f"Fixed Advisory Cap (Synthetic): Google Cloud Consulting engagement for "
                    f"{validated.client_name} is scoped as time-boxed architectural advisory "
                    "(e.g., up to 120 consulting hours across 8 weeks) with zero custom "
                    "application coding."
                ),
                (
                    "Client Staffing Prerequisite: Client IT will assign a named Technical "
                    "Lead, Network/Security Architect, and Product Owner within 5 business "
                    "days of SOW kickoff."
                ),
                (
                    "Partner Delivery Readiness: The SI Partner brings certified Google Cloud "
                    "engineers and owns end-to-end sprint velocity, automated testing, and "
                    "defect remediation."
                ),
                (
                    "Environment & Licensing Readiness: Synthetic target Google Cloud projects, "
                    "billing accounts, and third-party SaaS/CRM API test sandboxes are "
                    "provisioned prior to Sprint 1."
                ),
            ]
            deal_risks = [
                (
                    "Scoping Creep Risk: Unplanned legacy CRM customizations may shift "
                    "advisory hours into implementation; mitigated via formal Change Request gate."
                ),
                (
                    "Dependency Bottleneck Risk: Delayed Client IT firewall/IAM approvals "
                    "may stall Partner migration waves; mitigated via weekly Steering Committee review."
                ),
            ]

            DEFAULT_SESSION_STORE.schedule_memory_consolidation(
                validated.session_id,
                [
                    {
                        "role": "specialist_analysis",
                        "content": (
                            f"Generated {len(raci_rows)} RACI rows and "
                            f"{len(deal_assumptions)} deal assumptions for {validated.client_name}."
                        ),
                    }
                ],
            )

            resp = SpecialistAnalysisResponse(
                status="success",
                client_name=str(scrub_pii(validated.client_name)),
                raci_matrix=raci_rows,
                scoping_overlaps=scoping_overlaps,
                deal_assumptions=deal_assumptions,
                deal_risks=deal_risks,
            )
            result = resp.model_dump(mode="json")
            log_agent_outcome(
                agent_name="specialist_agent",
                tool_name="generate_specialist_recommendations",
                status="success",
                duration_ms=(time.perf_counter() - start_ts) * 1000.0,
                outcome_summary="Generated RACI demarcation matrix and deal assumptions.",
                result_payload=result,
                session_id=validated.session_id,
            )
            return result
    except ValidationError as exc:
        resp = SpecialistAnalysisResponse(
            status="error",
            error_message=f"Schema validation failed: {exc.errors()[0]['msg']}",
            recovery_instructions=(
                "Provide valid SpecialistAnalysisRequest fields (client_name, "
                "business_goals, delivery_parties, workstreams) without extra properties."
            ),
        )
        result = resp.model_dump(mode="json")
        log_agent_outcome(
            agent_name="specialist_agent",
            tool_name="generate_specialist_recommendations",
            status="error",
            duration_ms=(time.perf_counter() - start_ts) * 1000.0,
            outcome_summary=resp.error_message,
            result_payload=result,
            session_id=session_id,
        )
        return result
    except Exception as exc:
        resp = SpecialistAnalysisResponse(
            status="error",
            error_message=f"Failed to generate specialist recommendations: {exc}",
            recovery_instructions="Check discovery inputs and retry specialist analysis.",
        )
        result = resp.model_dump(mode="json")
        log_agent_outcome(
            agent_name="specialist_agent",
            tool_name="generate_specialist_recommendations",
            status="error",
            duration_ms=(time.perf_counter() - start_ts) * 1000.0,
            outcome_summary=resp.error_message,
            result_payload=result,
            session_id=session_id,
        )
        return result


def request_sow_deliverable_approval(payload: HumanApprovalRequest) -> dict[str, Any]:
    """Request or record Human-in-the-Loop approval before exporting the SOW deliverable.

    Args:
        payload: ``HumanApprovalRequest`` specifying ``session_id``, ``client_name``,
            ``deliverable_summary``, and optional ``human_confirmed`` boolean.

    Returns:
        Dictionary conforming to ``HumanApprovalResponse`` with approval state and
        actionable next-step instructions.
    """
    start_ts = time.perf_counter()
    session_id = (
        payload.get("session_id", "default")
        if isinstance(payload, dict)
        else getattr(payload, "session_id", "default")
    )

    log_agent_intent(
        agent_name="coordinator_agent",
        tool_name="request_sow_deliverable_approval",
        intent_summary="Request or verify Human-in-the-Loop confirmation before SOW export.",
        arguments=payload.model_dump(mode="json") if isinstance(payload, BaseModel) else payload,
        session_id=session_id,
    )

    try:
        with start_traced_span(
            "tools.request_sow_deliverable_approval", {"session_id": session_id}
        ):
            validated = (
                payload
                if isinstance(payload, HumanApprovalRequest)
                else HumanApprovalRequest.model_validate(payload)
            )
            hitl = require_human_approval(
                session_id=validated.session_id,
                deliverable_summary=(
                    f"{validated.client_name}: {validated.deliverable_summary}"
                ),
                human_confirmed=validated.human_confirmed,
            )
            recovery = (
                ""
                if hitl.approved
                else (
                    "Ask the human Engagement Lead to review the proposed RACI matrix "
                    "and deal assumptions, then call request_sow_deliverable_approval "
                    "or export_validated_deliverable_to_markdown with human_confirmed=True."
                )
            )
            resp = HumanApprovalResponse(
                status=hitl.status,  # type: ignore[arg-type]
                approved=hitl.approved,
                reviewer_note=hitl.reviewer_note,
                approval_token=hitl.approval_token,
                recovery_instructions=recovery,
            )
            result = resp.model_dump(mode="json")
            log_agent_outcome(
                agent_name="coordinator_agent",
                tool_name="request_sow_deliverable_approval",
                status="success" if hitl.approved else hitl.status,
                duration_ms=(time.perf_counter() - start_ts) * 1000.0,
                outcome_summary=hitl.reviewer_note,
                result_payload=result,
                session_id=validated.session_id,
            )
            return result
    except Exception as exc:
        resp = HumanApprovalResponse(
            status="error",
            approved=False,
            reviewer_note=f"Approval hook failed: {exc}",
            recovery_instructions=(
                "Provide valid HumanApprovalRequest fields (session_id, client_name, "
                "deliverable_summary, human_confirmed) and retry."
            ),
        )
        result = resp.model_dump(mode="json")
        log_agent_outcome(
            agent_name="coordinator_agent",
            tool_name="request_sow_deliverable_approval",
            status="error",
            duration_ms=(time.perf_counter() - start_ts) * 1000.0,
            outcome_summary=resp.reviewer_note,
            result_payload=result,
            session_id=session_id,
        )
        return result


def export_validated_deliverable_to_markdown(
    payload: ExportDeliverableRequest,
) -> dict[str, Any]:
    """Compile, self-evaluate, and export the final synthetic SOW RACI Markdown deliverable.

    Enforces Human-in-the-Loop approval (``require_human_approval``) and runs
    ``self_evaluate_deliverable`` quality/security checks prior to returning or
    writing the final Markdown report.

    Args:
        payload: ``ExportDeliverableRequest`` containing project metadata, RACI rows,
            scoping overlaps, deal assumptions, risks, and HITL confirmation flag.

    Returns:
        Dictionary conforming to ``ExportDeliverableResponse`` with the rendered
        Markdown deliverable, self-evaluation score, and optional file path.
    """
    start_ts = time.perf_counter()
    session_id = (
        payload.get("session_id", "default")
        if isinstance(payload, dict)
        else getattr(payload, "session_id", "default")
    )

    log_agent_intent(
        agent_name="coordinator_agent",
        tool_name="export_validated_deliverable_to_markdown",
        intent_summary="Compile, self-evaluate, and export final Markdown SOW deliverable.",
        arguments=payload.model_dump(mode="json") if isinstance(payload, BaseModel) else payload,
        session_id=session_id,
    )

    try:
        with start_traced_span(
            "tools.export_validated_deliverable_to_markdown",
            {"session_id": session_id},
        ):
            validated = (
                payload
                if isinstance(payload, ExportDeliverableRequest)
                else ExportDeliverableRequest.model_validate(payload)
            )

            approval = require_human_approval(
                session_id=validated.session_id,
                deliverable_summary=f"Final SOW RACI Deliverable for {validated.client_name}",
                human_confirmed=validated.human_confirmed,
            )
            if not approval.approved:
                resp = ExportDeliverableResponse(
                    status=approval.status,  # type: ignore[arg-type]
                    approved=False,
                    error_message=approval.reviewer_note,
                    recovery_instructions=(
                        "Obtain explicit human approval first by presenting the draft "
                        "SOW summary to the user and calling export_validated_deliverable_to_markdown "
                        "with human_confirmed=True."
                    ),
                )
                result = resp.model_dump(mode="json")
                log_agent_outcome(
                    agent_name="coordinator_agent",
                    tool_name="export_validated_deliverable_to_markdown",
                    status=approval.status,
                    duration_ms=(time.perf_counter() - start_ts) * 1000.0,
                    outcome_summary=approval.reviewer_note,
                    result_payload=result,
                    session_id=validated.session_id,
                )
                return result

            services_str = ", ".join(validated.target_cloud_services)
            raci_lines = [
                "| Workstream | Key Activities | Google Cloud Consulting | Partner | Client IT | Demarcation Boundary |",
                "|---|---|---|---|---|---|",
            ]
            for row in validated.raci_matrix:
                raci_lines.append(
                    f"| {row.workstream} | {row.key_activities} | "
                    f"{row.google_cloud_consulting} | {row.partner} | "
                    f"{row.client_it} | {row.demarcation_boundary} |"
                )

            overlap_lines = "\n".join(
                f"- {item}" for item in validated.scoping_overlaps
            )
            assumption_lines = "\n".join(
                f"- {item}" for item in validated.deal_assumptions
            )
            risk_items = validated.deal_risks or [
                "Cross-party handoff latency mitigated through weekly RACI governance checkpoints."
            ]
            risk_lines = "\n".join(f"- {item}" for item in risk_items)

            markdown_doc = str(
                scrub_pii(
                    f"# Statement of Work (SOW) Scope Demarcation & RACI Deliverable\n\n"
                    f"## Project Metadata\n"
                    f"- **Client (Synthetic):** {validated.client_name}\n"
                    f"- **Core Business Goals:** {validated.business_goals}\n"
                    f"- **Target Cloud Services:** {services_str}\n"
                    f"- **HITL Approval Token:** `{approval.approval_token}`\n\n"
                    f"## RACI Demarcation Matrix\n"
                    f"_Legend: R = Responsible, A = Accountable, C = Consulted, I = Informed_\n\n"
                    + "\n".join(raci_lines)
                    + "\n\n## Scoping Overlaps & Boundary Mitigations\n"
                    + overlap_lines
                    + "\n\n## Deal Assumptions & Risks\n"
                    + "### Deal Assumptions\n"
                    + assumption_lines
                    + "\n\n### Delivery Risks\n"
                    + risk_lines
                    + "\n"
                )
            )

            eval_res = self_evaluate_deliverable(markdown_doc)
            if not eval_res.passed:
                resp = ExportDeliverableResponse(
                    status="error",
                    approved=True,
                    self_eval_passed=False,
                    self_eval_score=eval_res.score,
                    markdown_deliverable=markdown_doc,
                    error_message="Self-evaluation failed: " + "; ".join(eval_res.issues),
                    recovery_instructions=(
                        "Fix the listed self-evaluation issues and re-export the deliverable."
                    ),
                )
                result = resp.model_dump(mode="json")
                log_agent_outcome(
                    agent_name="coordinator_agent",
                    tool_name="export_validated_deliverable_to_markdown",
                    status="error",
                    duration_ms=(time.perf_counter() - start_ts) * 1000.0,
                    outcome_summary=resp.error_message,
                    result_payload=result,
                    session_id=validated.session_id,
                )
                return result

            exported_path = ""
            if validated.output_filename:
                safe_name = Path(validated.output_filename).name
                if not safe_name.endswith(".md"):
                    safe_name = f"{safe_name}.md"
                out_dir = Path("deliverables")
                out_dir.mkdir(parents=True, exist_ok=True)
                target_path = out_dir / safe_name
                target_path.write_text(markdown_doc, encoding="utf-8")
                exported_path = str(target_path)

            DEFAULT_SESSION_STORE.schedule_memory_consolidation(
                validated.session_id,
                [
                    {
                        "role": "final_deliverable",
                        "content": f"Exported validated SOW RACI Markdown for {validated.client_name}.",
                    }
                ],
            )

            resp = ExportDeliverableResponse(
                status="success",
                approved=True,
                self_eval_passed=True,
                self_eval_score=eval_res.score,
                markdown_deliverable=markdown_doc,
                exported_path=exported_path,
            )
            result = resp.model_dump(mode="json")
            log_agent_outcome(
                agent_name="coordinator_agent",
                tool_name="export_validated_deliverable_to_markdown",
                status="success",
                duration_ms=(time.perf_counter() - start_ts) * 1000.0,
                outcome_summary="Compiled and exported validated SOW Markdown deliverable.",
                result_payload=result,
                session_id=validated.session_id,
            )
            return result
    except ValidationError as exc:
        resp = ExportDeliverableResponse(
            status="error",
            error_message=f"Schema validation failed: {exc.errors()[0]['msg']}",
            recovery_instructions=(
                "Ensure payload conforms to ExportDeliverableRequest without extra fields "
                "and includes at least 1 RACI row and 3 deal assumptions."
            ),
        )
        result = resp.model_dump(mode="json")
        log_agent_outcome(
            agent_name="coordinator_agent",
            tool_name="export_validated_deliverable_to_markdown",
            status="error",
            duration_ms=(time.perf_counter() - start_ts) * 1000.0,
            outcome_summary=resp.error_message,
            result_payload=result,
            session_id=session_id,
        )
        return result
    except Exception as exc:
        resp = ExportDeliverableResponse(
            status="error",
            error_message=f"Deliverable export failed: {exc}",
            recovery_instructions=(
                "Verify RACI matrix rows, deal assumptions, and human_confirmed flag, then retry."
            ),
        )
        result = resp.model_dump(mode="json")
        log_agent_outcome(
            agent_name="coordinator_agent",
            tool_name="export_validated_deliverable_to_markdown",
            status="error",
            duration_ms=(time.perf_counter() - start_ts) * 1000.0,
            outcome_summary=resp.error_message,
            result_payload=result,
            session_id=session_id,
        )
        return result
