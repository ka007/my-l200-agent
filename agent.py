"""Google ADK multi-agent orchestration for RACI & SOW Scope Demarcation.

Implements the Agent Studio visual orchestration topology:
- User input -> ``coordinator_agent`` (Supervisor / Orchestrator, ``gemini-2.5-pro``)
- Bidirectional routing: ``coordinator_agent`` <-> ``discovery_agent`` (``gemini-2.5-flash``)
- Bidirectional routing: ``coordinator_agent`` <-> ``specialist_agent`` (``gemini-2.5-flash``)

Integrates:
- Strategic model routing (Pro for orchestration/compilation, Flash for fast subagent tasks).
- Guardrails & Model Armor callbacks + ``AgentOpsPolicyPlugin``.
- ADK conversation compaction configuration (``build_adk_compaction_config``).
- OpenTelemetry distributed tracing, structured JSON logging, and async memory consolidation.
"""

from __future__ import annotations

from typing import Any, Optional

from google.adk.agents import LlmAgent
from google.adk.tools import FunctionTool

from guardrails import (
    AgentOpsPolicyPlugin,
    after_model_guardrail_callback,
    after_tool_guardrail_callback,
    before_model_guardrail_callback,
    before_tool_guardrail_callback,
)
from observability import (
    configure_logging,
    configure_tracing,
    get_logger,
    start_traced_span,
    trace_span,
)
from prompts import (
    COORDINATOR_AGENT_INSTRUCTION,
    DISCOVERY_AGENT_INSTRUCTION,
    SPECIALIST_AGENT_INSTRUCTION,
)
from secrets_manager import bootstrap_api_key_env
from session_store import DEFAULT_SESSION_STORE, build_adk_compaction_config
from tools import (
    export_validated_deliverable_to_markdown,
    generate_specialist_recommendations,
    request_sow_deliverable_approval,
    validate_domain_inputs,
)

configure_logging()
configure_tracing()
bootstrap_api_key_env()

logger = get_logger("agentops.agent")

# Strategic Model Routing constants
COORDINATOR_MODEL = "gemini-2.5-pro"
SUBAGENT_MODEL = "gemini-2.5-flash"


discovery_agent = LlmAgent(
    name="discovery_agent",
    model=SUBAGENT_MODEL,
    description=(
        "Discovery Specialist local subagent that interviews the user step-by-step "
        "to collect the 3 synthetic SOW discovery inputs (client & goals, delivery "
        "parties, key workstreams), validates them, and returns control to coordinator_agent."
    ),
    instruction=DISCOVERY_AGENT_INSTRUCTION,
    tools=[FunctionTool(func=validate_domain_inputs)],
    disallow_transfer_to_parent=False,
    disallow_transfer_to_peers=True,
    before_model_callback=before_model_guardrail_callback,
    after_model_callback=after_model_guardrail_callback,
    before_tool_callback=before_tool_guardrail_callback,
    after_tool_callback=after_tool_guardrail_callback,
)


specialist_agent = LlmAgent(
    name="specialist_agent",
    model=SUBAGENT_MODEL,
    description=(
        "Delivery Solutions Architect local subagent that analyzes the 3-part "
        "discovery inputs from coordinator_agent, produces a RACI demarcation matrix, "
        "identifies scoping overlaps, formulates 3-4 synthetic deal assumptions, and "
        "returns the structured technical analysis to coordinator_agent."
    ),
    instruction=SPECIALIST_AGENT_INSTRUCTION,
    tools=[FunctionTool(func=generate_specialist_recommendations)],
    disallow_transfer_to_parent=False,
    disallow_transfer_to_peers=True,
    before_model_callback=before_model_guardrail_callback,
    after_model_callback=after_model_guardrail_callback,
    before_tool_callback=before_tool_guardrail_callback,
    after_tool_callback=after_tool_guardrail_callback,
)


coordinator_agent = LlmAgent(
    name="coordinator_agent",
    model=COORDINATOR_MODEL,
    description=(
        "Engagement Lead supervisor/orchestrator managing the end-to-end RACI and "
        "SOW Scope Demarcation workflow across discovery_agent and specialist_agent."
    ),
    instruction=COORDINATOR_AGENT_INSTRUCTION,
    sub_agents=[discovery_agent, specialist_agent],
    tools=[
        FunctionTool(func=request_sow_deliverable_approval),
        FunctionTool(func=export_validated_deliverable_to_markdown),
    ],
    before_model_callback=before_model_guardrail_callback,
    after_model_callback=after_model_guardrail_callback,
    before_tool_callback=before_tool_guardrail_callback,
    after_tool_callback=after_tool_guardrail_callback,
)

# Standard ADK root entrypoint
root_agent = coordinator_agent

# ADK Compaction & Policy Plugin configuration
compaction_config = build_adk_compaction_config(
    compaction_interval=8,
    overlap_size=2,
)
policy_plugin = AgentOpsPolicyPlugin()


def create_adk_app() -> Optional[Any]:
    """Create the ADK ``App`` instance with compaction and policy plugin when supported."""
    try:
        from google.adk.apps.app import App  # type: ignore[import-untyped]

        kwargs: dict[str, Any] = {
            "name": "raci_demarcation_system",
            "root_agent": root_agent,
        }
        if hasattr(compaction_config, "compaction_interval"):
            kwargs["events_compaction_config"] = compaction_config
        try:
            return App(**kwargs, plugins=[policy_plugin])
        except TypeError:
            return App(**kwargs)
    except Exception as exc:
        logger.info("adk_app_wrapper_skipped", reason=str(exc))
        return None


app = create_adk_app()


@trace_span("agent.run_workflow_query")
async def run_workflow_query(
    user_query: str,
    *,
    session_id: str = "default",
    user_id: str = "synthetic_consultant",
) -> str:
    """Execute an end-to-end ADK runner invocation with distributed tracing and async memory.

    Args:
        user_query: User prompt entering ``coordinator_agent``.
        session_id: Persistent session identifier.
        user_id: Synthetic user identifier.

    Returns:
        Final compiled response string from the multi-agent workflow.
    """
    from google.adk.runners import Runner  # type: ignore[import-untyped]
    from google.adk.sessions import InMemorySessionService  # type: ignore[import-untyped]
    from google.genai import types  # type: ignore[import-untyped]

    with start_traced_span(
        "agent.workflow_execution",
        {"session_id": session_id, "root_agent": root_agent.name},
    ):
        session_service = InMemorySessionService()
        await session_service.create_session(
            app_name="raci_demarcation_system",
            user_id=user_id,
            session_id=session_id,
        )
        runner = Runner(
            agent=root_agent,
            app_name="raci_demarcation_system",
            session_service=session_service,
        )

        content = types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_query)],
        )
        final_chunks: list[str] = []
        async for event in runner.run_async(
            user_id=user_id,
            session_id=session_id,
            new_message=content,
        ):
            if getattr(event, "is_final_response", lambda: False)():
                event_content = getattr(event, "content", None)
                for part in getattr(event_content, "parts", None) or []:
                    if getattr(part, "text", None):
                        final_chunks.append(part.text)

        final_answer = "\n".join(final_chunks).strip()
        DEFAULT_SESSION_STORE.schedule_memory_consolidation(
            session_id,
            [
                {"role": "user", "content": user_query},
                {"role": "assistant", "content": final_answer},
            ],
        )
        return final_answer
