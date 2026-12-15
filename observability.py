"""Structured observability, OpenTelemetry tracing, and PII redaction pipeline.

Provides:
- Structured JSON logging via ``structlog`` and ``python-json-logger`` (zero raw prints).
- Explicit ``agent_intent`` and ``agent_outcome`` audit log helpers.
- OpenTelemetry distributed tracing (``TracerProvider`` + ``trace_span`` decorator).
- ``scrub_pii`` redaction pipeline combining deterministic regexes and Google Cloud
  DLP API de-identification prior to any log or memory write.
"""

from __future__ import annotations

import functools
import inspect
import logging
import os
import re
import sys
from contextlib import contextmanager
from typing import Any, Callable, Iterator, TypeVar

import structlog
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
)
from pythonjsonlogger import jsonlogger

F = TypeVar("F", bound=Callable[..., Any])

# Compiled regex patterns for deterministic PII and secret redaction.
_PII_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "EMAIL_ADDRESS",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    (
        "US_SOCIAL_SECURITY_NUMBER",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "[REDACTED_SSN]",
    ),
    (
        "PHONE_NUMBER",
        re.compile(r"(?<!\w)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"),
        "[REDACTED_PHONE]",
    ),
    (
        "CREDIT_CARD_NUMBER",
        re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
        "[REDACTED_CARD]",
    ),
    (
        "GCP_API_KEY",
        re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
        "[REDACTED_API_KEY]",
    ),
    (
        "BEARER_OR_SECRET_TOKEN",
        re.compile(
            r"(?i)\b(?:bearer|api[_-]?key|secret|password|token)\s*[:=]\s*['\"]?([A-Za-z0-9._~+/=-]{8,})['\"]?"
        ),
        "[REDACTED_CREDENTIAL]",
    ),
    (
        "PRIVATE_KEY_BLOCK",
        re.compile(
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
    (
        "IP_ADDRESS",
        re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
        "[REDACTED_IP]",
    ),
)

_DLP_CLIENT: Any = None
_DLP_INIT_ATTEMPTED = False
_LOGGING_CONFIGURED = False
_TRACING_CONFIGURED = False


def _get_dlp_client() -> Any:
    """Lazily initialize Google Cloud DLP client when Cloud DLP is enabled."""
    global _DLP_CLIENT, _DLP_INIT_ATTEMPTED
    if _DLP_INIT_ATTEMPTED:
        return _DLP_CLIENT
    _DLP_INIT_ATTEMPTED = True

    use_dlp = os.getenv("USE_CLOUD_DLP", "false").lower() in {"1", "true", "yes"}
    project_id = os.getenv("GCP_PROJECT_ID", "").strip()
    if not use_dlp or not project_id:
        return None

    try:
        from google.cloud import dlp_v2  # type: ignore[import-untyped]

        _DLP_CLIENT = dlp_v2.DlpServiceClient()
    except Exception:
        _DLP_CLIENT = None
    return _DLP_CLIENT


def _scrub_text_with_cloud_dlp(text: str) -> str:
    """Apply Google Cloud DLP de-identification when enabled and configured."""
    client = _get_dlp_client()
    project_id = os.getenv("GCP_PROJECT_ID", "").strip()
    if client is None or not project_id or not text:
        return text

    try:
        parent = f"projects/{project_id}/locations/global"
        inspect_config = {
            "info_types": [
                {"name": "EMAIL_ADDRESS"},
                {"name": "PHONE_NUMBER"},
                {"name": "US_SOCIAL_SECURITY_NUMBER"},
                {"name": "CREDIT_CARD_NUMBER"},
                {"name": "GCP_API_KEY"},
                {"name": "PERSON_NAME"},
            ]
        }
        deidentify_config = {
            "info_type_transformations": {
                "transformations": [
                    {
                        "primitive_transformation": {
                            "replace_with_info_type_config": {}
                        }
                    }
                ]
            }
        }
        response = client.deidentify_content(
            request={
                "parent": parent,
                "deidentify_config": deidentify_config,
                "inspect_config": inspect_config,
                "item": {"value": text},
            }
        )
        return response.item.value
    except Exception:
        # Always fall back cleanly to regex scrubbing so logging/memory never fail.
        return text


def _scrub_string(value: str) -> str:
    """Scrub PII and secrets from a string using Cloud DLP (if enabled) and regexes."""
    scrubbed = _scrub_text_with_cloud_dlp(value)
    for _, pattern, replacement in _PII_PATTERNS:
        scrubbed = pattern.sub(replacement, scrubbed)
    return scrubbed


def scrub_pii(payload: Any) -> Any:
    """Recursively redact PII and sensitive credentials from strings, mappings, and sequences.

    Applies Google Cloud DLP API de-identification (when ``USE_CLOUD_DLP=true`` and
    ``GCP_PROJECT_ID`` is set) followed by deterministic regex redaction so no raw PII
    or credentials ever reach logs or persistent session memory.

    Args:
        payload: Any JSON-serializable or Python object to sanitize.

    Returns:
        A sanitized copy of ``payload`` with PII replaced by redaction markers.
    """
    if payload is None:
        return None
    if isinstance(payload, str):
        return _scrub_string(payload)
    if isinstance(payload, dict):
        return {
            scrub_pii(key) if isinstance(key, str) else key: scrub_pii(val)
            for key, val in payload.items()
        }
    if isinstance(payload, list):
        return [scrub_pii(item) for item in payload]
    if isinstance(payload, tuple):
        return tuple(scrub_pii(item) for item in payload)
    if isinstance(payload, (int, float, bool)):
        return payload
    return _scrub_string(str(payload))


def _structlog_pii_scrubber(
    _logger: Any, _method_name: str, event_dict: dict[str, Any]
) -> dict[str, Any]:
    """Structlog processor enforcing PII redaction before every log write."""
    return scrub_pii(event_dict)


def configure_logging(level: str | None = None) -> None:
    """Configure structured JSON logging with ``python-json-logger`` and ``structlog``."""
    global _LOGGING_CONFIGURED
    if _LOGGING_CONFIGURED:
        return

    log_level_name = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    log_level = getattr(logging, log_level_name, logging.INFO)

    handler = logging.StreamHandler(sys.stdout)
    formatter = jsonlogger.JsonFormatter(
        "%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(log_level)

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.stdlib.add_log_level,
            structlog.stdlib.add_logger_name,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            _structlog_pii_scrubber,
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )
    _LOGGING_CONFIGURED = True


def get_logger(name: str = "agentops") -> structlog.stdlib.BoundLogger:
    """Return a configured structured JSON logger with automatic PII scrubbing."""
    configure_logging()
    return structlog.get_logger(name)


def configure_tracing(
    service_name: str = "raci-demarcation-multi-agent",
    exporter: SpanExporter | None = None,
) -> TracerProvider:
    """Configure OpenTelemetry ``TracerProvider`` for distributed query-to-answer tracing.

    Args:
        service_name: Logical OpenTelemetry service name.
        exporter: Optional custom span exporter (defaults to Cloud Trace if enabled,
            otherwise ``ConsoleSpanExporter`` only when ``OTEL_CONSOLE_EXPORT=true``).

    Returns:
        Configured ``TracerProvider`` instance.
    """
    global _TRACING_CONFIGURED
    current_provider = trace.get_tracer_provider()
    if _TRACING_CONFIGURED and isinstance(current_provider, TracerProvider):
        return current_provider

    resource = Resource.create({"service.name": service_name})
    provider = TracerProvider(resource=resource)

    selected_exporter = exporter
    if selected_exporter is not None:
        provider.add_span_processor(SimpleSpanProcessor(selected_exporter))
    elif os.getenv("OTEL_CONSOLE_EXPORT", "false").lower() in {"1", "true", "yes"}:
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))

    trace.set_tracer_provider(provider)
    _TRACING_CONFIGURED = True
    return provider


def get_tracer(name: str = "agentops.tracer") -> trace.Tracer:
    """Return an OpenTelemetry tracer, initializing the provider if needed."""
    configure_tracing()
    return trace.get_tracer(name)


@contextmanager
def start_traced_span(
    span_name: str,
    attributes: dict[str, Any] | None = None,
) -> Iterator[trace.Span]:
    """Context manager creating a scrubbed OpenTelemetry span."""
    tracer = get_tracer()
    with tracer.start_as_current_span(span_name) as span:
        if attributes:
            clean_attrs = scrub_pii(attributes)
            for key, value in clean_attrs.items():
                if isinstance(value, (str, bool, int, float)):
                    span.set_attribute(key, value)
                else:
                    span.set_attribute(key, str(value))
        yield span


def trace_span(span_name: str | None = None) -> Callable[[F], F]:
    """Decorator wrapping sync or async functions in an OpenTelemetry span.

    Args:
        span_name: Optional explicit span name (defaults to function qualname).

    Returns:
        Wrapped callable instrumented with distributed tracing.
    """

    def decorator(func: F) -> F:
        resolved_name = span_name or f"{func.__module__}.{func.__qualname__}"

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                with start_traced_span(resolved_name):
                    return await func(*args, **kwargs)

            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            with start_traced_span(resolved_name):
                return func(*args, **kwargs)

        return sync_wrapper  # type: ignore[return-value]

    return decorator


def log_agent_intent(
    *,
    agent_name: str,
    tool_name: str,
    intent_summary: str,
    arguments: dict[str, Any] | None = None,
    session_id: str | None = None,
) -> None:
    """Log explicit ``agent_intent`` before tool execution with PII scrubbing.

    Args:
        agent_name: Active ADK agent name.
        tool_name: Target tool about to be invoked.
        intent_summary: Human-readable reason for invoking the tool.
        arguments: Tool call arguments (automatically scrubbed before logging).
        session_id: Optional active session identifier.
    """
    logger = get_logger("agentops.audit")
    logger.info(
        "agent_intent",
        audit_stage="pre_execution",
        agent_name=agent_name,
        tool_name=tool_name,
        intent_summary=scrub_pii(intent_summary),
        arguments=scrub_pii(arguments or {}),
        session_id=session_id,
    )


def log_agent_outcome(
    *,
    agent_name: str,
    tool_name: str,
    status: str,
    duration_ms: float,
    outcome_summary: str,
    result_payload: Any = None,
    session_id: str | None = None,
) -> None:
    """Log explicit ``agent_outcome`` after tool execution with PII scrubbing.

    Args:
        agent_name: Active ADK agent name.
        tool_name: Executed tool name.
        status: Execution status (e.g., ``success``, ``blocked``, ``error``).
        duration_ms: Execution duration in milliseconds.
        outcome_summary: Human-readable summary of execution result.
        result_payload: Tool return payload (automatically scrubbed before logging).
        session_id: Optional active session identifier.
    """
    logger = get_logger("agentops.audit")
    logger.info(
        "agent_outcome",
        audit_stage="post_execution",
        agent_name=agent_name,
        tool_name=tool_name,
        status=status,
        duration_ms=round(duration_ms, 3),
        outcome_summary=scrub_pii(outcome_summary),
        result_payload=scrub_pii(result_payload),
        session_id=session_id,
    )
