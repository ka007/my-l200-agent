"""Root package for the Google ADK RACI & Scope Demarcation multi-agent system."""

from __future__ import annotations

from agent import (
    app,
    coordinator_agent,
    discovery_agent,
    root_agent,
    run_workflow_query,
    specialist_agent,
)

__all__ = [
    "app",
    "coordinator_agent",
    "discovery_agent",
    "root_agent",
    "run_workflow_query",
    "specialist_agent",
]
