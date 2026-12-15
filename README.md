# ADK Multi-Agent RACI & SOW Scope Demarcation System

A production-ready Google Agent Development Kit (`google-adk`) multi-agent repository implementing an Engagement Lead orchestration flow for Statement of Work (SOW) scope demarcation and RACI matrix generation using strictly synthetic enterprise data.

## Visual Orchestration Topology

```mermaid
flowchart LR
    User([User Input]) <--> Coordinator["coordinator_agent<br/>(gemini-2.5-pro)<br/>Engagement Lead"]
    Coordinator <--> Discovery["discovery_agent<br/>(gemini-2.5-flash)<br/>Discovery Specialist"]
    Coordinator <--> Specialist["specialist_agent<br/>(gemini-2.5-flash)<br/>Delivery Solutions Architect"]
```

- **User <-> `coordinator_agent`**: Entrypoint (`root_agent`) compiling the final Markdown SOW deliverable after Human-in-the-Loop approval.
- **`coordinator_agent` <-> `discovery_agent`**: Sequential 3-part synthetic discovery interview (Client & Goals, Delivery Parties, Key Workstreams) with strict zero-PII enforcement.
- **`coordinator_agent` <-> `specialist_agent`**: RACI demarcation analysis, scoping overlap boundaries, and 3–4 margin-protecting synthetic deal assumptions.

## Repository Structure

| File | Purpose |
|---|---|
| `agent.py` | ADK `LlmAgent` definitions (`coordinator_agent`, `discovery_agent`, `specialist_agent`), `root_agent`, `App` compaction & policy plugin, and traced async runner. |
| `__init__.py` | Root package exports for `adk web` / `adk run` / Python imports. |
| `prompts.py` | Constitutional governance rules (`SYSTEM_CONSTITUTION`) and agent instructions. |
| `tools.py` | Domain tools (`validate_domain_inputs`, `generate_specialist_recommendations`, `request_sow_deliverable_approval`, `export_validated_deliverable_to_markdown`) with `extra="forbid"` Pydantic schemas and guided error recovery. |
| `guardrails.py` | Prompt-injection screening, Google Cloud Model Armor hooks, self-evaluation validation, HITL approval gate (`require_human_approval`), and ADK `AgentOpsPolicyPlugin`. |
| `observability.py` | Structured JSON logging (`structlog` + `python-json-logger`), explicit `agent_intent`/`agent_outcome` logs, OpenTelemetry `TracerProvider` + `trace_span`, and `scrub_pii` (regex + Cloud DLP). |
| `session_store.py` | `SlidingWindowCompactor`, ADK `EventsCompactionConfig` builder, Firestore + Vertex AI Search persistence with local fallback, and `asyncio.create_task` memory consolidation. |
| `secrets_manager.py` | Google Cloud Secret Manager retrieval for `GEMINI_API_KEY` with zero hardcoded keys. |
| `main.tf` / `variables.tf` | Root Terraform provisioning Cloud Run v2, Firestore Native, and Secret Manager. |
| `terraform/main.tf` / `terraform/variables.tf` | Dedicated `terraform/` deployment configuration for Cloud Run v2, Firestore Native, and Secret Manager. |
| `tests/golden_dataset.json` | Synthetic golden cases, adversarial prompt-injection, PII redaction, and schema strictness fixtures. |
| `tests/test_eval_golden.py` | Automated `pytest` evaluation suite. |

## Local Setup & Execution

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Export GEMINI_API_KEY locally or configure GCP_PROJECT_ID for Secret Manager
adk web .
```

## Automated Golden Evaluation

```bash
pytest -v tests/test_eval_golden.py
```

## Infrastructure Deployment (Terraform)

```bash
terraform init
terraform plan -var="project_id=YOUR_GCP_PROJECT_ID"
terraform apply -var="project_id=YOUR_GCP_PROJECT_ID"
```
