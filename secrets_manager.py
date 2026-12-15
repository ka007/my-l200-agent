"""Secure secret management via Google Cloud Secret Manager.

Retrieves ``GEMINI_API_KEY`` and runtime secrets from Google Cloud Secret Manager
with zero hardcoded keys anywhere in the codebase, falling back to environment
variables only when Secret Manager is not configured for local development.
"""

from __future__ import annotations

import os
from typing import Optional

from observability import get_logger, trace_span

logger = get_logger("agentops.secrets")

DEFAULT_GEMINI_SECRET_ID = "GEMINI_API_KEY"


class SecretRetrievalError(RuntimeError):
    """Raised when a required secret cannot be retrieved from Secret Manager or env."""


class SecretManagerClient:
    """Wrapper around Google Cloud Secret Manager with graceful local fallback."""

    def __init__(self, project_id: Optional[str] = None) -> None:
        self.project_id = (project_id or os.getenv("GCP_PROJECT_ID", "")).strip()
        self._client = None

    def _get_gcp_client(self):
        """Lazily construct SecretManagerServiceClient when ``project_id`` is present."""
        if self._client is not None:
            return self._client
        if not self.project_id:
            return None
        try:
            from google.cloud import secretmanager  # type: ignore[import-untyped]

            self._client = secretmanager.SecretManagerServiceClient()
            return self._client
        except Exception as exc:
            logger.warning(
                "secret_manager_client_unavailable",
                reason=str(exc),
                project_id=self.project_id,
            )
            return None

    @trace_span("secrets_manager.access_secret")
    def access_secret(
        self,
        secret_id: str,
        version: str = "latest",
        *,
        allow_env_fallback: bool = True,
        required: bool = False,
    ) -> Optional[str]:
        """Retrieve a secret value from Google Cloud Secret Manager.

        Args:
            secret_id: Name of the secret in Google Cloud Secret Manager.
            version: Secret version identifier (defaults to ``"latest"``).
            allow_env_fallback: Whether to fall back to ``os.environ[secret_id]``
                when Secret Manager is unavailable locally.
            required: If ``True``, raise ``SecretRetrievalError`` when not found.

        Returns:
            The secret string if available, or ``None`` if optional and unset.
        """
        client = self._get_gcp_client()
        if client is not None and self.project_id:
            resource_name = (
                f"projects/{self.project_id}/secrets/{secret_id}/versions/{version}"
            )
            try:
                response = client.access_secret_version(request={"name": resource_name})
                payload = response.payload.data.decode("utf-8").strip()
                if payload:
                    logger.info(
                        "secret_retrieved_from_gcp",
                        secret_id=secret_id,
                        version=version,
                    )
                    return payload
            except Exception as exc:
                logger.warning(
                    "secret_manager_access_failed",
                    secret_id=secret_id,
                    version=version,
                    error=str(exc),
                )

        if allow_env_fallback:
            env_value = os.getenv(secret_id, "").strip()
            if env_value:
                logger.info("secret_retrieved_from_env", secret_id=secret_id)
                return env_value

        if required:
            raise SecretRetrievalError(
                f"Secret '{secret_id}' could not be retrieved from Google Cloud "
                "Secret Manager or environment variables."
            )
        return None


def get_gemini_api_key(
    *,
    project_id: Optional[str] = None,
    secret_id: Optional[str] = None,
    allow_env_fallback: bool = True,
    required: bool = False,
) -> Optional[str]:
    """Retrieve ``GEMINI_API_KEY`` securely from Google Cloud Secret Manager.

    Args:
        project_id: Optional GCP project ID overriding ``GCP_PROJECT_ID``.
        secret_id: Optional secret ID overriding ``GEMINI_SECRET_ID`` or ``GEMINI_API_KEY``.
        allow_env_fallback: Allow local ``GEMINI_API_KEY`` environment variable fallback.
        required: Raise ``SecretRetrievalError`` if unavailable.

    Returns:
        Retrieved API key or ``None`` if optional and unavailable.
    """
    resolved_secret_id = (
        secret_id or os.getenv("GEMINI_SECRET_ID") or DEFAULT_GEMINI_SECRET_ID
    )
    manager = SecretManagerClient(project_id=project_id)
    api_key = manager.access_secret(
        resolved_secret_id,
        allow_env_fallback=allow_env_fallback,
        required=False,
    )
    if not api_key and allow_env_fallback and resolved_secret_id != DEFAULT_GEMINI_SECRET_ID:
        api_key = os.getenv(DEFAULT_GEMINI_SECRET_ID, "").strip() or None

    if required and not api_key:
        raise SecretRetrievalError(
            "GEMINI_API_KEY is missing. Provision it in Google Cloud Secret Manager "
            "or export GEMINI_API_KEY in your local environment."
        )
    return api_key


def bootstrap_api_key_env(project_id: Optional[str] = None) -> bool:
    """Populate ``os.environ['GEMINI_API_KEY']`` from Secret Manager if unset.

    Returns:
        ``True`` if ``GEMINI_API_KEY`` is configured after bootstrap, else ``False``.
    """
    if os.getenv("GEMINI_API_KEY", "").strip():
        return True
    retrieved = get_gemini_api_key(
        project_id=project_id, allow_env_fallback=False, required=False
    )
    if retrieved:
        os.environ["GEMINI_API_KEY"] = retrieved
        return True
    return False
