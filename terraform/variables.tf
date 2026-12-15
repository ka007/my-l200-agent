variable "project_id" {
  description = "Google Cloud project ID for deploying the ADK RACI multi-agent system."
  type        = string
}

variable "region" {
  description = "Google Cloud region for Cloud Run and Secret Manager resources."
  type        = string
  default     = "us-central1"
}

variable "firestore_location" {
  description = "Location ID for the Firestore Native database."
  type        = string
  default     = "nam5"
}

variable "service_name" {
  description = "Cloud Run service name for the multi-agent application."
  type        = string
  default     = "raci-demarcation-agent"
}

variable "container_image" {
  description = "Artifact Registry container image URI for the Cloud Run service."
  type        = string
  default     = "us-central1-docker.pkg.dev/PROJECT_ID/agentops/raci-demarcation-agent:latest"
}

variable "gemini_secret_id" {
  description = "Secret Manager secret ID storing the GEMINI_API_KEY."
  type        = string
  default     = "GEMINI_API_KEY"
}
