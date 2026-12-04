# Terraform template for Cloud Run + Secret Manager. NOT APPLIED.
# Applying it creates billable resources: needs explicit approval and a budget alert first.

terraform {
  required_version = ">= 1.6"
  required_providers {
    google = {
      source = "hashicorp/google"
    }
  }
}

variable "project_id" { type = string }
variable "region" {
  type    = string
  default = "us-central1"
}
variable "image" {
  type        = string
  description = "Artifact Registry image, e.g. REGION-docker.pkg.dev/PROJECT/agent-forge/agent-forge:0.1.0"
}

provider "google" {
  project = var.project_id
  region  = var.region
}

resource "google_service_account" "run" {
  account_id   = "agent-forge-run"
  display_name = "Agent Forge Cloud Run"
}

# Vertex AI access for Claude, Gemini and DeepSeek through Vertex (no API keys).
resource "google_project_iam_member" "vertex_user" {
  project = var.project_id
  role    = "roles/aiplatform.user"
  member  = "serviceAccount:${google_service_account.run.email}"
}

resource "google_secret_manager_secret" "token" {
  secret_id = "forge-api-token"
  replication {
    auto {}
  }
}

resource "google_secret_manager_secret_iam_member" "token_access" {
  secret_id = google_secret_manager_secret.token.id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.run.email}"
}

resource "google_cloud_run_v2_service" "forge" {
  name     = "agent-forge"
  location = var.region

  template {
    service_account = google_service_account.run.email
    scaling {
      min_instance_count = 0
      max_instance_count = 2
    }
    containers {
      image = var.image
      ports {
        container_port = 8000
      }
      resources {
        limits = { cpu = "1", memory = "512Mi" }
      }
      env {
        name  = "GOOGLE_CLOUD_PROJECT"
        value = var.project_id
      }
      env {
        name = "FORGE_API_TOKEN"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.token.secret_id
            version = "latest"
          }
        }
      }
    }
  }
}

output "url" {
  value = google_cloud_run_v2_service.forge.uri
}
