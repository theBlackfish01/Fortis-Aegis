# Architectural example. Local state, separate identities, no invoker bindings.
terraform {
  required_version = ">= 1.6, < 2.0"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "5.45.2"
    }
  }
}

variable "project" {
  type = string
}

variable "region" {
  type = string
}

variable "name" {
  type = string
  validation {
    condition     = can(regex("^[a-z][a-z0-9-]{2,20}$", var.name))
    error_message = "Use 3 to 21 lowercase letters, digits or hyphens. Start with a letter."
  }
}

variable "bucket" {
  description = "Globally unique name for a dedicated private artifact bucket."
  type        = string
}

variable "images" {
  description = "Existing private image references pinned to digests."
  type        = object({ writer = string, reader = string })
}

provider "google" {
  project = var.project
  region  = var.region
}

resource "google_storage_bucket" "forecasts" {
  name                        = var.bucket
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
}

resource "google_service_account" "identity" {
  for_each   = toset(["writer", "reader"])
  account_id = "${var.name}-${each.key}"
}

resource "google_storage_bucket_iam_member" "access" {
  for_each = {
    writer = "roles/storage.objectUser"
    reader = "roles/storage.objectViewer"
  }
  bucket = google_storage_bucket.forecasts.name
  role   = each.value
  member = "serviceAccount:${google_service_account.identity[each.key].email}"
}

resource "google_cloud_run_v2_job" "produce" {
  name     = "${var.name}-predict"
  location = var.region
  template {
    template {
      service_account = google_service_account.identity["writer"].email
      max_retries     = 0
      containers {
        image = var.images.writer
        env {
          name  = "FORECAST_BUCKET"
          value = google_storage_bucket.forecasts.name
        }
      }
    }
  }
}

resource "google_cloud_run_v2_service" "read" {
  name     = "${var.name}-read"
  location = var.region
  ingress  = "INGRESS_TRAFFIC_INTERNAL_ONLY"
  template {
    service_account = google_service_account.identity["reader"].email
    scaling {
      min_instance_count = 0
      max_instance_count = 1
    }
    containers {
      image = var.images.reader
      env {
        name  = "FORECAST_BUCKET"
        value = google_storage_bucket.forecasts.name
      }
    }
  }
}
