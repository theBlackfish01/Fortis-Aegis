# Architectural example. State stays local. No publisher or public endpoint.
terraform {
  required_version = ">= 1.6, < 2.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "5.100.0"
    }
  }
}

variable "region" {
  type = string
}

variable "name" {
  description = "A unique prefix for this example."
  type        = string
  validation {
    condition     = can(regex("^[a-z][a-z0-9-]{2,30}$", var.name))
    error_message = "Use 3 to 31 lowercase letters, digits or hyphens. Start with a letter."
  }
}

variable "worker_image" {
  description = "An existing private ECR image URI pinned to a digest in this region."
  type        = string
}

variable "article_bucket" {
  description = "Existing private bucket name. The worker reads objects under news/ only."
  type        = string
  validation {
    condition     = can(regex("^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$", var.article_bucket))
    error_message = "Supply a single bucket name."
  }
}

provider "aws" {
  region = var.region
}

resource "aws_sqs_queue" "batches" {
  name                       = "${var.name}-news"
  visibility_timeout_seconds = 720
  sqs_managed_sse_enabled    = true
}

resource "aws_dynamodb_table" "daily" {
  name         = "${var.name}-scores"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "ticker"
  range_key    = "available_at"
  attribute {
    name = "ticker"
    type = "S"
  }
  attribute {
    name = "available_at"
    type = "S"
  }
}

resource "aws_iam_role" "worker" {
  name = "${var.name}-worker"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "lambda.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy" "batch" {
  role = aws_iam_role.worker.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = ["sqs:ReceiveMessage", "sqs:DeleteMessage", "sqs:GetQueueAttributes"]
        Resource = aws_sqs_queue.batches.arn
      },
      {
        Effect   = "Allow"
        Action   = "s3:GetObject"
        Resource = "arn:aws:s3:::${var.article_bucket}/news/*"
      },
      {
        Effect   = "Allow"
        Action   = "dynamodb:PutItem"
        Resource = aws_dynamodb_table.daily.arn
      }
    ]
  })
}

resource "aws_lambda_function" "score" {
  function_name = "${var.name}-score"
  role          = aws_iam_role.worker.arn
  package_type  = "Image"
  image_uri     = var.worker_image
  timeout       = 120
  memory_size   = 2048
  environment {
    variables = {
      ARTICLE_BUCKET = var.article_bucket
      SCORE_TABLE    = aws_dynamodb_table.daily.name
    }
  }
}

resource "aws_lambda_event_source_mapping" "batch" {
  event_source_arn = aws_sqs_queue.batches.arn
  function_name    = aws_lambda_function.score.arn
  batch_size       = 1
  enabled          = false
  depends_on       = [aws_iam_role_policy.batch]
}
