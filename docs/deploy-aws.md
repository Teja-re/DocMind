# Deploying DocMind API on AWS

## Option 1: Single EC2 Instance (Simple)

1. Provision an `x86_64` EC2 instance (`t3.small` or larger, 20 GB gp3 volume) with an Elastic IP and security group allowing ports `80` and `443`.
2. Install Docker + Compose plugin and place a reverse proxy (Caddy or Nginx) in front of `localhost:8000` for automatic TLS.
3. Clone the repository to `/opt/docmind`, copy `.env.example` to `.env`, set `JWT_SECRET` (`openssl rand -hex 32`) and `ANTHROPIC_API_KEY`, then run:
   ```bash
   docker compose up --build -d
   ```

## Option 2: Managed Services (Production)

1. **Database:** Amazon RDS for PostgreSQL 16 (`pgvector` extension enabled). Run `uv run alembic upgrade head` as a pre-deploy step.
2. **Cache & Broker:** Amazon ElastiCache for Redis 7 (TLS enabled in production).
3. **File Storage:** Private Amazon S3 bucket with `STORAGE_BACKEND=s3` and `S3_BUCKET=<bucket>`. Grant the EC2/ECS task IAM role `s3:GetObject`, `s3:PutObject`, and `s3:DeleteObject` scoped to that bucket. Never store static AWS access keys in `.env` or Git.
4. **Compute & CI/CD:** Push container images to Amazon ECR using `.github/workflows/deploy.yml` (authenticated via GitHub OIDC role `AWS_DEPLOY_ROLE_ARN`) and roll out to ECS Fargate or EC2 via AWS SSM.
