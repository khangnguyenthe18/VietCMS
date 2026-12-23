## VietCMS — Vietnamese Content Moderation Service
  An AI-powered, microservice-based content moderation platform built for Vietnamese-language content.
  Detect toxicity, hate speech, harassment, spam, PII, and more — in text and images.

[![CI](https://github.com/khangnguyenthe18/VietCMS/actions/workflows/ci.yml/badge.svg)](https://github.com/khangnguyenthe18/VietCMS/actions/workflows/ci.yml)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Model Status](#model-status)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Prerequisites](#prerequisites)
- [Quick Start](#quick-start)
- [Environment Configuration](#environment-configuration)
- [Downloading Data & Models](#downloading-data--models)
- [Deployment](#deployment)
- [Reliability](#reliability)
- [Testing](#testing)
- [Load Test Results](#load-test-results)
- [Services Reference](#services-reference)
- [Client SDKs](#client-sdks)
- [Monitoring](#monitoring)
- [Makefile Commands](#makefile-commands)
- [Exposing to the Internet](#exposing-to-the-internet)
- [Project Structure](#project-structure)
- [References](#references)

---

## Overview

**VietCMS** (Vietnamese Content Moderation Service) is a platform that automatically moderates user-generated content in Vietnamese. It provides:

- **Text and image moderation** — Text, and images with NSFW detection and OCR. Audio jobs are accepted but go straight to manual review: speech-to-text is currently disabled in the worker.
- **AI-powered NLP pipeline** — Built on [PhoBERT](https://github.com/VinAIResearch/PhoBERT) (Vietnamese BERT) fine-tuned for toxicity and hate speech. Harassment, threats, sexual content, spam and PII are detected by rules (see [Model Status](#model-status)).
- **Rule-based + ML ensemble** — Combines deep-learning inference with rule-based checks, toxic word dictionaries, and variant detection for robust moderation.
- **Async job processing** — RabbitMQ workers with a transactional outbox, so accepted jobs survive a broker outage. Measured throughput: [Load Test Results](#load-test-results).
- **Webhook notifications** — Signed with HMAC-SHA256, retried with exponential backoff, and kept in a dead-letter queue when all attempts fail.
- **Admin dashboard** — A modern web UI for managing clients, reviewing moderation results, and monitoring system health.
- **Client SDKs** — Ready-to-use SDKs for Node.js and Python.

---

## Model Status

<!-- MODEL_STATUS_START -->
PhoBERT base v2 was fine-tuned on ViHSD for two labels. The checkpoint is **not included in this repository**. Without `task_heads.pt` in `MODEL_PATH` the worker logs a warning and only the rules detect violations.

| Label | Decided by | Reason |
| --- | --- | --- |
| `toxicity`, `hate` | Model (rules if no checkpoint is loaded) | Annotated in ViHSD (classes OFFENSIVE and HATE) |
| `harassment`, `threat`, `sexual`, `spam`, `pii` | Rules | No public Vietnamese dataset with a matching annotation was found |

**Results on the ViHSD test split** (6,680 comments, classes CLEAN, OFFENSIVE and HATE):

| System | Macro F1 (95% interval) | CLEAN comments not allowed |
| --- | --- | --- |
| Rules before the substring fix (commit `0db22e8`) | 0.415 (0.400 to 0.430) | 25.1% |
| Rules now | 0.477 (0.458 to 0.494) | 6.7% |
| Any rule hit first, then the model | 0.579 (0.562 to 0.597) | 10.9% |
| Model only | 0.636 (0.617 to 0.653) | 5.8% |
| **Worker: model for its labels, rules for the others** | **0.628 (0.610 to 0.646)** | **8.4%** |

"Not allowed" means rejected or sent to review. It includes phone numbers and spam, which ViHSD marks as CLEAN.

| Model only | Precision | Recall | F1 | Comments |
| --- | --- | --- | --- | --- |
| CLEAN | 0.935 | 0.942 | 0.939 | 5,548 |
| OFFENSIVE | 0.344 | 0.430 | 0.382 | 444 |
| HATE | 0.671 | 0.522 | 0.587 | 688 |

Confusion matrices for every system are in `services/moderation-worker/training/reports/`.

- **Dataset:** [ViHSD](https://huggingface.co/datasets/uitnlp/vihsd), 33,400 social media comments, official train/dev/test split. Research use only.
- **Duplicates:** 1,558 training comments that also appear in dev or test and 1,441 repeated ones were removed, which leaves 21,049. The test split is unchanged.
- **Test protocol:** the preprocessing and the thresholds were chosen on dev, then the test split was scored. The order of rules and model was changed afterwards, for a reason that dev shows too (macro F1 0.619 to 0.673), and the worker row was scored after that change. All results come from one training run (seed 42), so differences of about 0.01 are not meaningful.
- **Weak spots:** OFFENSIVE is often confused with both other classes. On dev the model misses comments without diacritics, abbreviations such as "vc" or "đ", and indirect insults. 32% of the violations in the test split are predicted as CLEAN.
- **Meaning of `hate`:** ViHSD uses HATE for abuse aimed at a person or a group, which is wider than hate against protected groups.
- **Licence:** PhoBERT base v2 is AGPL-3.0. Check it and the ViHSD terms before you publish or sell a trained checkpoint.
<!-- MODEL_STATUS_END -->

---

## Architecture

```
┌──────────────┐     ┌──────────────────┐     ┌────────────────────┐
│  Client App  │────▶│   Nginx Proxy    │────▶│  Moderation API    │
│  (SDK/REST)  │     │   (port 80)      │     │  (FastAPI)         │
└──────────────┘     └──────────────────┘     └────────┬───────────┘
                              │                        │
                              │                        ▼
                     ┌────────▼───────┐       ┌────────────────────┐
                     │   Admin UI     │       │     RabbitMQ       │
                     │   (Vite+React) │       │  (Message Broker)  │
                     └────────────────┘       └────────┬───────────┘
                                                       │
                                              ┌────────▼───────────┐
                                              │ Moderation Worker  │
                                              │ (PhoBERT + Rules)  │
                                              └────────┬───────────┘
                                                       │
                              ┌─────────────────┬──────┴──────┐
                              ▼                 ▼             ▼
                     ┌────────────────┐ ┌─────────────┐ ┌───────────┐
                     │   PostgreSQL   │ │    Redis     │ │  Webhook  │
                     │   (Database)   │ │   (Cache)    │ │Dispatcher │
                     └────────────────┘ └─────────────┘ └───────────┘
```

---

## Tech Stack

| Layer               | Technology                                                    |
| ------------------- | ------------------------------------------------------------- |
| **API**             | Python 3.11, FastAPI, SQLAlchemy, Alembic                     |
| **NLP / AI**        | PhoBERT (vinai/phobert-base-v2), PyTorch, ONNX Runtime, Underthesea |
| **Image**           | Falconsai NSFW detection, OpenRouter Vision OCR               |
| **Message Queue**   | RabbitMQ 3.12                                                 |
| **Database**        | PostgreSQL 15                                                 |
| **Cache**           | Redis 7                                                       |
| **Admin UI**        | Vite, React, Tailwind CSS                                     |
| **Reverse Proxy**   | Nginx, Cloudflared                                                       |
| **Monitoring**      | Prometheus, Grafana                                           |
| **Containerization**| Docker, Docker Compose                                        |

---

## Prerequisites

Before you begin, ensure you have the following installed:

- **Docker Desktop** ≥ 4.x (includes Docker Compose v2)
- **Git**
- **PowerShell** (Windows) or **Bash** (Linux/macOS) for helper scripts
- At least **8 GB RAM** allocated to Docker (the moderation worker needs 2–4 GB)
- At least **10 GB free disk space** for Docker images and model files

---

## Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/khangnguyenthe18/VietCMS.git
cd VietCMS
```

### 2. Configure Environment Variables

```bash
cp env-example.txt .env
```

Edit `.env` to set your own secrets (see [Environment Configuration](#environment-configuration)).

### 3. Build & Start All Services

```bash
# Build Docker 
docker-compose build

# Start all services in detached mode
docker-compose up -d
```

### 4. Run Database Migrations

```bash
docker-compose exec moderation-api alembic upgrade head
```

### 5. Create the Default Admin User

```bash
# Windows (PowerShell)
docker-compose exec postgres psql -U vietcms -d vietcms_moderation -f /scripts/create-admin.sql
```

Default admin credentials: `admin@vietcms.com` / `admin123`. Change the password in `scripts/create-admin.sql` before you run it on a server that others can reach. It is replaced by a bcrypt hash at the first login.

### 6. (Optional) Set Up the Demo Client

```bash
# Windows
powershell -ExecutionPolicy Bypass -File ./scripts/setup-demo-client.ps1

# Linux / macOS
bash ./scripts/setup-demo-client.sh
```

The demo website receives webhooks inside the Docker network, which the dispatcher refuses by default. Set `WEBHOOK_ALLOWED_PRIVATE_ORIGINS=http://demo-website:5000` in `.env`, then run `docker-compose up -d webhook-dispatcher`.

### 7. Access the Services

| Service              | URL                              |
| -------------------- | -------------------------------- |
| **Admin Dashboard**  | http://localhost:80              |
| **API Health Check** | http://localhost/api/v1/health   |
| **Demo Website**     | http://localhost:5000            |
| **RabbitMQ Console** | http://localhost:15672           |

---

## Environment Configuration

Copy `env-example.txt` to `.env` in the project root. Key variables:

| Variable                | Description                                  | Default                      |
| ----------------------- | -------------------------------------------- | ---------------------------- |
| `POSTGRES_DB`           | Database name                                | `vietcms_moderation`         |
| `POSTGRES_USER`         | Database user                                | `vietcms`                    |
| `POSTGRES_PASSWORD`     | Database password                            | `vietcms_password_123`       |
| `RABBITMQ_DEFAULT_USER` | RabbitMQ user                                | `admin`                      |
| `RABBITMQ_DEFAULT_PASS` | RabbitMQ password                            | `rabbitmq_password_456`      |
| `API_SECRET_KEY`        | Secret key for API (min 32 chars)            | *(change in production!)*    |
| `JWT_SECRET_KEY`        | Signs admin and client logins (**required**) | *(change in production!)*    |
| `API_RATE_LIMIT`        | Max requests per minute, per API key         | `10000`                      |
| `WEBHOOK_MAX_RETRIES`   | Delivery attempts per webhook                | `3`                          |
| `WEBHOOK_RETRY_BASE_SECONDS` | Delay before the 2nd attempt, then doubled | `5`                       |
| `WORKER_CONCURRENCY`    | Parallel jobs per worker replica              | `20`                         |
| `WORKER_REPLICAS`       | Number of worker containers                  | `2`                          |
| `MODEL_PATH`            | Path to PhoBERT model inside the container   | `/app/models/phobert-onnx`   |
| `MODEL_DEVICE`          | Inference device (`cpu` or `cuda`)           | `cpu`                        |
| `CONFIDENCE_THRESHOLD`  | Min confidence to flag content (0.0–1.0)     | `0.7`                        |
| `WEBHOOK_ALLOWED_PRIVATE_ORIGINS` | Internal origins that webhooks may reach, such as `http://demo-website:5000` | *(empty: public addresses only)* |
| `VITE_API_BASE_URL`     | API base URL for Admin UI                    | `http://localhost/api/v1`    |
| `LOG_LEVEL`             | Logging level                                | `INFO`                       |

> ⚠️ **Important:** Always change `POSTGRES_PASSWORD`, `RABBITMQ_DEFAULT_PASS`, `API_SECRET_KEY`, and `JWT_SECRET_KEY` for production deployments.

---

## Downloading Data & Models

### AI Models (PhoBERT)

The moderation worker uses **PhoBERT** (`vinai/phobert-base-v2`) for Vietnamese NLP. Models are downloaded automatically on first run, but you can pre-download them:

**Option A — Automated setup script (recommended):**

```bash
# Inside the moderation-worker directory
cd services/moderation-worker

# Windows
powershell -ExecutionPolicy Bypass -File setup.ps1

# Linux / macOS
bash setup.sh
```

This script will:
1. Install Python dependencies
2. Download PhoBERT from HuggingFace to `services/moderation-worker/models/phobert-base-v2/`
3. Download Vietnamese moderation datasets
4. Create quick-start training & testing scripts

**Option B — Manual download via Python:**

```python
from transformers import AutoTokenizer, AutoModel

tokenizer = AutoTokenizer.from_pretrained("vinai/phobert-base-v2")
model = AutoModel.from_pretrained("vinai/phobert-base-v2")

tokenizer.save_pretrained("./services/moderation-worker/models/phobert-base-v2")
model.save_pretrained("./services/moderation-worker/models/phobert-base-v2")
```

**Option C — Docker volume (auto-download):**

When running via Docker Compose, the worker container maps `./services/moderation-worker/models` to `/app/models`. The HuggingFace cache (`HF_HOME=/app/models`) ensures models persist across container restarts.

### Image Moderation Model

The NSFW image detection model (`Falconsai/nsfw_image_detection`) is **downloaded automatically** by HuggingFace Transformers on first use.

### Training Datasets

Vietnamese moderation datasets can be downloaded using the included script:

```bash
cd services/moderation-worker
python data/download_datasets.py --data-dir ./datasets --dataset vihsd
```

| Dataset | Used for | Access and terms |
| --- | --- | --- |
| **ViHSD** | Training, dev and test | https://huggingface.co/datasets/uitnlp/vihsd. Log in to Hugging Face and accept the terms. Research use only |
| **ViHOS** | Not used: its comments come from ViHSD | https://github.com/phusroyal/ViHOS. MIT |
| **UIT-ViCTSD** | Checking the rules for false positives | https://github.com/tarudesu/ViCTSD. Research use only |

### Training the Model

**On a free GPU (recommended):** open `services/moderation-worker/training/train_colab.ipynb` in Colab or Kaggle and run the cells.

**On your own machine:**

```bash
cd services/moderation-worker
hf auth login
python data/download_datasets.py --dataset vihsd

python training/train_full.py --data-dir ./datasets --output-dir ./checkpoints
python training/evaluate.py --model-path ./checkpoints/best_model --split test
```

`evaluate.py` compares the rules, the model and two ways to combine them, and writes the report to `training/reports/`.

**Use the checkpoint in the worker:** copy `checkpoints/best_model` to `services/moderation-worker/models/vietcms-phobert-vihsd` and set `MODEL_PATH=/app/models/vietcms-phobert-vihsd`. The checkpoint carries its own labels, thresholds and preprocessing, so `CONFIDENCE_THRESHOLD` applies only to checkpoints without thresholds.

---

## Deployment

### Development (Local)

```bash
docker-compose up -d          # Start all services
docker-compose logs -f        # Follow logs
docker-compose down           # Stop all services
```

### Production

For production deployments, ensure you:

1. **Change all default passwords** in `.env` (database, RabbitMQ, API keys, JWT secrets).
2. **Set `ENVIRONMENT=production`** in `.env`.
3. **Configure CORS** — Set `API_CORS_ORIGINS` to your allowed domains instead of `*`.
4. **Scale workers** — Increase `WORKER_REPLICAS` based on expected load:
   ```
   # Example: 4 replicas × 20 concurrency = 80 parallel jobs
   WORKER_REPLICAS=4
   ```
5. **Enable HTTPS** — Configure SSL certificates in the Nginx reverse proxy.
6. **Enable monitoring** — Deploy Prometheus + Grafana (see [Monitoring](#monitoring)).

```bash
# Production build & deploy
docker-compose build --no-cache
docker-compose up -d --scale moderation-worker=4
```

### Resource Requirements

| Service             | CPU     | Memory  |
| ------------------- | ------- | ------- |
| Moderation API      | 0.25–1  | 256M–1G |
| Moderation Worker   | 1–2     | 2G–4G   |
| Webhook Dispatcher  | 0.1–0.5 | 128M–512M |
| PostgreSQL          | 0.5     | 512M    |
| RabbitMQ            | 0.25    | 256M    |
| Redis               | 0.1     | 512M    |
| Nginx               | 0.1     | 64M     |
| Admin UI            | 0.1     | 64M     |

---

## Reliability

| What fails | What happens |
| ---------- | ------------ |
| RabbitMQ is down while a job is submitted | The job and its message are saved in one PostgreSQL transaction (`outbox_events`) and the API still answers `202`, after waiting up to 5 s for the broker. A relay in the API publishes the message once the broker is back. |
| The worker crashes, or cannot store or announce a result | The message is acknowledged only after the result is stored and its event is published, so the job runs again. |
| One text or image crashes a model | That job goes to `review`; the rest of the batch is not affected. |
| The client's webhook endpoint is down | The webhook waits in a RabbitMQ retry queue (5 s, then 10 s). Waiting retries survive a restart of the dispatcher. After the last attempt the message moves to `webhook_dead`. |
| Redis is down | Each API process counts requests in memory until Redis is back. |

Delivery is **at least once**: after a crash or a timeout a job can run twice and a webhook can arrive twice. Clients should ignore a `job_id` that they have already handled.

---

## Testing

| Suite | Covers | Needs |
| ----- | ------ | ----- |
| `services/moderation-api/tests` | API keys, HMAC signatures, rate limits, submit and status, admin login, outbox | nothing |
| `services/webhook-dispatcher/tests` | Retry decisions, dead-lettering, malformed messages, refusing internal addresses | nothing |
| `services/moderation-worker/tests` | Batch handling and failures, image downloads, rules, data preparation, training and evaluation with a tiny model | PyTorch |
| `client-sdk/python/tests` | Signing, error handling | nothing |
| `tests/integration` | Migrations, outbox with two API processes, shared rate limit, webhook retries and crash recovery | Docker |
| `tests/test_e2e.py` | Register, submit and read a result on a running stack, with the real worker | full stack |

```bash
pip install -r tests/integration/requirements.txt   # API and dispatcher
make test-integration

cd services/moderation-worker                       # each service has its own requirements-dev.txt
pip install -r requirements-dev.txt
python -m pytest
```

GitHub Actions runs linting and every suite except `test_e2e.py` on each pull request.

---

## Load Test Results

Measured on 23 December 2026 on one laptop (AMD Ryzen 7 5700U, 8 cores / 16 threads, 15 GB RAM, no GPU, Windows 11, Docker Desktop). The load generator, the database and the services all shared this machine, so read the numbers as a baseline, not as a limit.

**Accepting jobs** — `POST /api/v1/submit` with a signed request, 40 clients, API image with 4 Uvicorn processes:

| API CPU limit | Load | Requests | Throughput | p50 | p95 | Failed |
| ------------- | ---- | -------- | ---------- | --- | --- | ------ |
| 1 CPU (as in `docker-compose.yml`) | 40/s | 2,390 | 40/s | 160 ms | 280 ms | 0 |
| 1 CPU | maximum | 5,067 | **85/s** | 480 ms | 590 ms | 0 |
| 4 CPUs | 120/s | 3,488 | 120/s | 50 ms | 94 ms | 0 |
| 4 CPUs | maximum | 15,694 | **265/s** | 150 ms | 190 ms | 0 |

After the two maximum runs, the number of jobs in PostgreSQL matched the number of messages in RabbitMQ.

**Whole pipeline** — submit, PhoBERT inference with the trained model, rules, database and signed webhook, with 2 worker processes of 2 threads each on the CPU:

| Run | Webhooks received | Throughput |
| --- | ----------------- | ---------- |
| 1,000 short comments, `WORKER_CONCURRENCY=20`, 2 runs | 1,000 of 1,000 each time | 883 / 824 jobs per minute |
| 1,000 short comments, `WORKER_CONCURRENCY=50` as in `docker-compose.yml`, 3 runs | 1,000 of 1,000 each time | **962 / 840 / 955 jobs per minute** |
| 400 comments, one of the 2 workers killed after 8 s | 400 of 400 | 508 jobs per minute |

The worker is the bottleneck, not the API. The workers ran directly on the host. Images were not measured.

To repeat the API test:

```bash
pip install -r tests/requirements.txt
docker compose -p vietcms-test -f docker-compose.test.yml -f docker-compose.loadtest.yml up -d --build --wait
REQUESTS_PER_SECOND_PER_USER=8 locust -f tests/locustfile.py --headless \
    -H http://127.0.0.1:58000 -u 40 -r 4 -t 70s --reset-stats --only-summary
```

`python tests/measure_pipeline.py --jobs 1000` measures the whole pipeline once a worker and a dispatcher are running. The dispatcher must allow the script's local receiver: `WEBHOOK_ALLOWED_PRIVATE_ORIGINS=http://127.0.0.1:9000`.

---

## Services Reference

### Moderation API (`services/moderation-api`)
- **Framework:** FastAPI + Uvicorn
- **Port:** 8000 (internal), exposed via Nginx at `/api`
- **Features:** Client registration, content submission, moderation results, rate limiting, JWT authentication
- **Health check:** `GET /api/v1/health`

### Moderation Worker (`services/moderation-worker`)
- **Purpose:** Async content analysis using AI models
- **Pipeline:** Text preprocessing → PhoBERT inference → Rule-based checks → Ensemble scoring
- **Modalities:** Text, Image (NSFW + OCR). Audio is sent to manual review
- **Labels:** `toxicity`, `hate`, `harassment`, `threat`, `sexual`, `spam`, `pii`
- **Actions:** `allowed`, `review`, `reject`

### Webhook Dispatcher (`services/webhook-dispatcher`)
- **Purpose:** Delivers moderation results to client webhook URLs
- **Features:** HMAC signatures, retries with exponential backoff in RabbitMQ, dead-letter queue (`webhook_dead`)
- **Security:** Sends only to public addresses, checked when it connects. Redirects are not followed, and only the start of the response is read.

### Admin UI (`services/admin-ui`)
- **Framework:** Vite + React + Tailwind CSS
- **Access:** http://localhost80 (via Nginx)
- **Features:** Dashboard, client management, moderation review queue

### Demo Client Website (`demo-client-website`)
- **Port:** 5000
- **Purpose:** Example integration showing how to submit content and receive webhook results

---

## Client SDKs

Ready-to-use SDKs are provided in the `client-sdk/` directory:

### Node.js

```bash
cd client-sdk/nodejs
npm install
```

### Python

```bash
cd client-sdk/python
pip install .
```

---

## Monitoring

Optional Prometheus + Grafana monitoring is available in the `monitoring/` directory.

| Service        | URL                        | Credentials          |
| -------------- | -------------------------- | -------------------- |
| **Prometheus** | http://localhost:9090       | —                    |
| **Grafana**    | http://localhost:3001       | `admin` / `admin123` |

The Moderation API exposes Prometheus metrics via `prometheus-fastapi-instrumentator`.

---

## Makefile Commands

| Command              | Description                         |
| -------------------- | ----------------------------------- |
| `make build`         | Build all Docker images             |
| `make up`            | Start all services (detached)       |
| `make down`          | Stop all services                   |
| `make logs`          | Follow logs for all services        |
| `make migrate`       | Run Alembic database migrations     |
| `make test`          | Run unit and integration tests      |
| `make clean`         | Stop services and remove volumes    |
| `make create-admin`  | Create default admin user           |
| `make setup-demo`    | Set up the demo client application  |

---

## Exposing to the Internet

### Ngrok (for Admin UI / API)

```bash
cp ngrok.example.yml ngrok.yml   # then set your own authtoken in ngrok.yml
ngrok http 80 --config ngrok.yml
```

### Cloudflared (for Demo Website)

```bash
cloudflared tunnel --url http://localhost:5000
```

## Project Structure

```
VietCMS/
├── docker-compose.yml          # Orchestrates all services
├── .env                        # Environment configuration (from env-example.txt)
├── env-example.txt             # Example environment variables
├── Makefile                    # Development shortcuts
├── ngrok.example.yml           # Example Ngrok config (copy to ngrok.yml)
│
├── nginx/                      # Reverse proxy config
│   └── default.conf
│
├── services/
│   ├── moderation-api/         # REST API (FastAPI)
│   │   ├── app/                # Application source code
│   │   ├── alembic/            # Database migrations
│   │   ├── Dockerfile
│   │   └── requirements.txt
│   │
│   ├── moderation-worker/      # AI moderation worker
│   │   ├── nlp/                # NLP pipeline (PhoBERT, rules, preprocessing)
│   │   ├── models/             # Model architectures & cached weights
│   │   ├── data/               # Dataset loaders & downloaders
│   │   ├── training/           # Training scripts
│   │   ├── image/              # Image moderation module
│   │   ├── audio/              # Audio moderation module
│   │   ├── worker.py           # Main worker entry point
│   │   ├── config.py           # Worker configuration
│   │   ├── setup.sh / setup.ps1# Automated setup scripts
│   │   ├── Dockerfile
│   │   └── requirements.txt
│   │
│   ├── webhook-dispatcher/     # Webhook delivery service
│   │   └── Dockerfile
│   │
│   └── admin-ui/               # Admin dashboard (Vite + React)
│       ├── src/
│       ├── Dockerfile
│       └── package.json
│
├── demo-client-website/        # Demo integration example
│   ├── src/                    # Frontend (Vite + React)
│   ├── backend/                # Backend server
│   └── Dockerfile
│
├── client-sdk/                 # Client integration SDKs
│   ├── nodejs/
│   └── python/
│
├── scripts/                    # Helper scripts
│   ├── init-db.sql             # Database initialization
│   ├── create-admin.sql        # Admin user creation
│   ├── register-demo.py        # Demo client registration
│   └── setup-demo-client.*     # Demo setup automation
│
├── monitoring/                 # Observability stack
│   ├── prometheus.yml
│   └── grafana/
│
├── docker-compose.test.yml     # Services for the integration tests
├── docker-compose.loadtest.yml # Adds the API for the load test
│
└── tests/                      # Integration, end-to-end and load tests
```

---

## References
1. Nguyen Dat Quoc, Nguyen Anh Tu, "PhoBERT: Pre-trained language models
for Vietnamese", Findings of EMNLP 2020.
2. Luu, S.T., Nguyen, K.V., Nguyen, N.L.-T. "A Large-Scale Dataset for Hate Speech
Detection on Vietnamese Social Media Texts", IEA/AIE 2021.
3. Nguyen, L.T., Nguyen, K.V., Nguyen, N.L.-T. "Constructive and Toxic Speech Detection
for Open-Domain Social Media Comments in Vietnamese", IEA/AIE 2021.
4. Devlin, J., et al. "BERT: Pre-training of Deep Bidirectional Transformers for
Language Understanding." NAACL 2019.
5. Vaswani, A., et al. "Attention Is All You Need." NeurIPS 2017.
6. Wolf, T., et al. "Transformers: State-of-the-Art Natural Language Processing."
EMNLP 2020.
7. Newman, S. "Building Microservices." O'Reilly Media, 2021.
8. Lin, T.Y., et al. "Focal Loss for Dense Object Detection." ICCV 2017.
9. FastAPI Documentation, https://fastapi.tiangolo.com/
10. PyTorch Documentation, https://pytorch.org/docs/
11. Hugging Face Transformers, https://huggingface.co/docs/transformers/
12. RabbitMQ Documentation, https://www.rabbitmq.com/documentation.html
13. Docker Documentation, https://docs.docker.com/
14. PostgreSQL Documentation, https://www.postgresql.org/docs/
