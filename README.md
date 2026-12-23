## VietCMS — Vietnamese Content Moderation Service
  An AI-powered, microservice-based content moderation platform built for Vietnamese-language content.
  Detect toxicity, hate speech, harassment, spam, PII, and more — in text and images.

[![CI](https://github.com/khangnguyenthe18/VietCMS/actions/workflows/ci.yml/badge.svg)](https://github.com/khangnguyenthe18/VietCMS/actions/workflows/ci.yml)

---

## 📋 Table of Contents

- [Overview](#overview)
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
- [Model Status](#model-status)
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
- **NLP pipeline** — A multi-task architecture on [PhoBERT](https://github.com/VinAIResearch/PhoBERT) (Vietnamese BERT) for toxicity, hate speech, harassment, threats, sexual content, spam, and PII. Trained weights are not included, see [Model Status](#model-status).
- **Rule-based + ML ensemble** — Combines deep-learning inference with rule-based checks, toxic word dictionaries, and variant detection for robust moderation.
- **Async job processing** — RabbitMQ workers with a transactional outbox, so accepted jobs survive a broker outage. Measured throughput: [Load Test Results](#load-test-results).
- **Webhook notifications** — Signed with HMAC-SHA256, retried with exponential backoff, and kept in a dead-letter queue when all attempts fail.
- **Admin dashboard** — A modern web UI for managing clients, reviewing moderation results, and monitoring system health.
- **Client SDKs** — Ready-to-use SDKs for Node.js and Python.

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
python data/download_datasets.py --data-dir ./datasets --dataset all
```

Available datasets:

| Dataset        | Description                               | Source                                              |
| -------------- | -------------------------------------     | --------------------------------------------------- |
| **ViHSD**      | Vietnamese Hate Speech Detection          | https://github.com/ongocthanhvan/ViHSD              |
| **ViHOS**      | Vietnamese Hate & Offensive Spans         | https://github.com/tarudesu/ViHOS                   |
| **UIT-ViCTSD** | Vietnamese Constructive/Toxic Speech      | Contact `nlp@uit.edu.vn`                            |
| **UIT-VSMEC**  | Vietnamese Constructive/Multi-emotion     | Contact `nlp@uit.edu.vn`                            |
| **UIT-VSFC**   | Vietnamese Constructive/Customer Feedback | Contact `nlp@uit.edu.vn`                            |


### Training a Custom Model

After downloading datasets, you can train your own model:

```bash
cd services/moderation-worker

# Quick training with recommended settings
bash quick_train.sh

# Or custom training
python training/train_full.py \
    --data-dir ./datasets \
    --output-dir ./checkpoints \
    --batch-size 16 \
    --epochs 10 \
    --learning-rate 2e-5 \
    --use-focal-loss
```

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
| RabbitMQ is down while a job is submitted | The job and its message are saved in one PostgreSQL transaction (`outbox_events`) and the API still answers `202`. A relay in the API publishes the message once the broker is back. |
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
| `services/webhook-dispatcher/tests` | Retry decisions, dead-lettering, malformed messages | nothing |
| `services/moderation-worker/tests` | Batch handling and failures, with fake models | nothing |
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

**Whole pipeline** — submit, PhoBERT inference, database and signed webhook, with 2 worker processes of 2 threads each on the CPU:

| Run | Webhooks received | Throughput |
| --- | ----------------- | ---------- |
| 1,000 short comments, 3 runs | 1,000 of 1,000 each time | **1,071 / 1,479 / 1,475 jobs per minute** |
| 400 comments, one worker killed after 8 s | 400 of 400 | 1,026 jobs per minute |

The worker is the bottleneck, not the API. The workers ran directly on the host with untrained task heads (see [Model Status](#model-status)); trained heads have the same size and need the same computation. Images were not measured.

To repeat the API test:

```bash
pip install -r tests/requirements.txt
docker compose -p vietcms-test -f docker-compose.test.yml -f docker-compose.loadtest.yml up -d --build --wait
REQUESTS_PER_SECOND_PER_USER=8 locust -f tests/locustfile.py --headless \
    -H http://127.0.0.1:58000 -u 40 -r 4 -t 70s --reset-stats --only-summary
```

`python tests/measure_pipeline.py --jobs 1000` measures the whole pipeline once a worker and a dispatcher are running.

---

## Model Status

The text model is a multi-task PhoBERT: seven labels, a severity score and optional span detection. It loads its trained heads from `task_heads.pt` in `MODEL_PATH`, which `training/train_full.py` creates. **That file is not part of this repository.** Without it the worker starts with untrained heads: in our check every label probability stayed near 0.5, below the 0.7 threshold, so the model flagged nothing and only the rules (word lists, variant detection, PII patterns) found violations.

`training/train_quick.py` is a demo. It trains a 3-class classifier on 46 sentences, and the worker does not use its classification layer.

There are no accuracy figures yet, because no trained model has been evaluated on a held-out test set.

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
2. Nguyen Huy Thang et al., "ViHSD: A Vietnamese Hate Speech Detection
Dataset", NAACL 2022.
3. Nguyen Luong Viet et al., "UIT-ViCTSD: A Vietnamese Constructive and Toxic
Speech Detection Dataset", PACLIC 2021.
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
