
CHECK demo.mp4
# OpenMLOps Challenge — CIFAR-10 CNN Classifier with Full MLOps Pipeline

> **Ecole Polytechnique de Sousse — MLOps Challenge**
> CNN image classifier on CIFAR-10 with a fully open-source MLOps workflow running via Docker Compose.

---

## 🏗️ Architecture Overview

```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│    MinIO    │    │   MLflow    │    │    ZenML    │    │  Evidently  │
│  (S3/DVC)  │    │  (Tracking) │    │(Orchestrate)│    │ (Monitoring)│
│  :9000/9001 │    │    :5000    │    │    :8080    │    │  (in-pipeline)│
└─────────────┘    └─────────────┘    └─────────────┘    └─────────────┘
       ▲                  ▲                  ▲
       │                  │                  │
┌──────┴──────────────────┴──────────────────┴──────┐
│              Docker Compose Network               │
├───────────────────────┬───────────────────────────┤
│   Training Pipeline   │   Monitoring Pipeline     │
│   (8 steps)           │   (4 steps)               │
└───────────────────────┴───────────────────────────┘
```

## 🛠️ Tech Stack

| Tool | Purpose | Version |
|------|---------|---------|
| PyTorch | CNN Model (ResNet-18) | 2.2.2 |
| DVC | Data versioning → MinIO | 3.66.1 |
| MLflow | Experiment tracking + Model Registry | 2.19.0 |
| ZenML | Pipeline orchestration | 0.93.3 |
| Evidently | Drift detection + monitoring | 0.4.30 |
| MinIO | Local S3 storage for DVC + MLflow | latest |
| Docker Compose | Container orchestration | — |

---

## 📁 Project Structure

```
mlopen/
├── docker-compose.yml
├── Dockerfile.training
├── Dockerfile.monitoring
├── requirements.txt
├── run_training.py
├── run_monitoring.py
├── .env
├── .dvc/
│   └── config                  # DVC remote → MinIO
├── data/
│   └── raw.dvc                 # DVC-tracked CIFAR-10 data
└── src/
    ├── model/
    │   └── resnet.py           # Modified ResNet-18 for CIFAR-10
    ├── pipelines/
    │   ├── training_pipeline.py
    │   └── monitoring_pipeline.py
    └── steps/
        ├── ingest_data.py
        ├── validate_data.py
        ├── split_data.py
        ├── preprocess.py
        ├── train.py
        ├── evaluate.py
        ├── register_model.py
        ├── export_model.py
        ├── collect_inference_data.py
        ├── run_evidently_report.py
        ├── trigger_decision.py
        └── store_monitoring_artifacts.py
```

---

## ⚙️ Prerequisites

- Docker Desktop (with GPU support enabled)
- NVIDIA GPU + CUDA drivers (for training)
- Git + DVC installed locally
- 8GB+ disk space

---

## 🚀 Quick Start — Run Everything

### 1. Clone the repository

```bash
git clone https://github.com/drakedeveloper/challenge.git
cd mlopen
```

### 2. Pull data from DVC remote (MinIO)

> Make sure MinIO is running first (step 3), then come back to pull data.

```bash
dvc pull
```

### 3. Start infrastructure services

```bash
docker compose up -d minio minio-setup mlflow zenml
```

Wait ~30 seconds for all services to be healthy. Verify:

```bash
docker ps
```

All containers should show `healthy` or `running`.

### 4. Run the training pipeline

```bash
docker compose up training
```

This runs all 8 steps:
- Downloads CIFAR-10 via torchvision
- Validates, splits, and preprocesses data
- Trains ResNet-18 for 50 epochs (~20-30 min on GPU)
- Evaluates and logs metrics + artifacts to MLflow
- Registers model in MLflow Model Registry
- Exports model to ONNX format

Wait for `training exited with code 0` before proceeding.

### 5. Run the monitoring pipeline

```bash
docker compose run --no-deps monitoring
```

This runs all 4 steps:
- Runs inference on 1000 test samples
- Generates Evidently drift detection report
- Decides whether retraining is needed
- Archives reports and logs to MLflow

---

## 🌐 Service URLs

| Service | URL | Credentials |
|---------|-----|-------------|
| MLflow UI | http://localhost:5000 | No auth required |
| ZenML Dashboard | http://localhost:8080 | admin / admin |
| MinIO Console | http://localhost:9001 | minioadmin / minioadmin123 |

---

## 🤖 Model Details

**Architecture:** Modified ResNet-18 for CIFAR-10 (32×32 images)

```python
# Key modifications:
model.conv1  = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
model.maxpool = nn.Identity()   # removed — images too small
model.fc      = nn.Linear(512, 10)  # 10 CIFAR-10 classes
```

**Training config:**

| Parameter | Value |
|-----------|-------|
| Optimizer | SGD (momentum=0.9, weight_decay=5e-4) |
| Scheduler | OneCycleLR (max_lr=0.1, cosine annealing) |
| Batch size | 64 |
| Epochs | 50 |
| Loss | CrossEntropyLoss |

**Data splits (no leakage):**

| Split | Size | Source |
|-------|------|--------|
| Train | 40,000 | 80% of official train set |
| Val | 10,000 | 20% of official train set |
| Test | 10,000 | Official test set (touched once at end) |

**Results:** Test Accuracy: **93.85%** — Macro F1: **0.9386**

---

## 🔁 Pipelines

### Training Pipeline (8 steps)

```
ingest_data → validate_data → split_data → preprocess
     → train → evaluate → register_model → export_model
```

| Step | Description |
|------|-------------|
| `ingest_data` | Downloads CIFAR-10, runs `dvc add` + `dvc push` |
| `validate_data` | Checks all 7 CIFAR-10 files exist |
| `split_data` | Returns train/val/test directory paths |
| `preprocess` | Defines and logs augmentation strategy |
| `train` | Full training loop, logs all metrics to MLflow |
| `evaluate` | Confusion matrix, per-class F1, MLflow artifacts |
| `register_model` | Registers model in MLflow Model Registry → Staging |
| `export_model` | Exports to ONNX (opset 17) + logs to MLflow |

### Monitoring Pipeline (4 steps)

```
collect_inference_data → run_evidently_report
     → trigger_decision → store_monitoring_artifacts
```

| Step | Description |
|------|-------------|
| `collect_inference_data` | Runs inference on 1000 samples → CSV log |
| `run_evidently_report` | Evidently drift report → HTML + JSON |
| `trigger_decision` | Retrain if drift > 30% or accuracy < 80% |
| `store_monitoring_artifacts` | Archives reports + logs to MLflow |

---

## 📊 DVC Data Versioning

Data is versioned with DVC and stored in MinIO (local S3):

```bash
# Check data status
dvc status

# Push data to MinIO
dvc push

# Pull data from MinIO
dvc pull
```

DVC remote config (`.dvc/config`):

```ini
[core]
    remote = minio
['remote "minio"']
    url = s3://dvc-store
    endpointurl = http://localhost:9000
    access_key_id = minioadmin
    secret_access_key = minioadmin123
```

---

## 🔍 Monitoring & Drift Detection

The monitoring pipeline uses **Evidently** to detect:
- **Data drift** across all feature columns (probability scores, confidence)
- **Classification quality** degradation (accuracy, F1, precision, recall)
- **Dataset-level drift** using statistical tests

**Retrain triggers:**
- Drift share > 30% of columns
- Current inference accuracy < 80%

Reports are saved to `./monitoring_reports/` and logged as MLflow artifacts.

---

## 🐳 Environment Variables (`.env`)

```env
MINIO_ROOT_USER=minioadmin
MINIO_ROOT_PASSWORD=minioadmin123
MINIO_ENDPOINT=http://minio:9000
MINIO_BUCKET=dvc-store
MLFLOW_TRACKING_URI=http://mlflow:5000
MLFLOW_EXPERIMENT_NAME=cifar10-resnet
ZENML_STORE_URL=http://zenml:8080
BATCH_SIZE=64
EPOCHS=50
LEARNING_RATE=0.01
NUM_WORKERS=2
```

---

## 🛑 Stopping Everything

```bash
# Stop all containers (keeps volumes/data)
docker compose down

# Stop and DELETE all data (volumes)
docker compose down -v
```

---

## 📝 Git History

```
1. Initialize project with DVC
2. Configure MinIO as DVC remote
3. Add DVC tracked data and monitoring pipeline fixes
```