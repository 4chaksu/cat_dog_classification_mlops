# 🐱🐶 Cat vs Dog Classification — End-to-End MLOps Pipeline

## MLOps Assignment 2

An end-to-end MLOps pipeline for binary image classification of Cats and Dogs.

The project demonstrates the complete machine-learning lifecycle:

**Data Versioning → Model Development → Experiment Tracking → API Packaging → Docker → Automated Testing → CI → Container Registry → CD → Deployment → Smoke Testing → Monitoring → Post-Deployment Evaluation**

---

# 1. Project Overview

### Use Case

Binary image classification for a pet adoption platform.

The system accepts an image and predicts whether it contains a:

- Cat
- Dog

### Dataset

Cats and Dogs binary image classification dataset.

Images are preprocessed to:

- RGB format
- 224 × 224 pixels

The dataset is divided into:

- Training
- Validation
- Test

Data augmentation is applied during training to improve generalization.

---

# 2. MLOps Architecture

```text
                         ┌─────────────────────┐
                         │     Source Code      │
                         │        GitHub        │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │    Git + DVC        │
                         │ Versioning          │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │ Model Development   │
                         │    CatDogCNN        │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │       MLflow        │
                         │ Experiment Tracking │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │  best_model.pt      │
                         │  Model Artifact     │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │     FastAPI         │
                         │ /health             │
                         │ /predict            │
                         │ /metrics            │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │       Docker        │
                         │     Container       │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │   GitHub Actions    │
                         │       CI            │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │       GHCR          │
                         │ Container Registry  │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │ GitHub Actions CD   │
                         │ Self-hosted Runner   │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │ Docker Compose      │
                         │ Windows Machine     │
                         └──────────┬──────────┘
                                    │
                         ┌──────────┴──────────┐
                         ▼                     ▼
                  /health check          /predict
                         │                     │
                         └──────────┬──────────┘
                                    ▼
                         ┌─────────────────────┐
                         │ Monitoring & Logs   │
                         │ /metrics            │
                         │ Docker logs         │
                         └─────────────────────┘
```

---

# 3. Technology Stack

| Area | Technology |
|---|---|
| Programming | Python 3.12 |
| Deep Learning | PyTorch |
| Computer Vision | Torchvision |
| Model | CatDogCNN |
| Data Processing | PyTorch / Torchvision |
| Experiment Tracking | MLflow |
| API | FastAPI |
| API Server | Uvicorn |
| Testing | Pytest |
| Containerization | Docker |
| Deployment | Docker Compose |
| CI/CD | GitHub Actions |
| Container Registry | GitHub Container Registry (GHCR) |
| Runner | GitHub Self-hosted Windows Runner |
| Dataset Versioning | DVC |
| Metrics | In-app monitoring counters |
| Logging | Python logging + Docker logs |

---

# 4. Project Structure

```text
cat_dog_classification_mlops/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── artifacts/
│   └── best_model.pt
│
├── config/
│   └── config.yaml
│
├── data/
│   ├── raw/
│   └── processed/
│
├── experiments/
│   └── post_deployment_metrics.json
│
├── src/
│   ├── api/
│   │   └── main.py
│   │
│   ├── data/
│   │   └── dataset.py
│   │
│   ├── evaluation/
│   │   ├── evaluate.py
│   │   └── post_deployment.py
│   │
│   ├── models/
│   │   └── cnn.py
│   │
│   └── training/
│       └── train.py
│
├── tests/
│   ├── test_evaluation.py
│   ├── test_inference.py
│   ├── test_model.py
│   └── test_preprocess.py
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements-docker.txt
├── dvc.yaml
├── dvc.lock
└── README.md
```

---

# M1 — Model Development & Experiment Tracking

## 5. Data & Code Versioning

Git is used for source-code version control.

DVC is used for dataset/data versioning.

Important versioned components include:

- Source code
- Dataset
- Preprocessed dataset
- Configuration
- Model artifacts

Example Git commands:

```powershell
git status
git add .
git commit -m "Update project"
git push origin main
```

DVC is used to track data without storing large datasets directly in Git.

---

# 6. Data Preprocessing

Images are resized to:

```text
224 × 224
```

Training preprocessing includes:

- Resize
- Random horizontal flip
- Random rotation
- Tensor conversion
- Normalization

Evaluation preprocessing includes:

- Resize
- Tensor conversion
- Normalization

ImageNet normalization values are used:

```python
mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]
```

The normalization operation transforms each channel approximately as:

```text
normalized = (pixel - mean) / std
```

---

# 7. Baseline Model

A CNN model named `CatDogCNN` is implemented for binary classification.

The model produces two output classes:

```text
0 → Cat
1 → Dog
```

The trained model is saved as:

```text
artifacts/best_model.pt
```

The model is loaded during API startup using CPU inference.

---

# 8. Experiment Tracking with MLflow

MLflow is used to track model experiments.

Tracked information includes:

### Parameters

- Model name
- Dataset
- Number of test images
- Image size
- Model checkpoint

### Metrics

- Accuracy
- Precision
- Recall
- F1-score

### Artifacts

- Model checkpoint
- Confusion matrix

Example evaluation command:

```powershell
python -m src.evaluation.evaluate
```

The MLflow experiment is:

```text
cat_dog_classification
```

---

# M2 — Model Packaging & Containerization

# 9. FastAPI Inference Service

The trained model is exposed through a REST API using FastAPI.

## API Endpoints

### Health

```http
GET /health
```

Example:

```powershell
curl.exe http://localhost:8000/health
```

Response:

```json
{
  "status": "healthy",
  "model": "CatDogCNN"
}
```

---

### Prediction

```http
POST /predict
```

The endpoint accepts an image file and returns the predicted class and probabilities.

Example:

```powershell
curl.exe -X POST "http://localhost:8000/predict" `
  -F "file=@C:\Users\vinay\Downloads\cat.jpg"
```

Example response:

```json
{
  "label": "Dog",
  "probabilities": {
    "Cat": 0.3905,
    "Dog": 0.6095
  }
}
```

---

### Metrics

```http
GET /metrics
```

Example:

```powershell
curl.exe http://localhost:8000/metrics
```

Example response:

```json
{
  "total_requests": 4,
  "successful_requests": 3,
  "failed_requests": 0,
  "average_latency_ms": 90.43
}
```

---

# 10. Dependency Management

The project uses pinned dependencies for reproducibility.

Two dependency files are maintained:

```text
requirements.txt
requirements-docker.txt
```

The Docker-specific requirements are used to create the production inference container.

---

# 11. Docker Containerization

The inference service is containerized using Docker.

Build locally:

```powershell
docker compose build
```

Start the service:

```powershell
docker compose up -d
```

Check deployment:

```powershell
docker compose ps
```

Stop deployment:

```powershell
docker compose down
```

---

# M3 — CI Pipeline

# 12. Automated Testing

Pytest is used for automated testing.

The test suite covers:

### Preprocessing

- Output shape
- Output data type

### Model

- Output shape
- Output is a tensor
- Model has two classes

### Inference

- Health endpoint
- Prediction endpoint

### Evaluation

- Evaluation metrics
- Confusion matrix

Run tests locally:

```powershell
python -m pytest -v
```

Final test result:

```text
9 passed
```

Example:

```text
tests/test_evaluation.py::test_evaluation_metrics PASSED
tests/test_evaluation.py::test_confusion_matrix_shape PASSED
tests/test_inference.py::test_health_endpoint PASSED
tests/test_inference.py::test_predict_endpoint PASSED
tests/test_model.py::test_model_output_shape PASSED
tests/test_model.py::test_model_output_is_tensor PASSED
tests/test_model.py::test_model_has_two_classes PASSED
tests/test_preprocess.py::test_eval_transform_output_shape PASSED
tests/test_preprocess.py::test_eval_transform_output_dtype PASSED

9 passed
```

---

# 13. GitHub Actions CI

GitHub Actions automatically executes the CI pipeline on:

```text
push → main
pull_request → main
```

The CI pipeline performs:

```text
Checkout repository
        ↓
Setup Python
        ↓
Install dependencies
        ↓
Install PyTorch CPU
        ↓
Download model artifact
        ↓
Run pytest
        ↓
Login to GHCR
        ↓
Build Docker image
        ↓
Push Docker image to GHCR
```

Docker image:

```text
ghcr.io/4chaksu/cat_dog_classification_mlops:latest
```

---

# 14. GitHub Container Registry

The Docker image is published to GitHub Container Registry.

Image:

```text
ghcr.io/4chaksu/cat_dog_classification_mlops:latest
```

The deployment machine pulls this image during CD.

Example:

```powershell
docker pull ghcr.io/4chaksu/cat_dog_classification_mlops:latest
```

---

# M4 — Continuous Deployment

# 15. Deployment Target

Docker Compose is used as the deployment target.

The deployment configuration is defined in:

```text
docker-compose.yml
```

The service exposes:

```text
localhost:8000
```

---

# 16. Self-hosted GitHub Runner

A self-hosted Windows GitHub Actions runner is configured on the deployment machine.

Runner labels:

```text
self-hosted
Windows
X64
```

The runner executes the CD job directly on the deployment machine.

Runner is started using:

```powershell
cd actions-runner
.\run.cmd
```

When active, the runner shows:

```text
Connected to GitHub

Listening for Jobs
```

---

# 17. CD Pipeline

The CD job runs after successful CI.

```text
CI succeeds
     ↓
Self-hosted Windows Runner
     ↓
Pull latest GHCR image
     ↓
docker compose down
     ↓
docker compose up -d
     ↓
Wait for application
     ↓
Health check
     ↓
Prediction smoke test
     ↓
Deployment successful
```

---

# 18. Deployment Health Check

The CD pipeline calls:

```http
GET /health
```

The deployment fails if the service does not return HTTP 200.

Example response:

```json
{
  "status": "healthy",
  "model": "CatDogCNN"
}
```

---

# 19. Prediction Smoke Test

After deployment, the CD pipeline also calls:

```http
POST /predict
```

The smoke test validates:

- Response is not empty
- Response is valid JSON
- `label` exists
- `probabilities` exists

The pipeline fails if the prediction smoke test fails.

This verifies not only that the container is running, but also that the deployed ML model can actually perform inference.

---

# M5 — Monitoring, Logging & Post-Deployment Evaluation

# 20. Application Logging

Python logging is implemented inside the FastAPI service.

The application logs:

- Model loading
- HTTP requests
- HTTP status
- Request latency
- Prediction results
- Prediction probabilities
- Failed requests

Example:

```text
model_loaded path=artifacts/best_model.pt
```

Example request log:

```text
request method=POST path=/predict status=200 latency_ms=251.56
```

Example prediction log:

```text
prediction label=Dog
cat_probability=0.3905
dog_probability=0.6095
```

Sensitive input data is not logged.

---

# 21. Monitoring Metrics

The API maintains basic in-memory monitoring counters.

Tracked metrics:

```text
total_requests
successful_requests
failed_requests
average_latency_ms
```

Example:

```powershell
curl.exe http://localhost:8000/metrics
```

Example:

```json
{
  "total_requests": 4,
  "successful_requests": 3,
  "failed_requests": 0,
  "average_latency_ms": 90.43
}
```

---

# 22. Docker Logs

Application logs can be viewed using:

```powershell
docker compose logs --tail=50 cat-dog-api
```

Example:

```text
model_loaded path=artifacts/best_model.pt

request method=GET path=/health
status=200
latency_ms=8.98

prediction label=Dog
cat_probability=0.3905
dog_probability=0.6095

request method=POST path=/predict
status=200
latency_ms=251.56
```

---

# 23. Post-Deployment Model Evaluation

A post-deployment evaluation script sends a batch of 20 images to the deployed `/predict` endpoint.

Run:

```powershell
python -m src.evaluation.post_deployment
```

The script compares:

```text
True Label
     vs
Predicted Label
```

and calculates:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

---

# 24. Post-Deployment Results

The deployed model was evaluated on:

```text
20 requests
```

Results:

```text
Requests:  20
Success:   20
Failed:    0

Accuracy:  0.5500
Precision: 0.5455
Recall:    0.6000
F1-score:  0.5714
```

Confusion matrix:

```text
[[5, 5],
 [4, 6]]
```

Class order:

```text
[Cat, Dog]
```

The results are saved to:

```text
experiments/post_deployment_metrics.json
```

---

# 25. End-to-End Verification

The complete deployed application was verified locally.

## Container

```powershell
docker compose ps
```

Result:

```text
cat-dog-api
Up
0.0.0.0:8000->8000/tcp
```

## Health

```powershell
curl.exe http://localhost:8000/health
```

Result:

```json
{
  "status": "healthy",
  "model": "CatDogCNN"
}
```

## Metrics

```powershell
curl.exe http://localhost:8000/metrics
```

Result:

```json
{
  "total_requests": 4,
  "successful_requests": 3,
  "failed_requests": 0,
  "average_latency_ms": 90.43
}
```

## Prediction

```powershell
curl.exe -X POST "http://localhost:8000/predict" `
  -F "file=@C:\Users\vinay\Downloads\cat.jpg"
```

Result:

```json
{
  "label": "Dog",
  "probabilities": {
    "Cat": 0.3905,
    "Dog": 0.6095
  }
}
```

---

# 26. Final MLOps Workflow

The complete pipeline is:

```text
                         CODE / DATA
                              │
                              ▼
                       Git + DVC
                              │
                              ▼
                    Model Development
                              │
                              ▼
                         CatDogCNN
                              │
                              ▼
                     best_model.pt
                              │
                              ▼
                           MLflow
                              │
                              ▼
                         FastAPI API
                              │
                              ▼
                           Docker
                              │
                              ▼
                     GitHub Actions CI
                              │
                    ┌─────────┴─────────┐
                    ▼                   ▼
                 Pytest            Docker Build
                    │                   │
                    │                   ▼
                    │                 GHCR
                    │                   │
                    └─────────┬─────────┘
                              ▼
                     Self-hosted Runner
                              │
                              ▼
                       Docker Pull
                              │
                              ▼
                     Docker Compose
                              │
                              ▼
                       /health check
                              │
                              ▼
                     /predict smoke test
                              │
                              ▼
                         Deployment
                              │
                              ▼
                    Logging + Monitoring
                              │
                              ▼
                  Post-Deployment Evaluation
```

---

# 27. M1–M5 Completion Checklist

## M1 — Model Development & Experiment Tracking

- [x] Git source-code versioning
- [x] DVC dataset versioning
- [x] Preprocessed dataset
- [x] Train/validation/test split
- [x] Data augmentation
- [x] Baseline CNN
- [x] Serialized `.pt` model
- [x] MLflow experiment tracking
- [x] Parameters logged
- [x] Metrics logged
- [x] Confusion matrix artifact
- [x] Model artifact logged

## M2 — Model Packaging & Containerization

- [x] FastAPI inference service
- [x] `/health`
- [x] `/predict`
- [x] Class probabilities
- [x] Version-pinned dependencies
- [x] Dockerfile
- [x] Local Docker deployment
- [x] Curl prediction verification

## M3 — CI Pipeline

- [x] Pytest tests
- [x] Preprocessing tests
- [x] Model tests
- [x] Inference tests
- [x] Evaluation tests
- [x] GitHub Actions
- [x] Automatic dependency installation
- [x] Automatic test execution
- [x] Docker image build
- [x] GHCR publishing
- [x] 9/9 tests passing

## M4 — Continuous Deployment

- [x] Docker Compose deployment
- [x] Self-hosted Windows runner
- [x] Automatic GHCR image pull
- [x] Automatic deployment on main branch
- [x] Health check
- [x] Prediction smoke test
- [x] Pipeline failure on smoke-test failure
- [x] Successful end-to-end CD pipeline

## M5 — Monitoring & Submission

- [x] Request logging
- [x] Prediction logging
- [x] Request count
- [x] Successful request count
- [x] Failed request count
- [x] Latency tracking
- [x] `/metrics` endpoint
- [x] Docker log monitoring
- [x] Post-deployment evaluation
- [x] 20 post-deployment requests
- [x] Accuracy/Precision/Recall/F1
- [x] Confusion matrix
- [ ] Final submission ZIP
- [ ] <5-minute demonstration recording

---

# 28. Useful Commands

## Run tests

```powershell
python -m pytest -v
```

## Start Docker deployment

```powershell
docker compose up -d
```

## Stop Docker deployment

```powershell
docker compose down
```

## Check containers

```powershell
docker compose ps
```

## Health check

```powershell
curl.exe http://localhost:8000/health
```

## Metrics

```powershell
curl.exe http://localhost:8000/metrics
```

## Prediction

```powershell
curl.exe -X POST "http://localhost:8000/predict" `
  -F "file=@C:\Users\vinay\Downloads\cat.jpg"
```

## Docker logs

```powershell
docker compose logs --tail=50 cat-dog-api
```

## Post-deployment evaluation

```powershell
python -m src.evaluation.post_deployment
```

## Start GitHub self-hosted runner

```powershell
cd actions-runner
.\run.cmd
```

---

# 29. Conclusion

This project implements a complete end-to-end MLOps workflow for a Cat vs Dog image classification model.

The pipeline automates:

```text
Model → API → Docker → Tests → CI → Registry → CD → Deployment → Smoke Tests → Monitoring → Evaluation
```

The deployed model is accessible through a FastAPI REST service and is automatically redeployed when changes are pushed to the `main` branch.

The project demonstrates reproducibility, automated testing, containerization, continuous integration, continuous deployment, post-deployment validation, logging, monitoring, and model performance evaluation.

---

## Assignment Deliverables

The final submission should contain:

1. Complete source code
2. Configuration files
3. DVC files
4. CI/CD workflow
5. Docker configuration
6. Docker Compose deployment configuration
7. Trained model artifact
8. Post-deployment evaluation results
9. Screen recording demonstrating the complete workflow