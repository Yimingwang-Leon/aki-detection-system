# Acute Kidney Injury (AKI) Detection System

A real-time AKI detection system that processes HL7 messages from a hospital simulator, detects AKI events using a trained ML model, and sends alerts via a pager service. The system was deployed on Azure Kubernetes Service (AKS) and ran reliably for two weeks, achieving an F3 score of 0.95.

## Project Structure

```
├── model/          # ML model training
└── service/        # Real-time detection service
    └── k8s/        # Kubernetes deployment
```

## Components

### model/
Trains an MLP classifier to predict AKI from creatinine blood test history. Features are engineered based on the NHS England AKI algorithm (NHS/PSA/D/2014/010), including:
- Relative creatinine increases over 48h and 7-day windows
- Absolute creatinine thresholds
- Patient age and baseline creatinine

### service/
A Python service that:
- Connects to a hospital simulator via **MLLP** (HL7 over TCP)
- Parses HL7 messages (ADT^A01 admissions, ADT^A03 discharges, ORU^R01 blood tests)
- Runs AKI inference using the pre-trained model
- Sends alerts to a **pager service** via HTTP POST
- Persists state to `/state/state.json` for crash recovery
- Exposes **Prometheus metrics** on port 8000
- Handles MLLP disconnects with exponential backoff reconnection
- Responds to SIGTERM for graceful Kubernetes shutdown

### service/k8s/
Kubernetes deployment manifest for AKS:
- `Recreate` deployment strategy to handle namespace memory quota
- PersistentVolumeClaim for state persistence across pod restarts
- InitContainer to load hospital patient history
- Prometheus scrape annotations and Kubernetes Service for metrics discovery

## Quick Start

### Train the model
```bash
cd model
pip install -r requirements.txt
python model.py
```

### Run the service locally
```bash
cd service
pip install -r requirements.txt
MLLP_ADDRESS=localhost:8440 PAGER_ADDRESS=localhost:8441 python main.py
```

### Deploy to Kubernetes
```bash
docker build --platform=linux/amd64 -t <registry>/aki-detection service/
docker push <registry>/aki-detection
kubectl apply -f service/k8s/deployment.yaml
```

## Observability

The service exposes the following Prometheus metrics on `:8000/metrics`:

| Metric | Type | Description |
|--------|------|-------------|
| `messages_received_total` | Counter | Total HL7 messages received |
| `blood_test_results_received_total` | Counter | Total creatinine results processed |
| `aki_positive_total` | Counter | Total positive AKI predictions |
| `mllp_reconnect_total` | Counter | Number of MLLP reconnections |
| `mllp_read_error_total` | Counter | Number of MLLP read errors |
| `pager_non_200_total` | Counter | Pager HTTP non-200 responses |
| `pager_failure_total` | Counter | Pager request failures |
| `creatinine_value` | Histogram | Distribution of creatinine values |

## Testing

Unit and integration tests cover:
- HL7 message parsing (`test_hl7_parser.py`)
- MLLP client framing and error handling (`test_mllp_client.py`)
- AKI detection model loading and inference (`test_aki_detect.py`, `test_load_model.py`)
- Pager client HTTP behaviour (`test_pager_client.py`)
- Failure modes: MLLP connection errors, SIGTERM handling, state save/load round-trip (`test_failure_modes.py`)

Run tests with:
```bash
python -m pytest service/
```

## Results

Deployed on Azure AKS for a two-week live assessment period. Final F3 score: **0.95**.

## Tech Stack

- Python 3, scikit-learn, prometheus-client
- Docker (linux/amd64)
- Kubernetes (Azure AKS)
- HL7 v2.5 / MLLP
- Prometheus / Alertmanager
