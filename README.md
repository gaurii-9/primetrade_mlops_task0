# MLOps Batch Signal Job

A minimal MLOps-style batch pipeline that loads OHLCV data, computes a rolling-mean signal, and emits structured metrics — fully reproducible and Dockerized.

---

## Project structure

```
.
├── run.py           # Main pipeline script
├── config.yaml      # Job configuration (seed, window, version)
├── data.csv         # Input OHLCV dataset (10 000 rows)
├── requirements.txt # Python dependencies
├── Dockerfile       # Container definition
├── metrics.json     # Sample output from a successful run
├── run.log          # Sample log from a successful run
└── README.md
```

---

## Local run

**Prerequisites:** Python 3.9+

```bash
pip install -r requirements.txt

python run.py \
  --input data.csv \
  --config config.yaml \
  --output metrics.json \
  --log-file run.log
```

---

## Docker build & run

```bash
docker build -t mlops-task .
docker run --rm mlops-task
```

The container bundles `data.csv` and `config.yaml`, runs the pipeline, and prints the final metrics JSON to stdout.  
Exit code `0` = success, non-zero = failure.

---

## Example metrics.json

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 16,
  "seed": 42,
  "status": "success"
}
```

> **Note:** The first 4 rows (window − 1) have no rolling mean and are excluded from signal computation, giving `rows_processed = 9996` out of 10 000 total rows.

---

## Config fields

| Field     | Type   | Description                          |
|-----------|--------|--------------------------------------|
| `seed`    | int    | NumPy random seed for reproducibility |
| `window`  | int    | Rolling mean window size              |
| `version` | string | Pipeline version tag                  |

---

## Signal logic

```
rolling_mean = close.rolling(window).mean()
signal = 1  if close > rolling_mean
         0  otherwise
```

Rows where `rolling_mean` is NaN (first `window − 1` rows) are excluded from all metric calculations.
