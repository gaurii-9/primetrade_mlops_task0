import argparse
import json
import logging
import sys
import time

import numpy as np
import pandas as pd
import yaml


def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("mlops_task")
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    fh = logging.FileHandler(log_file)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger


def write_metrics(output_path: str, payload: dict) -> None:
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        raise ValueError("Config file is empty.")
    required = {"seed", "window", "version"}
    missing = required - set(cfg.keys())
    if missing:
        raise ValueError(f"Config missing required fields: {missing}")
    if not isinstance(cfg["seed"], int):
        raise ValueError("Config field 'seed' must be an integer.")
    if not isinstance(cfg["window"], int) or cfg["window"] < 1:
        raise ValueError("Config field 'window' must be a positive integer.")
    if not isinstance(cfg["version"], str):
        raise ValueError("Config field 'version' must be a string.")
    return cfg


def load_dataset(input_path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(input_path)
    except pd.errors.ParserError as e:
        raise ValueError(f"Invalid CSV format: {e}")
    if df.empty:
        raise ValueError("Input CSV is empty.")
    if "close" not in df.columns:
        raise ValueError(f"Required column 'close' not found. Columns present: {list(df.columns)}")
    return df


def compute_signals(df: pd.DataFrame, window: int) -> pd.DataFrame:
    df = df.copy()
    df["rolling_mean"] = df["close"].rolling(window=window).mean()
    df["signal"] = np.where(
        df["rolling_mean"].isna(),
        np.nan,
        (df["close"] > df["rolling_mean"]).astype(int),
    )
    return df


def main():
    parser = argparse.ArgumentParser(description="MLOps batch signal job")
    parser.add_argument("--input", required=True, help="Path to input CSV")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--output", required=True, help="Path to output metrics JSON")
    parser.add_argument("--log-file", required=True, help="Path to log file")
    args = parser.parse_args()

    logger = setup_logging(args.log_file)
    start_time = time.time()
    version = "unknown"

    logger.info("=== Job started ===")

    try:
        # Config 
        logger.info(f"Loading config from: {args.config}")
        cfg = load_config(args.config)
        version = cfg["version"]
        seed = cfg["seed"]
        window = cfg["window"]
        logger.info(f"Config validated — seed={seed}, window={window}, version={version}")

        # Seed 
        np.random.seed(seed)
        logger.info(f"NumPy random seed set to {seed}")

        # Dataset 
        logger.info(f"Loading dataset from: {args.input}")
        df = load_dataset(args.input)
        logger.info(f"Dataset loaded — {len(df)} rows, columns: {list(df.columns)}")

        # Rolling mean
        logger.info(f"Computing rolling mean with window={window}")
        df = compute_signals(df, window)
        valid_rows = df["signal"].notna().sum()
        logger.info(
            f"Rolling mean computed — {window - 1} leading rows excluded (NaN), "
            f"{valid_rows} rows used for signal"
        )

        # Signal 
        logger.info("Generating binary signal (1 if close > rolling_mean, else 0)")
        signal_series = df["signal"].dropna()
        rows_processed = int(len(signal_series))
        signal_rate = float(signal_series.mean())
        logger.info(
            f"Signal generation complete — rows_processed={rows_processed}, "
            f"signal_rate={signal_rate:.4f}"
        )

        # Metrics
        latency_ms = int((time.time() - start_time) * 1000)
        metrics = {
            "version": version,
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": round(signal_rate, 4),
            "latency_ms": latency_ms,
            "seed": seed,
            "status": "success",
        }
        write_metrics(args.output, metrics)
        logger.info(f"Metrics written to: {args.output}")
        logger.info(f"Metrics summary: {metrics}")
        logger.info("=== Job completed successfully ===")

        print(json.dumps(metrics, indent=2))
        sys.exit(0)

    except FileNotFoundError as e:
        _handle_error(logger, version, args.output, f"File not found: {e}")
    except ValueError as e:
        _handle_error(logger, version, args.output, str(e))
    except Exception as e:
        _handle_error(logger, version, args.output, f"Unexpected error: {e}")


def _handle_error(logger, version, output_path, message):
    logger.error(f"Job failed: {message}")
    logger.info("=== Job ended with error ===")
    error_metrics = {"version": version, "status": "error", "error_message": message}
    try:
        write_metrics(output_path, error_metrics)
        logger.info(f"Error metrics written to: {output_path}")
    except Exception as write_err:
        logger.error(f"Could not write error metrics: {write_err}")
    print(json.dumps(error_metrics, indent=2))
    sys.exit(1)


if __name__ == "__main__":
    main()
