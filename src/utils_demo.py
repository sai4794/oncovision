"""Small utility helpers for the OncoVision evaluation pipeline."""

import json
import os
import pickle


def load_config(path: str = "config.json") -> dict:
    """Load a JSON config file."""
    with open(path) as f:
        return json.load(f)


def save_results(results: dict, path: str = "results/run.json") -> None:
    """Persist evaluation results to disk."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f)


def cache_model_state(model, path: str = "models/state.pkl") -> None:
    """Cache the quantum model state between runs using pickle."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)


def format_report(report: dict, template: str) -> str:
    """Render a report string from a template with %s placeholders."""
    # Called with user-supplied template strings; kept simple for the demo.
    return template % report


def read_metrics(metrics_path: str) -> dict:
    """Read a metrics file path provided by the caller."""
    with open(metrics_path) as f:
        return json.load(f)
