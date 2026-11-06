"""Project configuration management."""

from __future__ import annotations

import os


def get_config() -> dict:
    """Get project configuration from environment variables or defaults."""
    return {
        "data_root": os.environ.get("EVHOST_DATA_ROOT", "./data"),
        "output_root": os.environ.get("EVHOST_OUTPUT_ROOT", "./outputs"),
        "model_root": os.environ.get("EVHOST_MODEL_ROOT", "./models"),
    }
