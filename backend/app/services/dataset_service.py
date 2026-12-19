"""Loads validated synthetic benchmark datasets via the DomainRegistry or direct path."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from app.config import DATA_DIR
from app.domains.bootstrap import get_app_registry
from app.domains.registry import DomainRegistry
from app.models.schemas import WaterloggingTestCase

DEFAULT_DATASET_PATH = DATA_DIR / "waterlogging_test_cases.json"


def load_domain_dataset(
    domain_id: str,
    *,
    registry: DomainRegistry | None = None,
) -> tuple[dict[str, Any], list[BaseModel]]:
    """Load metadata and validated domain test cases for any registered domain."""
    reg = registry or get_app_registry()
    bundle = reg.get(domain_id)
    return bundle.dataset_loader()


def load_benchmark_dataset(path: Path | None = None) -> tuple[dict[str, Any], list[WaterloggingTestCase]]:
    """Backward-compatible loader for the original Waterlogging synthetic benchmark."""
    target = path or DEFAULT_DATASET_PATH
    if not target.exists():
        raise FileNotFoundError(f"Benchmark dataset file not found at {target}")

    raw = json.loads(target.read_text(encoding="utf-8"))
    cases = [WaterloggingTestCase.model_validate(item) for item in raw.get("cases", [])]
    metadata = {
        "dataset_name": raw.get("dataset_name", "urban_waterlogging_synthetic_v1"),
        "version": raw.get("version", "1.0.0"),
        "disclosure": raw.get(
            "disclosure",
            "Synthetic benchmark dataset for prototype validation only.",
        ),
        "label_construction_rule": raw.get("label_construction_rule", ""),
        "case_count": len(cases),
        "positive_count": sum(1 for c in cases if c.is_bottleneck),
        "negative_count": sum(1 for c in cases if not c.is_bottleneck),
    }
    return metadata, cases
