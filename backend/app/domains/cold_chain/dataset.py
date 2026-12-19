"""Synthetic Cold Chain Monitoring benchmark dataset loader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from app.config import DATA_DIR
from app.domains.cold_chain.schemas import ColdChainTestCase

DEFAULT_COLD_CHAIN_DATASET_PATH = DATA_DIR / "cold_chain_test_cases.json"


def load_cold_chain_dataset(path: Path | None = None) -> tuple[dict[str, Any], list[BaseModel]]:
    """Load metadata and validated ColdChainTestCase records from synthetic JSON."""
    target = path or DEFAULT_COLD_CHAIN_DATASET_PATH
    if not target.exists():
        raise FileNotFoundError(f"Cold Chain dataset file not found at {target}")

    raw = json.loads(target.read_text(encoding="utf-8"))
    cases = [ColdChainTestCase.model_validate(item) for item in raw.get("cases", [])]
    metadata = {
        "dataset_name": raw.get("dataset_name", "cold_chain_synthetic_v1"),
        "version": raw.get("version", "1.0.0"),
        "disclosure": raw.get(
            "disclosure",
            "Synthetic Cold Chain benchmark dataset for prototype validation only.",
        ),
        "label_construction_rule": raw.get("label_construction_rule", ""),
        "case_count": len(cases),
        "positive_count": sum(1 for c in cases if c.is_spoilage_risk),
        "negative_count": sum(1 for c in cases if not c.is_spoilage_risk),
    }
    return metadata, list(cases)
