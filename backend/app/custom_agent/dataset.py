"""Safe CSV/JSON dataset parser, validator, SHA-256 fingerprinter, and split helper.

Guarantees:
- Size caps: max 1 MB, max 200 rows, max 50 columns.
- Rejects NaN / Infinity / -Infinity in JSON.
- Preserves raw payload and ALL rows (invalid rows are never silently discarded).
- Marks dataset `execution_ready=False` if any required-field/type/label error exists.
- Formula-injection escaping applies ONLY to `display_record`, never mutating
  `raw_payload`, `raw_record`, or `normalized_record`.
- Canonical SHA-256 fingerprint includes schema version, input field signature,
  target label field, ordered records, case IDs, labels, and split assignments.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from typing import Any, Literal

from app.custom_agent.capabilities import _coerce_strict_value
from app.custom_agent.schemas import (
    CustomSpecProfile,
    DatasetCaseRecord,
    DatasetRowError,
    DatasetSplit,
    DatasetValidationResult,
    FieldDefinition,
    uncertainty_handled_missing_fields,
)

MAX_DATASET_BYTES = 1_048_576  # 1 MB
MAX_DATASET_ROWS = 200
MAX_DATASET_COLUMNS = 50
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _escape_formula_value(value: Any) -> Any:
    """Neutralize spreadsheet formula-injection prefixes strictly for display strings."""
    if isinstance(value, str) and value.startswith(_FORMULA_PREFIXES):
        return f"'{value}"
    if isinstance(value, list):
        return [_escape_formula_value(item) for item in value]
    if isinstance(value, dict):
        return {k: _escape_formula_value(v) for k, v in value.items()}
    return value


def _build_display_record(record: dict[str, Any]) -> dict[str, Any]:
    return {k: _escape_formula_value(v) for k, v in record.items()}


def _parse_csv_cell(raw_val: str | None, fdef: FieldDefinition | None) -> tuple[bool, Any, str | None]:
    if raw_val is None or raw_val.strip() == "":
        return True, None, None
    text = raw_val.strip()
    if fdef is None:
        return True, text, None

    if fdef.field_type == "number":
        try:
            num = float(text)
        except ValueError:
            return False, raw_val, f"Cannot parse '{text}' as finite number."
        if not math.isfinite(num):
            return False, raw_val, f"Non-finite number '{text}' rejected."
        return True, num, None

    if fdef.field_type == "integer":
        try:
            # Reject floats like '1.5' for integer fields
            if "." in text:
                return False, raw_val, f"Cannot parse '{text}' as integer."
            val = int(text)
        except ValueError:
            return False, raw_val, f"Cannot parse '{text}' as integer."
        return True, val, None

    if fdef.field_type == "boolean":
        low = text.lower()
        if low in ("true", "1", "yes"):
            return True, True, None
        if low in ("false", "0", "no"):
            return True, False, None
        return False, raw_val, f"Cannot parse '{text}' as boolean (use true/false)."

    if fdef.field_type == "enum":
        allowed = fdef.enum_values or []
        for opt in allowed:
            if isinstance(opt, str) and opt == text:
                return True, opt, None
            if isinstance(opt, int) and not isinstance(opt, bool):
                try:
                    if "." not in text and int(text) == opt:
                        return True, opt, None
                except ValueError:
                    pass
            if isinstance(opt, float):
                try:
                    fval = float(text)
                    if math.isfinite(fval) and fval == opt:
                        return True, opt, None
                except ValueError:
                    pass
        return False, raw_val, f"Value '{text}' not in allowed enum {allowed}."

    if fdef.field_type == "array":
        try:
            parsed = json.loads(text, parse_constant=_reject_non_finite_constant)
        except ValueError:
            return True, [item.strip() for item in text.split("|") if item.strip()], None
        if not isinstance(parsed, list):
            return False, raw_val, "Expected JSON array or pipe-separated list."
        return True, parsed, None

    return True, text, None


def _reject_non_finite_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant '{token}' is not allowed.")


def _parse_label_value(raw_label: Any, source_format: Literal["csv", "json"]) -> tuple[bool, bool | None, str | None]:
    if raw_label is None or (isinstance(raw_label, str) and raw_label.strip() == ""):
        return True, None, None
    if isinstance(raw_label, bool):
        return True, raw_label, None
    if source_format == "csv" and isinstance(raw_label, str):
        low = raw_label.strip().lower()
        if low in ("true", "1", "yes"):
            return True, True, None
        if low in ("false", "0", "no"):
            return True, False, None
    return False, None, f"Label must be a boolean, got {raw_label!r}."


def compute_dataset_fingerprint(
    *,
    profile: CustomSpecProfile,
    rows: list[DatasetCaseRecord],
) -> str:
    """Compute canonical order-preserving SHA-256 over schema, records, IDs, labels, and splits."""
    canonical = {
        "schema_version": profile.schema_version,
        "entity_id_field": profile.entity_id_field,
        "target_label_field": profile.target_label_field,
        "input_fields": [
            {
                "name": f.name,
                "field_type": f.field_type,
                "required": f.required,
                "minimum": f.minimum,
                "maximum": f.maximum,
                "enum_values": f.enum_values,
            }
            for f in profile.input_fields
        ],
        "records": [
            {
                "row_index": r.row_index,
                "case_id": r.case_id,
                "normalized_record": r.normalized_record,
                "label": r.label,
                "split": r.split,
            }
            for r in rows
        ],
    }
    encoded = json.dumps(canonical, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def assign_dataset_splits(
    rows: list[DatasetCaseRecord],
    *,
    tune_ratio: float = 0.75,
) -> tuple[list[DatasetCaseRecord], dict[str, int], str, str]:
    """Deterministically assign 'tune' / 'validation' splits without mutating explicit values.

    Does NOT claim statistical stratification: unassigned rows use reproducible
    index-order assignment. Discloses transparently when a valid two-way split
    cannot be generated.
    """
    if not rows:
        return [], {"tune": 0, "validation": 0}, "none", "No rows supplied; no split assigned."

    updated = [r.model_copy(deep=True) for r in rows]
    explicit_count = sum(1 for r in updated if r.split is not None)
    unassigned_indices = [idx for idx, r in enumerate(updated) if r.split is None]

    if len(updated) < 4:
        for idx in unassigned_indices:
            updated[idx].split = "tune"
        counts = {
            "tune": sum(1 for r in updated if r.split == "tune"),
            "validation": sum(1 for r in updated if r.split == "validation"),
        }
        return (
            updated,
            counts,
            "single_split_insufficient_rows",
            (
                f"Only {len(updated)} row(s) supplied (< 4 required for automatic holdout split); "
                "all unassigned rows placed in 'tune' (single-split in-sample only)."
            ),
        )

    if unassigned_indices:
        # Deterministic index-order assignment: roughly every 4th unassigned row -> validation
        # Guarantees at least 1 validation row and at least 1 tune row when assigning automatically.
        val_target = max(1, round(len(unassigned_indices) * (1.0 - tune_ratio)))
        if val_target >= len(unassigned_indices):
            val_target = len(unassigned_indices) - 1

        step = len(unassigned_indices) / val_target if val_target > 0 else len(unassigned_indices) + 1
        val_positions = {min(len(unassigned_indices) - 1, int((i + 1) * step) - 1) for i in range(val_target)}
        for pos, row_idx in enumerate(unassigned_indices):
            updated[row_idx].split = "validation" if pos in val_positions else "tune"

    counts = {
        "tune": sum(1 for r in updated if r.split == "tune"),
        "validation": sum(1 for r in updated if r.split == "validation"),
    }

    if counts["tune"] == 0 or counts["validation"] == 0:
        strategy = "explicit_single_split"
        disclosure = (
            f"Explicit split assignments leave one split empty (tune={counts['tune']}, "
            f"validation={counts['validation']}); valid two-way tune/validation evaluation is unavailable."
        )
    elif explicit_count == len(updated):
        strategy = "explicit_preserved"
        disclosure = (
            f"All {len(updated)} explicit split assignments preserved verbatim "
            f"(tune={counts['tune']}, validation={counts['validation']})."
        )
    else:
        strategy = "deterministic_index_order"
        disclosure = (
            f"Assigned unassigned rows deterministically by record index order (non-stratified; "
            f"explicit assignments preserved). tune={counts['tune']}, validation={counts['validation']}."
        )
    return updated, counts, strategy, disclosure


def parse_and_validate_dataset(
    *,
    raw_payload: str,
    source_format: Literal["csv", "json"],
    profile: CustomSpecProfile,
    source_type: Literal["user_uploaded", "synthetic_generated"] = "user_uploaded",
    auto_assign_splits: bool = True,
) -> DatasetValidationResult:
    """Safely parse CSV or JSON dataset, preserve all rows, validate strictly, and fingerprint."""
    if not isinstance(raw_payload, str):
        raise ValueError("raw_payload must be a string.")

    payload_bytes = len(raw_payload.encode("utf-8"))
    if payload_bytes > MAX_DATASET_BYTES:
        raise ValueError(
            f"Dataset payload size ({payload_bytes} bytes) exceeds limit ({MAX_DATASET_BYTES} bytes)."
        )

    if source_format == "json":
        try:
            parsed = json.loads(raw_payload, parse_constant=_reject_non_finite_constant)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON dataset: {exc}") from exc
        if isinstance(parsed, dict) and isinstance(parsed.get("cases"), list):
            raw_rows = parsed["cases"]
        elif isinstance(parsed, list):
            raw_rows = parsed
        else:
            raise ValueError("JSON dataset must be a list of row objects or {'cases': [...]}.")
        columns: list[str] = []
        seen_cols: set[str] = set()
        for item in raw_rows:
            if isinstance(item, dict):
                for k in item.keys():
                    if k not in seen_cols:
                        seen_cols.add(k)
                        columns.append(str(k))
    elif source_format == "csv":
        reader = csv.DictReader(io.StringIO(raw_payload))
        if not reader.fieldnames:
            raise ValueError("CSV dataset must include a header row.")
        columns = [c.strip() for c in reader.fieldnames if c is not None]
        raw_rows = [
            {str(k).strip(): v for k, v in row.items() if k is not None}
            for row in reader
        ]
    else:
        raise ValueError(f"Unsupported dataset format '{source_format}'.")

    if len(columns) > MAX_DATASET_COLUMNS:
        raise ValueError(
            f"Dataset column count ({len(columns)}) exceeds limit ({MAX_DATASET_COLUMNS})."
        )
    if len(raw_rows) > MAX_DATASET_ROWS:
        raise ValueError(
            f"Dataset row count ({len(raw_rows)}) exceeds limit ({MAX_DATASET_ROWS})."
        )

    field_map = {f.name: f for f in profile.input_fields}
    uncertainty_handled = uncertainty_handled_missing_fields(profile)
    records: list[DatasetCaseRecord] = []
    all_errors: list[DatasetRowError] = []

    for idx, raw_item in enumerate(raw_rows):
        row_errors: list[DatasetRowError] = []
        if not isinstance(raw_item, dict):
            err = DatasetRowError(
                row_index=idx,
                error_type="invalid_row",
                message=f"Row {idx} must be an object/dict, got {type(raw_item).__name__}.",
            )
            row_errors.append(err)
            all_errors.append(err)
            records.append(
                DatasetCaseRecord(
                    row_index=idx,
                    case_id=f"CASE-{idx + 1:03d}",
                    valid=False,
                    raw_record={"_raw": raw_item},
                    normalized_record={},
                    display_record={"_raw": _escape_formula_value(raw_item)},
                    errors=row_errors,
                )
            )
            continue

        raw_case_id = raw_item.get("case_id")
        case_id = (
            str(raw_case_id).strip()
            if raw_case_id is not None and str(raw_case_id).strip()
            else f"CASE-{idx + 1:03d}"
        )

        normalized: dict[str, Any] = {}
        missing_fields: list[str] = []

        for fdef in profile.input_fields:
            raw_val = raw_item.get(fdef.name)
            if source_format == "csv":
                parse_ok, parsed_val, parse_err = _parse_csv_cell(
                    raw_val if raw_val is None or isinstance(raw_val, str) else str(raw_val),
                    fdef,
                )
                if not parse_ok:
                    e = DatasetRowError(
                        row_index=idx,
                        case_id=case_id,
                        field=fdef.name,
                        error_type="type_error",
                        message=parse_err or f"Invalid value for '{fdef.name}'.",
                    )
                    row_errors.append(e)
                    all_errors.append(e)
                    normalized[fdef.name] = raw_val
                    continue
                val_to_check = parsed_val
            else:
                val_to_check = raw_val

            ok, coerced, err_msg = _coerce_strict_value(val_to_check, fdef)
            if not ok:
                e = DatasetRowError(
                    row_index=idx,
                    case_id=case_id,
                    field=fdef.name,
                    error_type="validation_error",
                    message=err_msg or f"Validation failed for '{fdef.name}'.",
                )
                row_errors.append(e)
                all_errors.append(e)
                normalized[fdef.name] = val_to_check
                continue

            normalized[fdef.name] = coerced
            if coerced is None and fdef.required:
                missing_fields.append(fdef.name)
                if fdef.name not in uncertainty_handled:
                    e = DatasetRowError(
                        row_index=idx,
                        case_id=case_id,
                        field=fdef.name,
                        error_type="missing_required",
                        message=f"Required field '{fdef.name}' is missing.",
                    )
                    row_errors.append(e)
                    all_errors.append(e)

        # Target label validation (optional if dataset is unlabeled)
        label_ok, label_val, label_err = _parse_label_value(
            raw_item.get(profile.target_label_field),
            source_format,
        )
        if not label_ok:
            e = DatasetRowError(
                row_index=idx,
                case_id=case_id,
                field=profile.target_label_field,
                error_type="invalid_label",
                message=label_err or "Invalid target label.",
            )
            row_errors.append(e)
            all_errors.append(e)

        # Explicit split validation
        raw_split = raw_item.get("split")
        split_val: DatasetSplit | None = None
        if raw_split is not None and str(raw_split).strip() != "":
            s = str(raw_split).strip().lower()
            if s in ("tune", "validation"):
                split_val = s  # type: ignore[assignment]
            else:
                e = DatasetRowError(
                    row_index=idx,
                    case_id=case_id,
                    field="split",
                    error_type="invalid_split",
                    message=f"Invalid split '{raw_split}'; expected 'tune' or 'validation'.",
                )
                row_errors.append(e)
                all_errors.append(e)

        # Copy non-schema extra fields safely into display_record (never mutating raw_item)
        raw_copy = dict(raw_item)
        display = _build_display_record({**raw_copy, **normalized})

        records.append(
            DatasetCaseRecord(
                row_index=idx,
                case_id=case_id,
                valid=len(row_errors) == 0,
                raw_record=raw_copy,
                normalized_record=normalized,
                display_record=display,
                label=label_val,
                split=split_val,
                missing_fields=sorted(set(missing_fields)),
                errors=row_errors,
            )
        )

    if auto_assign_splits:
        records, split_counts, split_strategy, split_disclosure = assign_dataset_splits(records)
    else:
        split_counts = {
            "tune": sum(1 for r in records if r.split == "tune"),
            "validation": sum(1 for r in records if r.split == "validation"),
        }
        split_strategy = "none"
        split_disclosure = "Automatic split assignment disabled."

    valid_count = sum(1 for r in records if r.valid)
    invalid_count = len(records) - valid_count
    execution_ready = len(records) > 0 and invalid_count == 0
    fingerprint = compute_dataset_fingerprint(profile=profile, rows=records)

    disclosure = (
        "Synthetic draft test cases generated for demonstration only — not real-world validation."
        if source_type == "synthetic_generated"
        else "User-supplied dataset snapshot validated locally; raw payload preserved verbatim."
    )

    return DatasetValidationResult(
        source_format=source_format,
        source_type=source_type,
        schema_version=profile.schema_version,
        raw_payload=raw_payload,
        total_rows=len(records),
        valid_rows=valid_count,
        invalid_rows=invalid_count,
        columns_detected=columns,
        execution_ready=execution_ready,
        dataset_fingerprint=fingerprint,
        split_counts=split_counts,
        split_strategy=split_strategy,
        split_disclosure=split_disclosure,
        rows=records,
        errors=all_errors,
        disclosure=disclosure,
    )
