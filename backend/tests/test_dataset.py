"""Unit tests for the 12-case synthetic urban waterlogging benchmark dataset."""

from __future__ import annotations

from app.services.dataset_service import load_benchmark_dataset


def test_dataset_has_12_balanced_cases_and_consistent_labels():
    meta, cases = load_benchmark_dataset()
    assert meta["case_count"] == 12
    assert meta["positive_count"] == 6
    assert meta["negative_count"] == 6
    assert len(cases) == 12

    ids = [c.case_id for c in cases]
    assert len(ids) == len(set(ids)), "Case IDs must be unique"

    for c in cases:
        if c.is_bottleneck:
            assert c.drainage_connected is True
            assert c.runoff_demand_m3_s is not None
            assert c.culvert_capacity_m3_s is not None
            assert c.blockage_ratio is not None
            eff_cap = c.culvert_capacity_m3_s * (1.0 - c.blockage_ratio)
            dcr = c.runoff_demand_m3_s / eff_cap
            assert dcr >= 1.0, f"Positive case {c.case_id} has DCR={dcr:.3f} < 1.0"
        else:
            if (
                c.runoff_demand_m3_s is not None
                and c.culvert_capacity_m3_s is not None
                and c.blockage_ratio is not None
                and c.drainage_connected is True
            ):
                eff_cap = c.culvert_capacity_m3_s * (1.0 - c.blockage_ratio)
                dcr = c.runoff_demand_m3_s / eff_cap
                assert dcr < 1.0, f"Negative case {c.case_id} unexpectedly overloaded (DCR={dcr:.3f})"
