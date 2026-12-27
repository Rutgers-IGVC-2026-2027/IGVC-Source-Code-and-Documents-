"""Frozen-suite coverage and matched schedule contracts."""

from collections import Counter

import pytest
from benchmark_suite import FAMILIES, PLANNERS, declared_cases, motif_truth, schedule


def test_declared_cases_cover_real_directions_and_nml():
    cases = declared_cases("diagnostic")
    assert len(cases) == 10
    assert len({c["seed"] for c in cases}) == 10
    for family in FAMILIES:
        rows = [c for c in cases if c["family"] == family]
        assert {c["direction"] for c in rows} == {0, 1}
        assert {c["nml_case"] for c in rows} == {"straight", "side-change"}
    assert sum(c["dashed"] for c in cases) == 1


def test_full_and_smoke_are_matched():
    cases = [dict(c, sha256=c["id"]) for c in declared_cases("diagnostic")]
    full = schedule(cases)
    smoke = schedule(cases, True)
    assert len(full) == 120 and len(smoke) == 12
    assert set(Counter(a["planner"] for a in full).values()) == {30}
    assert set(Counter(a["planner"] for a in smoke).values()) == {3}
    for selected in (full, smoke):
        groups = {}
        for a in selected:
            groups.setdefault((a["case"], a["repetition"]), []).append(a)
        for rows in groups.values():
            assert {a["planner"] for a in rows} == set(PLANNERS)
            for key in ("simulator_seed", "planner_seed", "case_sha256", "timeout_s"):
                assert len({a[key] for a in rows}) == 1


@pytest.mark.parametrize("spec", declared_cases("diagnostic"), ids=lambda s: s["id"])
def test_families_change_placed_geometry(spec):
    truth = motif_truth(spec)
    cert = truth["generation"]["certificate"]
    assert cert["certified_continuous_passage_m"] >= 1.524
    roles = Counter(h["placement_mode"] for h in truth["hazards"])
    family = spec["family"]
    if family == "open_straight":
        if spec["nml_case"] == "straight":
            assert set(roles) == {"unmarked_side_row"}
        assert not any(k.startswith("marked") for k in roles)
    elif family == "edge_pinch":
        assert roles["marked_edge_pinch"] == 6
    elif family == "multi_drum_chicane":
        assert roles["marked_multi_drum_chicane"] == 18
    elif family == "center_blockers":
        assert roles["marked_center_blocker"] == 6
    elif family == "unpainted_region":
        assert roles["unmarked_focus"] == 1
