"""Compare obstacle changes on identical pavement. No ROS or controller required."""

import pytest
from benchmark_suite import declared_cases, motif_truth, schedule


def test_obstacle_trials_hold_the_course_fixed():
    primary, patterns, scatter = (
        declared_cases(suite, 600) for suite in ("primary", "patterns", "scatter")
    )
    assert primary == declared_cases("primary", 900)
    assert patterns != declared_cases("patterns", 900)
    for specs in zip(primary, patterns, scatter, strict=True):
        worlds = [motif_truth(spec) for spec in specs]
        for world in worlds:
            assert world["generation"]["certificate"]["certified_continuous_passage_m"] >= 1.524
            for key in ("centerline", "ramp", "targets", "lane_width_profile_m"):
                assert world[key] == worlds[0][key]
        assert worlds[0]["hazards"] != worlds[1]["hazards"]
        assert worlds[2]["hazards"] != worlds[1]["hazards"]
        assert worlds[2] == motif_truth(specs[2])
    for cases in (primary, patterns, scatter):
        attempts = schedule([dict(c, sha256=c["id"]) for c in cases], smoke=True)
        assert {a["case"] for a in attempts} == {c["id"] for c in cases}


def test_scatter_breaks_alternation_and_includes_center():
    sides = set()
    for seed in range(10):
        world = motif_truth(declared_cases("scatter", seed)[0])
        marked = [h for h in world["hazards"] if h["placement_mode"] == "scatter"]
        sides.add(tuple((h["lateral_m"] > 0) - (h["lateral_m"] < 0) for h in marked))
    assert any(0 in s for s in sides)
    assert any(any(a == b != 0 for a, b in zip(s, s[1:], strict=False)) for s in sides)
    with pytest.raises(ValueError):
        declared_cases("typo", 1)


def test_executor_rejects_unverified_manifest_or_empty_selection(monkeypatch, tmp_path):
    import sys

    import benchmark_executor
    import benchmark_suite

    monkeypatch.setattr(benchmark_suite, "verify", lambda _: {})
    (tmp_path / "smoke-manifest.json").write_text(
        '{"attempts":[{"id":"one","planner":"cmu_observed"}],"fixture_sha256":"test"}'
    )
    for index, flags in enumerate((["--manifest", "other.json"], ["--attempt", "typo"], [])):
        args = [
            "runner",
            "--fixture",
            str(tmp_path),
            "--domain",
            "17",
            "--output",
            str(tmp_path / str(index)),
            *flags,
        ]
        monkeypatch.setattr(sys, "argv", args)
        with pytest.raises(SystemExit) as error:
            benchmark_executor.main()
        assert error.value.code == 2
        assert not (tmp_path / str(index)).exists()


def test_interrupt_stops_the_schedule(monkeypatch, tmp_path):
    import json
    import sys

    import benchmark_executor
    import benchmark_suite

    monkeypatch.setattr(benchmark_suite, "verify", lambda _: {})
    attempts = [{"id": str(i), "planner": "sampling_full"} for i in range(2)]
    (tmp_path / "smoke-manifest.json").write_text(
        json.dumps(dict(attempts=attempts, fixture_sha256="test"))
    )
    started = []

    def interrupt(fixture, attempt, directory, *args):
        started.append(attempt["id"])
        directory.mkdir()
        (directory / "execution.json").write_text('{"status":"interrupted"}')
        return {"status": "invalid_capture"}

    monkeypatch.setattr(benchmark_executor, "run_attempt", interrupt)
    monkeypatch.setattr(
        sys,
        "argv",
        ["runner", "--domain", "17", "--fixture", str(tmp_path), "--output", str(tmp_path / "out")],
    )
    with pytest.raises(SystemExit) as error:
        benchmark_executor.main()
    assert error.value.code == 130
    assert started == ["0"]
