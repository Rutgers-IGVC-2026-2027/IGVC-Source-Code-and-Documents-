"""Regression tests for retained telemetry at the measured capture boundary."""

import unittest

from benchmark_score import latency_metrics


def tick(wall, compute_ms, *, state="control", publish_wall=None):
    diag = (
        dict(
            planner_total_ms=compute_ms,
            cmu_sensor_to_command_ms=compute_ms * 2,
            cmu_pose_to_path_response_ms=compute_ms * 3,
            cmu_state_to_command_age_ms=compute_ms * 4,
        )
        if state == "control"
        else {}
    )
    if publish_wall is not None:
        diag["publish_wall"] = publish_wall
    return dict(wall=wall, compute_ms=compute_ms, state=state, age={"pose": 0.01}, diag=diag)


class TestLatencyCapture(unittest.TestCase):
    def test_teardown_ticks_do_not_change_any_metric(self):
        accepted = [
            tick(1.0, 10.0, publish_wall=1.01),
            tick(1.15, 5.0, state="waiting", publish_wall=1.155),
            tick(1.49, 10.0, publish_wall=1.5),
        ]
        teardown = [
            tick(1.49, 500.0, publish_wall=1.51),
            tick(1.7, 1000.0, publish_wall=1.8),
        ]
        expected = latency_metrics(accepted, 1.5)
        self.assertEqual(expected["compute_ms"]["n"], 2)
        self.assertEqual(expected["held_command_s"]["n"], 3)
        self.assertEqual(latency_metrics(accepted + teardown, 1.5), expected)

    def test_legacy_tick_uses_estimated_publication_boundary(self):
        accepted = tick(1.25, 250.0)
        late = tick(1.375, 250.0)
        result = latency_metrics([accepted, late], 1.5)
        self.assertEqual(result["compute_ms"]["n"], 1)
        self.assertEqual(result["held_command_s"]["max"], 0.0)

    def test_first_control_after_capture_does_not_start_a_window(self):
        result = latency_metrics(
            [tick(1.49, 100.0, publish_wall=1.59), tick(1.495, 1.0, state="waiting")],
            1.5,
        )
        self.assertEqual(result["compute_ms"]["n"], 0)
        self.assertEqual(result["held_command_s"]["n"], 0)
