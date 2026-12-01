"""Start one planner with public mission input and the existing shared controller."""

import argparse
import signal
from pathlib import Path

import rclpy
from controller import Live
from geometry_msgs.msg import Twist
from mission_pairs import load_pairs


def make_adapter(name, seed):
    if name == "sampling_full":
        return None
    if name in ("observed_astar", "astar_mppi"):
        from benchmark_planners import MapPlanner

        return MapPlanner(name, seed)
    if name == "cmu_observed":
        from benchmark_cmu import CMUAdapter

        return CMUAdapter()
    raise ValueError(name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mission", type=Path)
    p.add_argument("telemetry", type=Path)
    p.add_argument("--start-signal", type=Path, required=True)
    p.add_argument(
        "--planner",
        choices=("sampling_full", "observed_astar", "astar_mppi", "cmu_observed"),
        required=True,
    )
    p.add_argument("--seed", type=int, required=True)
    a = p.parse_args()
    mission = load_pairs(a.mission.read_text())
    adapter = make_adapter(a.planner, a.seed)
    from rclpy.signals import SignalHandlerOptions

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)

    def halt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, halt)
    signal.signal(signal.SIGTERM, halt)
    with a.telemetry.open("x", buffering=1) as writer:
        node = Live(mission, writer, a.start_signal, planner_adapter=adapter)
        try:
            rclpy.spin(node)
        except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
            pass
        finally:
            if rclpy.ok():
                node.pub.publish(Twist())
            node.motion_ingress.close()
            node.lane_worker.shutdown()
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()
