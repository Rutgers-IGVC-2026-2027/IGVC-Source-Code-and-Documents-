"""Serial native Gazebo executor with ordinary public inputs and owned teardown."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def stop_processes(processes):
    for _, p, f in reversed(processes):
        try:
            os.killpg(p.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
    for _, p, f in reversed(processes):
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait(timeout=2)
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        f.close()


def run_attempt(
    fixture,
    attempt,
    output,
    domain,
    cmu_install=None,
    cmu_paths=None,
    unarmed=False,
    world_override=None,
):
    case = Path(fixture) / attempt["case"]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    control = output / "control"
    control.mkdir()
    # Only this public mission path reaches the controller command line.
    mission = case / "public/mission.json"
    env = dict(
        os.environ,
        ROS_DOMAIN_ID=str(domain),
        ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST",
        GZ_IP="127.0.0.1",
        GZ_PARTITION="lean-"
        + output.parent.parent.name
        + "-"
        + output.parent.name
        + "-"
        + output.name,
        ROS_LOG_DIR=str(output / "ros-logs"),
        MPLBACKEND="Agg",
        QT_QPA_PLATFORM="offscreen",
        EGL_PLATFORM="surfaceless",
        PYTHONDONTWRITEBYTECODE="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    for name in ("DISPLAY", "WAYLAND_DISPLAY", "ROS_STATIC_PEERS"):
        env.pop(name, None)
    processes = []
    begin = time.monotonic()
    deadline = begin + attempt["timeout_s"]
    status = "timeout"
    reason = "wall_deadline"
    armed = False
    finished_since = None

    def spawn(name, command):
        f = (output / (name + ".log")).open("w")
        p = subprocess.Popen(
            command,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            cwd=control if name == "controller" else output,
        )
        processes.append((name, p, f))
        return p

    def halt(*_):
        raise KeyboardInterrupt

    old = signal.signal(signal.SIGTERM, halt)
    try:
        spawn(
            "gazebo",
            [
                "gz",
                "sim",
                "-r",
                "-s",
                "--headless-rendering",
                "-v",
                "2",
                "--seed",
                str(attempt["simulator_seed"]),
                str(world_override or case / "worlds/active.sdf"),
            ],
        )
        spawn(
            "bridge",
            [
                "/opt/ros/jazzy/lib/ros_gz_bridge/parameter_bridge",
                "--ros-args",
                "-p",
                "config_file:=" + str(case / "worlds/bridge.yaml"),
            ],
        )
        spawn(
            "capture", [sys.executable, str(HERE / "benchmark_capture.py"), str(output / "capture")]
        )
        if attempt["planner"] == "cmu_observed":
            if cmu_install is None or cmu_paths is None:
                raise ValueError("genuine CMU install and path assets required")
            # The normal ROS overlay is sourced by the caller; this launch contains only terrainAnalysis and localPlanner.
            spawn(
                "cmu",
                [
                    "ros2",
                    "launch",
                    str(HERE / "cmu_benchmark/cmu.launch.py"),
                    "path_folder:=" + str(cmu_paths),
                    # ASSUMPTION (robot.pilot.sdf surrogate): use a 0.92 by 0.74 m body and a 1.0 m CMU obstacle-height ceiling.
                    "vehicle_length:=0.92",
                    "vehicle_width:=0.74",
                    "vehicle_height:=1.0",
                    # ASSUMPTION (shared contract at 9c07efe): request 1.2 m/s without a CMU-only rejection cap.
                    "speed:=1.2",
                    "use_sim_time:=true",
                ],
            )
        spawn(
            "controller",
            [
                sys.executable,
                str(HERE / "benchmark_control.py"),
                str(mission),
                str(control / "telemetry.jsonl"),
                "--start-signal",
                str(control / "GO"),
                "--planner",
                attempt["planner"],
                "--seed",
                str(attempt["planner_seed"]),
            ],
        )

        def last_row():
            p = control / "telemetry.jsonl"
            if not p.exists():
                return None
            with p.open("rb") as f:
                f.seek(max(0, p.stat().st_size - 200000))
                lines = f.read().splitlines()
            for line in reversed(lines):
                try:
                    return json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    pass

        while time.monotonic() < deadline:
            exited = [name for name, p, _ in processes if p.poll() is not None]
            if exited:
                status = "failed"
                reason = "child_exit:" + ",".join(exited)
                break
            row = last_row()
            if (
                not unarmed
                and not armed
                and row
                and row["state"] == "disarmed"
                and row["diag"].get("paint_registration", {}).get("hold_reason") is None
            ):
                (output / "start.json").write_text(
                    json.dumps(dict(wall=time.monotonic(), clock=row["clock"]))
                )
                (control / "GO").write_text("go")
                armed = True
            if armed and row:
                # ASSUMPTION (numeric zero): use 1e-9 only to compare published zero commands.
                finished = (
                    bool(row["diag"].get("finished"))
                    and abs(row["v"]) < 1e-9
                    and abs(row["w"]) < 1e-9
                )
                if finished:
                    finished_since = row["clock"] if finished_since is None else finished_since
                    # ASSUMPTION (onboard stop capture): retain two simulation seconds of zero command.
                    if row["clock"] - finished_since >= 2.0:
                        (output / "onboard-finish.json").write_text(json.dumps(row, indent=2))
                        status = "completed"
                        reason = "onboard_finished_at_rest"
                        break
                else:
                    finished_since = None
                if row["clock"] is not None and row["diag"].get("finish_tracker", {}).get(
                    "invalidated"
                ):
                    # Diagnostic invalidation is retained; the same controller stop behavior remains active.
                    pass
            time.sleep(0.20)
    except KeyboardInterrupt:
        status = "interrupted"
        reason = "signal"
    except Exception as error:
        status = "failed"
        reason = f"{type(error).__name__}: {error}"
    finally:
        end = time.monotonic()
        stop_processes(processes)
        signal.signal(signal.SIGTERM, old)
        receipt = dict(
            attempt=attempt,
            status=status,
            reason=reason,
            start_wall=begin,
            end_wall=end,
            elapsed_wall_s=end - begin,
            armed=armed,
            domain=domain,
            partition=env["GZ_PARTITION"],
            children={name: p.returncode for name, p, _ in processes},
            all_reaped=all(p.poll() is not None for _, p, _ in processes),
        )
        (output / "execution.json").write_text(json.dumps(receipt, indent=2) + "\n")
    from benchmark_score import score

    result = score(output, case / "course/truth.json")
    (output / "score.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--manifest", default="smoke-manifest.json")
    p.add_argument("--domain", type=int, required=True)
    p.add_argument("--cmu-install", type=Path)
    p.add_argument("--cmu-paths", type=Path)
    p.add_argument("--unarmed", action="store_true")
    p.add_argument("--world-override", type=Path)
    p.add_argument("--baseline-repeats", action="store_true")
    p.add_argument("--attempt", help="Run one scheduled ID for development verification")
    p.add_argument("--development-seconds", type=float)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    from benchmark_suite import verify

    verify(a.fixture)
    manifest = json.loads((a.fixture / a.manifest).read_text())
    attempts = manifest["attempts"]
    if a.baseline_repeats:
        base = next(x for x in attempts if x["planner"] == "sampling_full")
        attempts = [
            dict(
                base,
                id=f"baseline-repeat-{i + 1}",
                repetition=i,
                simulator_seed=base["simulator_seed"],
                planner_seed=base["planner_seed"],
            )
            for i in range(3)
        ]
    if a.attempt:
        attempts = [x for x in attempts if x["id"] == a.attempt]
    # TEMP (development only): short runs never overwrite or count as the frozen scored schedule.
    if a.development_seconds is not None:
        attempts = [
            dict(x, timeout_s=a.development_seconds, development_only=True) for x in attempts
        ]
    (a.output / "schedule.json").write_text(
        json.dumps(dict(fixture_sha256=manifest["fixture_sha256"], attempts=attempts), indent=2)
        + "\n"
    )
    rows = []
    for attempt in attempts:
        result = run_attempt(
            a.fixture,
            attempt,
            a.output / attempt["id"],
            a.domain,
            a.cmu_install,
            a.cmu_paths,
            a.unarmed,
            a.world_override,
        )
        rows.append(dict(attempt=attempt, result=result))
        (a.output / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
        print(
            json.dumps(dict(id=attempt["id"], planner=attempt["planner"], status=result["status"])),
            flush=True,
        )


if __name__ == "__main__":
    main()
