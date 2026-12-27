"""Display the benchmark's existing per-attempt evidence without reranking it."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path


def seconds(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("expected seconds or null")
    if value < 0 or not math.isfinite(value):
        raise ValueError("invalid elapsed time")
    return value


def compare(path: Path) -> str:
    rows = json.loads(path.read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected a nonempty list of attempts")
    lines = [
        "Simulation seconds to full crossing. Stop = controller done. Rest = measured after crossing."
    ]
    if any(row.get("development_only") for row in rows if isinstance(row, dict)):
        lines.insert(0, "Development run. Do not rank planners.")
    if any(row.get("status") == "pending" for row in rows if isinstance(row, dict)):
        lines.insert(0, "Incomplete schedule. Missing attempts are marked pending.")
    seen: set[tuple[str, str]] = set()
    previous = None
    for row in sorted(rows, key=lambda r: (r["group"], r["case"], r["planner"])):
        group, case, planner, run = (row[k] for k in ("group", "case", "planner", "id"))
        if not all(
            isinstance(s, str) and s.isprintable() and s.strip()
            for s in (group, case, planner, run)
        ):
            raise ValueError("missing or invalid run identity")
        if (group, run) in seen:
            raise ValueError(f"duplicate attempt {run}")
        seen.add((group, run))
        if previous != (group, case):
            lines.extend(
                [
                    "",
                    f"{group} / {case}",
                    "Planner           Cross s  Clean  Stop  Rest  Execution    Attempt",
                ]
            )
            previous = (group, case)
        if row["status"] == "pending":
            lines.append(f"{planner:17} pending                                     {run}")
            continue
        cross = seconds(row["full_body_crossing_s"])
        rest = seconds(row["final_rest_elapsed_s"])
        clean = {"clean_finish": "yes", "not_clean": "no", "invalid_capture": "n/a"}[row["status"]]
        stop, execution = row["onboard_terminal_stop"], row["execution"]
        if clean == "yes" and cross is None:
            raise ValueError(f"{run} marked clean without a crossing")
        if type(stop) is not bool or execution not in (
            "completed",
            "timeout",
            "failed",
            "interrupted",
        ):
            raise ValueError(f"invalid execution for {run}")
        if stop != (execution == "completed"):
            raise ValueError(f"conflicting stop and execution for {run}")
        elapsed = "-" if cross is None else f"{cross:.2f}"
        rested = "-" if cross is None else "yes" if rest is not None and rest >= cross else "no"
        lines.append(
            f"{planner:17} {elapsed:>7}  {clean:5}  {'yes' if stop else 'no':4}  {rested:4}  {execution:11}  {run}"
        )
        if clean == "n/a":
            lines.append(f"  Invalid capture. {row.get('execution_reason', execution)}")
        if row.get("all_reaped") is False:
            lines.append("  Cleanup incomplete")
        for fault in json.loads(row["native_cmu_exit_faults"]):
            when = "after stop signal" if fault["after_stop"] else "during run"
            lines.append(f"  {fault['node']} exited {fault['code']} {when}")
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: igvc compare REPORT_DIRECTORY")
    try:
        print(compare(Path(sys.argv[1]) / "attempt-results.json"))
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        sys.exit(f"Cannot compare report: {exc}")
