# Lean four-planner benchmark

## Master benchmark course decision — November 30, 2026

Joseph requested unbroken lane boundaries as the default. Include one extra stress-test course inside the master benchmark, with dashed boundaries along its entire marked route. Keep the designated unpainted GPS section unpainted. Pair the variants with the same course geometry, obstacles, mission, seeds, and controller settings so that paint continuity is the tested variable. The 2027 AutoNav rules, §II.2, allow continuous or dashed white boundaries; the dash pattern remains a test assumption. This records the master benchmark course-set decision; the extra course has not been generated or scored. Preserve the original frozen cases and results; `unpainted_region-1` currently enables its older one-sided dash pattern.

## Current evidence scope — November 28, 2026

The native smoke execution is complete; controller qualification is not. Sampling and corrected CMU each crossed cleanly in 2/3 cases; observed A* and A*/MPPI crossed in 0/3. All 15 accepted attempts timed out without an onboard terminal stop. The 120-attempt manifest was frozen but not executed. A clean crossing is not finish-and-stop, and these results do not establish an algorithm winner.

Follow-up trace review found current-position goals at the chicane start and sustained empty A* routes near the open ramp and at the first unpainted waypoint transition. MPPI requires an A* route and is skipped when none exists. The no-path error reason and grid snapshot were not retained, so the deeper map rejection cause remains unresolved. Qualify adapters and an observable finish contract on development worlds before a new comparative sweep.

## Runner

Use `benchmark_executor.py` for the frozen smoke schedule. Use `--baseline-repeats` for three identical baseline inputs. The executor runs each attempt serially. Each attempt starts a new Gazebo server, normal ROS-Gazebo bridge, evaluator capture, and controller. The CMU case also starts native terrain analysis and local planning. The controller owns the only velocity publisher.

Build the existing `lane_score.cpp` kernel at the execution destination. Source ROS Jazzy. For CMU, fetch the files pinned in `cmu_benchmark/SOURCE.json`, apply the adjacent patch, build with colcon, and source that overlay. The runtime also needs the dependencies in the project configuration. This includes Shapely for the composite-footprint evaluator. Keep generated kernels and workspaces out of Git.

```bash
export MPLBACKEND=Agg QT_QPA_PLATFORM=offscreen EGL_PLATFORM=surfaceless
unset DISPLAY WAYLAND_DISPLAY
export PYTHONPATH="$PWD/src:$PWD/observed_ground_history/experiment:${PYTHONPATH:-}"
c++ -O3 -std=c++17 -fPIC -ffp-contract=off -shared \
  observed_ground_history/experiment/lane_score.cpp \
  -o observed_ground_history/experiment/lane_score.so
python3 observed_ground_history/experiment/benchmark_executor.py \
  --fixture "$FIXTURE" --output "$RESULTS/baseline-repeats" --domain "$DOMAIN" \
  --baseline-repeats --cmu-install "$CMU_INSTALL" --cmu-paths "$CMU_PATHS"
python3 observed_ground_history/experiment/benchmark_executor.py \
  --fixture "$FIXTURE" --output "$RESULTS/smoke" --domain "$DOMAIN" \
  --cmu-install "$CMU_INSTALL" --cmu-paths "$CMU_PATHS"
```

On iLab, put these commands inside one finite Slurm allocation and an outer wall timeout. Use one ROS domain and Gazebo partition for each serial trial. No domain bridge is required. Use the existing headless container and GPU rendering configuration. The executor enforces each manifest wall deadline and tears down its owned process groups. A process exit during motion is a runtime failure. Native child faults remain in `cmu.log`; the report extracts them separately from the launch parent exit. Reaping all owned processes does not imply a graceful native exit.

The sampling branch is unchanged from `9c07efe`. The other adapters share the same onboard perception, localization, mission progression, paint registration, and terminal stop. A* and MPPI share the same observed map and route selection. CMU receives registered observed clouds, observed odometry, observed paint, and a public local goal. Its path uses the observed pose at its own timestamp. All planners use the existing surrogate body speed and yaw clips. These values do not establish hardware calibration.

The planner command line receives only the public mission. It receives no truth file or world path. Planner subscriptions exclude truth topics. Unit tests spy on actual controller initialization and reject a deliberately forbidden request. This is an ordinary code contract. The program does not claim an operating-system security boundary. The evaluator alone reads truth for scoring and plotting.

`benchmark_score.py` separates physical crossings and final rest, rule outcomes, and diagnostics. Route coverage and wrong-way counts do not gate a clean finish. Native unexpected contacts, boundary/hazard violations, GPS sequence, speed requirements, ramp evidence, and full-body completion remain scored. The composite footprint comes from the pilot SDF collision shapes. The scorer keeps the raw legacy center-based metrics under `course`; its new rule outcomes use the full-body finish interval. Rest thresholds are diagnostic assumptions. Final planar rest is independent of finish crossing and location. It describes the final low-motion segment through capture end. It does not turn a no-path stop into an onboard mission finish.

Latency statistics use the full active capture, including commands after a physical finish. Control compute includes representation conversion and Python path following. CMU native planning runs asynchronously. Its observed-state-to-path response and sensor-to-command age are reported separately. The CMU age starts from the observed state associated with the native path. Internal retained terrain cells can be older; their exact age and native CPU use are not instrumented. Do not use Python compute alone to rank CMU compute cost. Published-command hold includes waiting-state zero publications and the final interval before execution stops. The report recalculates this metric from retained telemetry. It preserves the native score files and writes the original and corrected values to `evaluator-corrections.json` (also retained as `latency-corrections.json`). Wall deadlines and simulation-time competition outcomes are separate fields.

The raw camera MP4 stores native frames at nominal 30 fps. Its adjacent CSV retains every captured simulation stamp. Export with the report command to obtain frame-preserving VFR videos. The command below is a generic fresh-run example; it does not reconstruct the historical accepted M4 selection by itself. FFmpeg and FFprobe are report dependencies. Decoded PNG intermediates remain in the selected output directory; choose sufficient temporary storage. After verifying final exports, preserve source camera files, stamps and inventories and clean disposable frames through the workspace retention policy. For the historical November 28 set, use `lean-m4/accepted-native/SELECTION.json` and `lean-m4/accepted-report/` under the task evidence root: three uniformly corrected CMU reruns replace the original invalid-calibration slots. The original slots remain diagnostic evidence.

```bash
python3 observed_ground_history/experiment/benchmark_report.py \
  "$RESULTS" "$FIXTURE" "$REPORT" "$VISUALS" --revision "$REVISION" --videos
```

The smoke trajectory plot ends each trace at full-body crossing or capture end. The repeatability plot retains the full armed capture, including motion after finish. Both repeatability windows appear in the JSON report. These plots use evaluator truth after the run. They are measurement plots, not native simulator footage. The camera videos are native simulator footage. Identical seeds freeze inputs; they do not guarantee identical asynchronous sensor delivery, process scheduling, or contact integration. Inspect the three measured repeats before a repeatability claim.

The frozen 2027 smoke worlds set `transverse_finish_paint=false` and serialize no finish-stripe visual. The retained onboard finish tracker requires a visual stripe. A clean evaluator crossing can therefore coexist with no onboard terminal stop and a wall timeout. Do not add a truth-based stop or change the sampling baseline to hide this mismatch. An observable finish cue needs a separate design decision.
