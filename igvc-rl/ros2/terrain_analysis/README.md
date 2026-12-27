# Terrain analysis (`terrain_analysis`)

Standalone C++ ground/obstacle terrain estimator adapted from CMU's `autonomous_exploration_development_environment`. See [`NOTICE.md`](NOTICE.md) for upstream attribution.

## Build and test (no ROS required)

```sh
igvc build terrain
igvc test terrain
```

Or directly:

```sh
cmake -S . -B build-portable -DCMAKE_BUILD_TYPE=Release
cmake --build build-portable -j
./build-portable/terrain_core_tests
```

## Build and run as a ROS 2 node

```sh
igvc build terrain-ros
igvc run terrain
```
