# Gazebo course and robot simulation (`igvc_blender_course`)

Despite the original name, this package holds the Gazebo worlds, robot sim launch, A* controller, C++ obstacle detector, white-line detector, and RViz config.

## Build and run

From `igvc-rl/` (or via the `igvc` helper):

```sh
igvc build sim          # colcon build --base-paths sim/gazebo/igvc_blender_course
igvc run sim            # Gazebo robot sim (default seed-6200 course)
igvc run rviz           # Combined RViz navigation view
igvc run astar          # Saved-map A* controller in sim
igvc run course         # Empty course world only
igvc run obstacles      # Course with obstacles
igvc run pov            # Camera-only preview cart
```

To show the 3D LiDAR in RViz, pass `rviz:=true` to `robot_sim.launch.py`.
