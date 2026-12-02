# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this package is

`smac_planner_node` is a standalone Hybrid-A* planner: it drives `nav2_smac_planner`'s templated
`AStarAlgorithm<NodeHybrid>` core directly, without the rest of the Nav2 stack (no `Costmap2DROS`,
no costmap layers, no lifecycle/planner-server machinery). It builds its own planning costmap from
either a traversability point cloud or a per-heading feasibility GridMap (`input_type`) and exposes
planning as a `ComputePathToPose` action server.

This package is the **Planning** module in the larger navstack workspace (`ws_goal`, see the
workspace-root `CLAUDE.md` and `docs/nav-architecture.md`). It consumes `local trav map` from the
Traversability module and `local goal` from the Goal Picker, and its output path feeds Control.

## Build & run

From the **workspace root** (`ws_goal`), not this package directory:

```bash
# nav2_smac_planner (sibling dir in this repo) carries local "Part 1" changes this node depends on
# (GridCollisionChecker / obstacle-heuristic plumbing accepting a raw Costmap2D*)
bash ./build.sh --packages-select nav2_smac_planner
bash ./build.sh --packages-select smac_planner_node

. /opt/ros/kilted/setup.sh && . install/setup.bash
ros2 launch smac_planner_node smac_planner_node.launch.py
# or directly:
ros2 run smac_planner_node smac_planner_node --ros-args \
  --params-file install/smac_planner_node/share/smac_planner_node/config/smac_planner_node.yaml
```

There is no test suite in this package beyond `ament_lint_auto`/`ament_lint_common` (`BUILD_TESTING`
in `CMakeLists.txt`).

## Architecture

Single-node C++ package (`src/smac_planner_node.cpp`), plus two standalone `rclpy` helper scripts
under `scripts/` that are installed but not required for the node itself:

- **`smac_planner_node`** (C++, `rclcpp`): the planner itself.
- **`scripts/rviz_goal_relay.py`**: relays RViz "2D Goal Pose" clicks into `ComputePathToPose` action
  goals against this node, republishing the result on `plan` for visualization. Dev/debug aid only.
- **`scripts/path_follower.py`**: a simple lookahead+PID path follower (`topic` or `action`/`FollowPath`
  input mode). Standalone Control-module stand-in for manual testing of this planner in isolation —
  not the production controller (per `docs/nav-architecture.md`, that's robot-specific: PID for
  Husky, MPC for Taros).

### Node structure (`smac_planner_node.cpp`)

1. **Costmap construction** (`buildCostmap`, `traversabilityCallback`): the subscribed
   `traversability` `PointCloud2` is treated as a regular XY grid with cell spacing == `resolution`.
   Only the *latest* cloud is kept (replaces `_costmap` under `_costmap_mutex` on every message). Each
   point's `traversability` field `t` maps to a cost: `t >= lethal_threshold` → `LETHAL_OBSTACLE`;
   otherwise linearly scaled into `[0, 252]`; non-finite/missing → `NO_INFORMATION`. The **global
   frame** is always taken from the latest cloud's `header.frame_id`. A debug `OccupancyGrid` is
   published on `costmap` (only if someone's subscribed), converted via the same byte-to-[-1,100]
   table `nav2_costmap_2d::Costmap2DPublisher` uses.

   The costmap is always dynamically sized to enclose the incoming cloud's XY extent (first pass
   over the cloud computes `min_x`/`max_x`/`min_y`/`max_y`). If `costmap_width` and `costmap_height`
   (metres) are both > 0, those bounds are additionally expanded (never shrunk) to also enclose a
   **minimum robot-centered rectangle**: a TF lookup of `robot_base_frame` in the cloud's frame finds
   the robot's current pose, the rectangle's center is offset from that pose by
   `costmap_center_x`/`costmap_center_y` (metres, in the robot's own frame, rotated into the global
   frame — e.g. positive `costmap_center_x` shifts the rectangle ahead of the robot), and the final
   bounds are the union of the cloud extent and this rectangle — so the costmap is never smaller than
   the configured rectangle but grows beyond it to fit a larger/wider cloud. If the TF lookup fails,
   that message is skipped (the previous costmap is kept).

   **`input_type: heading_gridmap`** (`headingMapCallback`/`buildHeadingMap`) instead takes
   `terrain_value_field_ros`'s `~/feasibility` `grid_map_msgs/GridMap`: layers
   `<heading_layer_prefix>NN` (heading bin h = yaw h·2π/N CCW from the map frame's +x), each cell
   0 = free, 0.5 = blocked only by map uncertainty (→ unknown, so `allow_unknown` governs it),
   1 = blocked. The producer already accounts for the whole robot body, so `robot_radius`/
   `lethal_threshold` don't apply. It fills a `HeadingMap` (`include/smac_planner_node/
   heading_collision_checker.hpp`, ROS-free) on the same grid as the costmap; the costmap is grown
   to the robot rectangle/margins in whole GridMap cells so the lattices stay aligned. The GridMap
   resolution must equal the `resolution` param (motion primitives are in cells, fixed at startup);
   mismatching maps are dropped with an error. The 2D `Costmap2D` is still built because A* sizes
   itself by it, the obstacle heuristic searches it and the smoother checks it — it must never be
   stricter than the heading map: lethal only if every heading is lethal, free if any is free,
   otherwise unknown, written as `MAX_NON_OBSTACLE_COST` when `allow_unknown` (the obstacle
   heuristic treats `NO_INFORMATION` as an obstacle, which would steer it around ground A* may
   drive through).

   `HeadingCollisionChecker` (subclass of `GridCollisionChecker`) answers `inCollision(x, y,
   angle_bin)` from the heading layer nearest the search bin (`heading_conservative: true` requires
   both neighbouring layers when the search bin lies between them); with no `HeadingMap` it is the
   stock center-cell check. Because the smoother only sees the permissive 2D costmap, a smoothed
   path is re-checked pose-by-pose at its own headings and replaced by the unsmoothed one if any
   pose fails. Keep `angle_quantization_bins` a multiple of the map's heading count (e.g. 64 for 32).

2. **Action server** (`ComputePathToPose`): `handleGoal` rejects if no costmap has been received yet.
   `handleAccepted` detaches planning onto its own thread; `execute` serializes actual planning via
   `_planning_mutex` (so only one plan runs at a time), snapshots the current costmap/frame, resolves
   start (TF lookup of `robot_base_frame`, or `goal->start` if `use_start`) and goal poses into the
   global frame via TF, then calls `createPlan`.

3. **`createPlan`** mirrors `nav2_smac_planner`'s `SmacPlannerHybrid::createPlan` as closely as
   sensible without a `Costmap2DROS`: points the `GridCollisionChecker`/`AStarAlgorithm` at the
   snapshotted costmap, converts start/goal to map coordinates (with `worldToMapContinuous`,
   falling back to `enforceBoundsWithinTolerance` clamping when `*_in_bounds_dist > 0`), runs
   `AStarAlgorithm::createPath`, converts the backtraced path to world coordinates, and optionally
   smooths with `nav2_smac_planner::Smoother` (params filled by hand since `SmootherParams::get()`
   requires a `LifecycleNode`, which this node is not).

Parameters (`declareAndGetParameters`) mirror `SmacPlannerHybrid`'s defaults/sanitization directly —
see `config/smac_planner_node.yaml` for the full list and check the corresponding `nav2_smac_planner`
plugin when in doubt about a parameter's meaning.

### Known limitations

With `input_type: pointcloud`, collision checking is center-cell, radius-based (`robot_radius`)
against the traversability costmap — there is no inflation layer. Traversability values are
expected to already encode proximity cost. With `heading_gridmap` the map is trinary, so there is no
graded cost: paths may run along the edge of the feasible region.

## Cross-package dependency

This package requires the sibling `nav2_smac_planner` package (in `../nav2_smac_planner`, vendored in this repo) to carry local
modifications letting `GridCollisionChecker` and the obstacle-heuristic path accept a raw
`nav2_costmap_2d::Costmap2D*` instead of requiring a full `Costmap2DROS`, and making
`GridCollisionChecker::inCollision(x, y, theta, traverse_unknown)` virtual (plus a virtual
destructor) so `HeadingCollisionChecker` can override it. If A* / collision-checker
call signatures here don't match upstream `nav2_smac_planner`, check that dependency first rather
than assuming this file is out of sync.
