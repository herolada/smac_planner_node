# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build

From workspace root (`/home/herolada/workspaces/ws_goal`):

```bash
# Build this package only
bash ./build.sh --packages-select nav2_smac_planner

# Build with tests
bash ./build.sh --packages-select nav2_smac_planner --cmake-args -DBUILD_TESTING=ON
```

Source before running tests:
```bash
. /opt/ros/kilted/setup.sh && . install/setup.bash
```

## Running tests

After building with `BUILD_TESTING=ON`, run individual test executables from the build directory:

```bash
cd build/nav2_smac_planner
./test_a_star
./test_smac_hybrid
./test_smac_2d
./test_smac_lattice
./test_smoother
./test_nodehybrid
./test_node2d
./test_nodelattice
./test_nodebasic
./test_collision_checker
./test_costmap_downsampler
./test_utils
./test_goal_manager
```

Or via colcon:
```bash
colcon test --packages-select nav2_smac_planner
colcon test-result --verbose
```

## Architecture

The planner is built around a **templated A\* core** (`AStarAlgorithm<NodeT>` in `a_star.hpp`) that is decoupled from ROS and from any specific robot model. The node template (`NodeT`) encapsulates all motion-model-specific logic: heuristics, travel costs, and neighbor generation.

### Three planner plugins

| Plugin class | Node type | Use case |
|---|---|---|
| `SmacPlannerHybrid` | `NodeHybrid` | Ackermann/car-like, Dubin/Reeds-Shepp |
| `SmacPlanner2D` | `Node2D` | Circular diff-drive / omni, grid A* |
| `SmacPlannerLattice` | `NodeLattice` | Arbitrary shapes, custom motion primitives |

Each plugin lives in its own shared library (`nav2_smac_planner`, `nav2_smac_planner_2d`, `nav2_smac_planner_lattice`). All three share a common library (`nav2_smac_planner_common`) that contains the templated A\*, all node types, and the supporting components below.

### Supporting components (all ROS-free, independently testable)

- **`AStarAlgorithm<NodeT>`** (`a_star.hpp/cpp`) — template A\* search; uses `robin_hood` hash map for the graph.
- **`GoalManager<NodeT>`** (`goal_manager.hpp`) — manages single/multi-goal state, tolerance checks, closest-node tracking.
- **`AnalyticExpansion<NodeT>`** (`analytic_expansion.hpp/cpp`) — OMPL-based analytic (closed-form) expansion towards the goal to accelerate final approach.
- **`CollisionChecker`** (`collision_checker.hpp/cpp`) — SE2 footprint collision checking against a costmap.
- **`CostmapDownsampler`** (`costmap_downsampler.hpp/cpp`) — reduces costmap resolution before search (N² speedup for large maps).
- **`Smoother`** (`smoother.hpp/cpp`) — gradient-descent path smoother applied post-search.
- **`SearchInfo`** (`types.hpp`) — struct holding all penalty/tuning parameters passed into the search.

### Motion primitives for Lattice planner

`lattice_primitives/` contains Python tooling to generate control sets (motion primitive JSON files). Pre-generated sets for 5 cm resolution at 0.5 m and 1 m turning radius are in `lattice_primitives/sample_primitives/`. The lattice planner loads these at runtime via `ament_index`.

### Key design constraints

- The A\* and node templates are **not** ROS-dependent; ROS is only touched in the three plugin classes (`smac_planner_hybrid.cpp`, `smac_planner_2d.cpp`, `smac_planner_lattice.cpp`).
- `NodeHybrid` and `NodeLattice` both use the same `AnalyticExpansion` and obstacle heuristic infrastructure — changes there affect both planners.
- The `GoalManager` supports multi-goal (goal tolerances): the A\* terminates when *any* goal in the tolerance set is reached, then backtracks to the closest valid pose.
- Compiled with `-O3`; avoid debug builds for performance-sensitive benchmarking.
