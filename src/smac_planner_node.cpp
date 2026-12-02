// Copyright (c) 2026 Adam Herold
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Standalone Hybrid-A* planner node.
//
// This node drives nav2_smac_planner's templated A* (AStarAlgorithm<NodeHybrid>)
// directly, without the rest of the Nav2 stack (no Costmap2DROS, no lifecycle
// manager, no planner server). It builds its planning costmap either from a
// traversability PointCloud2 or from a per-heading feasibility GridMap
// (input_type), and exposes planning through a ComputePathToPose action server
// (geometry_msgs/PoseStamped goal in, nav_msgs/Path out).
//
// The planner-specific logic mirrors nav2_smac_planner/src/smac_planner_hybrid.cpp
// as closely as makes sense for a costmap-stack-free node.

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "rclcpp_action/rclcpp_action.hpp"

#include "geometry_msgs/msg/pose_stamped.hpp"
#include "grid_map_msgs/msg/grid_map.hpp"
#include "grid_map_ros/GridMapRosConverter.hpp"
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "nav_msgs/msg/path.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "sensor_msgs/point_cloud2_iterator.hpp"
#include "nav2_msgs/action/compute_path_to_pose.hpp"

#include "nav2_costmap_2d/costmap_2d.hpp"
#include "nav2_costmap_2d/cost_values.hpp"

#include "tf2/utils.hpp"
#include "tf2_ros/buffer.h"
#include "tf2_ros/transform_listener.h"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"

#include "nav2_smac_planner/a_star.hpp"
#include "nav2_smac_planner/collision_checker.hpp"
#include "nav2_smac_planner/node_hybrid.hpp"
#include "nav2_smac_planner/smoother.hpp"
#include "nav2_smac_planner/constants.hpp"
#include "nav2_smac_planner/types.hpp"
#include "nav2_smac_planner/utils.hpp"
#include "nav2_core/planner_exceptions.hpp"

#include "smac_planner_node/heading_collision_checker.hpp"

namespace smac_planner_node
{

using namespace std::chrono_literals;  // NOLINT
using ComputePathToPose = nav2_msgs::action::ComputePathToPose;
using GoalHandle = rclcpp_action::ServerGoalHandle<ComputePathToPose>;

/**
 * @class SmacPlannerNode
 * @brief Standalone Hybrid-A* planner: traversability PointCloud2 -> costmap ->
 *        AStarAlgorithm<NodeHybrid> -> Path, served over a ComputePathToPose action.
 */
class SmacPlannerNode : public rclcpp::Node
{
public:
  explicit SmacPlannerNode(const rclcpp::NodeOptions & options)
  : rclcpp::Node("smac_planner_node", options)
  {
    declareAndGetParameters();
    initializePlanner();

    _tf_buffer = std::make_shared<tf2_ros::Buffer>(this->get_clock());
    _tf_listener = std::make_shared<tf2_ros::TransformListener>(*_tf_buffer);

    if (_heading_input) {
      // The feasibility GridMap is large (MBs) and published reliably by terrain_value_field;
      // a depth-1 reliable subscription keeps only the latest.
      _heading_map_sub = this->create_subscription<grid_map_msgs::msg::GridMap>(
        _traversability_topic, rclcpp::QoS(1),
        std::bind(&SmacPlannerNode::headingMapCallback, this, std::placeholders::_1));
    } else {
      _traversability_sub = this->create_subscription<sensor_msgs::msg::PointCloud2>(
        _traversability_topic, rclcpp::SensorDataQoS(),
        std::bind(&SmacPlannerNode::traversabilityCallback, this, std::placeholders::_1));
    }

    _plan_publisher = this->create_publisher<nav_msgs::msg::Path>("~/plan", 1);
    _unsmoothed_plan_publisher = this->create_publisher<nav_msgs::msg::Path>("~/plan_unsmoothed", 1);
    _costmap_publisher = this->create_publisher<nav_msgs::msg::OccupancyGrid>(
      "~/costmap", rclcpp::QoS(1).transient_local());
    _planning_start_publisher = this->create_publisher<geometry_msgs::msg::PoseStamped>(
      "~/planning_start", rclcpp::QoS(1).transient_local());
    _planning_goal_publisher = this->create_publisher<geometry_msgs::msg::PoseStamped>(
      "~/planning_goal", rclcpp::QoS(1).transient_local());

    _action_server = rclcpp_action::create_server<ComputePathToPose>(
      this, _action_name,
      std::bind(&SmacPlannerNode::handleGoal, this, std::placeholders::_1, std::placeholders::_2),
      std::bind(&SmacPlannerNode::handleCancel, this, std::placeholders::_1),
      std::bind(&SmacPlannerNode::handleAccepted, this, std::placeholders::_1));

    RCLCPP_INFO(
      get_logger(),
      "smac_planner_node ready. Listening for %s on '%s', serving ComputePathToPose on '%s'.",
      _heading_input ? "a per-heading feasibility GridMap" : "a traversability PointCloud2",
      _traversability_topic.c_str(), _action_name.c_str());
  }

  ~SmacPlannerNode() override
  {
    nav2_smac_planner::NodeHybrid::destroyStaticAssets();
  }

private:
  // ----------------------------------------------------------------------- //
  // Setup
  // ----------------------------------------------------------------------- //
  void declareAndGetParameters()
  {
    // Topics / interfaces / frames
    _traversability_topic =
      declare_parameter<std::string>("traversability_topic", "traversability");
    _action_name = declare_parameter<std::string>("action_name", "compute_path_to_pose");
    _robot_base_frame = declare_parameter<std::string>("robot_base_frame", "base_link");
    _transform_tolerance = declare_parameter<double>("transform_tolerance", 0.1);

    // What traversability_topic carries:
    //  - "pointcloud": a PointCloud2 with a scalar traversability field (see below);
    //  - "heading_gridmap": a grid_map_msgs/GridMap with one trinary layer per heading
    //    (terrain_value_field's ~/feasibility: 0 free, 0.5 blocked only by uncertainty -> unknown,
    //    1 blocked), layers <heading_layer_prefix>00 .. NN, heading bin h = yaw h * 2pi / N.
    const std::string input_type = declare_parameter<std::string>("input_type", "pointcloud");
    if (input_type == "heading_gridmap") {
      _heading_input = true;
    } else {
      if (input_type != "pointcloud") {
        RCLCPP_WARN(
          get_logger(), "Unknown input_type '%s' (pointcloud, heading_gridmap); using pointcloud.",
          input_type.c_str());
      }
      _heading_input = false;
    }
    _heading_layer_prefix = declare_parameter<std::string>("heading_layer_prefix", "heading_");
    // A search heading between two map headings: false = the nearest one decides (ties go
    // counter-clockwise); true = both must allow the pose.
    _heading_conservative = declare_parameter<bool>("heading_conservative", false);

    // Costmap construction from the traversability point cloud
    _traversability_field =
      declare_parameter<std::string>("traversability_field", "traversability");
    _costmap_resolution = declare_parameter<double>("resolution", 0.1);
    _lethal_threshold = declare_parameter<double>("lethal_threshold", 0.65);

    // Minimum robot-centered costmap rectangle. The costmap is always dynamically sized
    // to enclose the incoming cloud's XY extent, but if costmap_width/height are both > 0
    // the bounds are expanded (never shrunk) to also enclose this rectangle, so the
    // costmap never gets smaller than it even if the cloud is sparse/narrow.
    _costmap_width = declare_parameter<double>("costmap_width", 0.0);
    _costmap_height = declare_parameter<double>("costmap_height", 0.0);
    _costmap_center_x = declare_parameter<double>("costmap_center_x", 0.0);
    _costmap_center_y = declare_parameter<double>("costmap_center_y", 0.0);

    // Extra margin (metres) added on every side after the above bounds are computed, so
    // the outermost cloud points/minimum rectangle aren't flush with the costmap edge.
    _costmap_margin_x = declare_parameter<double>("costmap_margin_x", 0.0);
    _costmap_margin_y = declare_parameter<double>("costmap_margin_y", 0.0);

    // Maximum XY distance (metres) from the robot for a cloud point to be included in the
    // costmap at all; farther points are dropped before bounds/cost computation. <= 0 disables
    // this filter (all finite points are considered, as before).
    _trav_max_dist = declare_parameter<double>("trav_max_dist", 0.0);

    // How far (metres) a start/goal pose outside the costmap may be from the
    // nearest in-bounds cell and still be accepted (clamped to that cell).
    _start_in_bounds_dist = declare_parameter<double>("start_in_bounds_dist", 0.0);
    _goal_in_bounds_dist = declare_parameter<double>("goal_in_bounds_dist", 0.0);

    // Collision checking (circular robot)
    _robot_radius = declare_parameter<double>("robot_radius", 0.3);

    // General planner params (mirror SmacPlannerHybrid defaults)
    int angle_quantizations = declare_parameter<int>("angle_quantization_bins", 72);
    _angle_bin_size = 2.0 * M_PI / angle_quantizations;
    _angle_quantizations = static_cast<unsigned int>(angle_quantizations);

    _tolerance = static_cast<float>(declare_parameter<double>("tolerance", 0.25));
    _allow_unknown = declare_parameter<bool>("allow_unknown", true);
    _max_iterations = declare_parameter<int>("max_iterations", 1000000);
    _max_on_approach_iterations = declare_parameter<int>("max_on_approach_iterations", 1000);
    _terminal_checking_interval = declare_parameter<int>("terminal_checking_interval", 5000);
    _smooth_path = declare_parameter<bool>("smooth_path", true);

    _minimum_turning_radius_global_coords =
      declare_parameter<double>("minimum_turning_radius", 0.4);
    _search_info.allow_primitive_interpolation =
      declare_parameter<bool>("allow_primitive_interpolation", false);
    _search_info.cache_obstacle_heuristic =
      declare_parameter<bool>("cache_obstacle_heuristic", false);
    _search_info.reverse_penalty =
      static_cast<float>(declare_parameter<double>("reverse_penalty", 2.0));
    _search_info.change_penalty =
      static_cast<float>(declare_parameter<double>("change_penalty", 0.0));
    _search_info.non_straight_penalty =
      static_cast<float>(declare_parameter<double>("non_straight_penalty", 1.2));
    _search_info.cost_penalty =
      static_cast<float>(declare_parameter<double>("cost_penalty", 2.0));
    _search_info.retrospective_penalty =
      static_cast<float>(declare_parameter<double>("retrospective_penalty", 0.015));
    _search_info.analytic_expansion_ratio =
      static_cast<float>(declare_parameter<double>("analytic_expansion_ratio", 3.5));
    _search_info.analytic_expansion_max_cost =
      static_cast<float>(declare_parameter<double>("analytic_expansion_max_cost", 200.0));
    _search_info.analytic_expansion_max_cost_override =
      declare_parameter<bool>("analytic_expansion_max_cost_override", false);
    _search_info.use_quadratic_cost_penalty =
      declare_parameter<bool>("use_quadratic_cost_penalty", false);
    _search_info.downsample_obstacle_heuristic =
      declare_parameter<bool>("downsample_obstacle_heuristic", true);

    double analytic_expansion_max_length_m =
      declare_parameter<double>("analytic_expansion_max_length", 3.0);
    _search_info.analytic_expansion_max_length =
      analytic_expansion_max_length_m / _costmap_resolution;

    _max_planning_time = declare_parameter<double>("max_planning_time", 5.0);
    _lookup_table_size = declare_parameter<double>("lookup_table_size", 20.0);

    _motion_model_for_search =
      declare_parameter<std::string>("motion_model_for_search", "DUBIN");
    _motion_model = nav2_smac_planner::fromString(_motion_model_for_search);
    if (_motion_model == nav2_smac_planner::MotionModel::UNKNOWN) {
      RCLCPP_WARN(
        get_logger(),
        "Unable to get MotionModel search type. Given '%s', "
        "valid options are MOORE, VON_NEUMANN, DUBIN, REEDS_SHEPP, STATE_LATTICE. "
        "Defaulting to DUBIN.",
        _motion_model_for_search.c_str());
      _motion_model = nav2_smac_planner::MotionModel::DUBIN;
    }

    std::string goal_heading_type =
      declare_parameter<std::string>("goal_heading_mode", "DEFAULT");
    _goal_heading_mode = nav2_smac_planner::fromStringToGH(goal_heading_type);
    if (_goal_heading_mode == nav2_smac_planner::GoalHeadingMode::UNKNOWN) {
      RCLCPP_WARN(
        get_logger(),
        "Unable to get GoalHeadingMode. Given '%s', valid options are DEFAULT, "
        "BIDIRECTIONAL, ALL_DIRECTION. Defaulting to DEFAULT.",
        goal_heading_type.c_str());
      _goal_heading_mode = nav2_smac_planner::GoalHeadingMode::DEFAULT;
    }

    _coarse_search_resolution = declare_parameter<int>("coarse_search_resolution", 1);

    // Sanitize, matching SmacPlannerHybrid::configure
    if (_max_on_approach_iterations <= 0) {
      _max_on_approach_iterations = std::numeric_limits<int>::max();
    }
    if (_max_iterations <= 0) {
      _max_iterations = std::numeric_limits<int>::max();
    }
    if (_coarse_search_resolution <= 0) {
      _coarse_search_resolution = 1;
    }
    if (_angle_quantizations % _coarse_search_resolution != 0) {
      RCLCPP_WARN(
        get_logger(),
        "coarse_search_resolution should be an increment of angle_quantization_bins. "
        "Disabling coarse search.");
      _coarse_search_resolution = 1;
    }
    if (_minimum_turning_radius_global_coords < _costmap_resolution) {
      RCLCPP_WARN(
        get_logger(), "Min turning radius cannot be less than the costmap resolution!");
      _minimum_turning_radius_global_coords = _costmap_resolution;
    }

    _lethal_threshold = std::clamp(_lethal_threshold, 1e-3, 1.0);
  }

  void initializePlanner()
  {
    _search_info.minimum_turning_radius =
      static_cast<float>(_minimum_turning_radius_global_coords / _costmap_resolution);

    _lookup_table_dim =
      static_cast<float>(_lookup_table_size) / static_cast<float>(_costmap_resolution);
    _lookup_table_dim = static_cast<float>(static_cast<int>(_lookup_table_dim));
    if (static_cast<int>(_lookup_table_dim) % 2 == 0) {
      _lookup_table_dim += 1.0f;
    }

    // Precompute the angle bins for the collision checker (irregular-bin constructor,
    // re-enabled in nav2_smac_planner just for this standalone use case).
    _angles.reserve(_angle_quantizations);
    for (unsigned int i = 0; i != _angle_quantizations; ++i) {
      _angles.push_back(static_cast<float>(_angle_bin_size) * i);
    }
    _collision_checker =
      std::make_unique<HeadingCollisionChecker>(_angles, _angle_quantizations);

    _a_star =
      std::make_unique<nav2_smac_planner::AStarAlgorithm<nav2_smac_planner::NodeHybrid>>(
      _motion_model, _search_info);
    _a_star->initialize(
      _allow_unknown,
      _max_iterations,
      _max_on_approach_iterations,
      _terminal_checking_interval,
      _max_planning_time,
      _lookup_table_dim,
      _angle_quantizations);

    if (_smooth_path) {
      // SmootherParams::get() needs a LifecycleNode, which we are not, so declare the
      // smoother params on this node directly and fill the struct ourselves.
      nav2_smac_planner::SmootherParams params;
      params.tolerance_ = declare_parameter<double>("smoother.tolerance", 1e-10);
      params.max_its_ = declare_parameter<int>("smoother.max_iterations", 1000);
      params.w_data_ = declare_parameter<double>("smoother.w_data", 0.2);
      params.w_smooth_ = declare_parameter<double>("smoother.w_smooth", 0.3);
      params.do_refinement_ = declare_parameter<bool>("smoother.do_refinement", true);
      params.refinement_num_ = declare_parameter<int>("smoother.refinement_num", 2);
      params.holonomic_ = false;
      _smoother = std::make_unique<nav2_smac_planner::Smoother>(params);
      _smoother->initialize(_minimum_turning_radius_global_coords);

      // nav2_smac_planner::Smoother indexes its costmap argument with points it doesn't
      // bounds-check on failure (worldToMap() can return false while still leaving/setting
      // mx/my outside the grid, which the smoother then reads via getCost() regardless --
      // see createPlan()/padCostmapForSmoothing()). Its Dubins boundary-curve fitting can
      // test points up to about one full turning-circle circumference away from the coarse
      // path, so default the padding to that plus the robot radius; <0 falls back to it too.
      double default_smoother_padding =
        2.0 * M_PI * _minimum_turning_radius_global_coords + _robot_radius;
      _smoother_costmap_padding =
        declare_parameter<double>("smoother.costmap_padding", default_smoother_padding);
      if (_smoother_costmap_padding < 0.0) {
        _smoother_costmap_padding = default_smoother_padding;
      }
    }
  }

  // ----------------------------------------------------------------------- //
  // Traversability -> costmap
  // ----------------------------------------------------------------------- //
  void traversabilityCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
  {
    auto costmap = buildCostmap(*msg);
    if (!costmap) {
      return;
    }
    publishCostmap(*costmap, msg->header.frame_id);
    std::lock_guard<std::mutex> lock(_costmap_mutex);
    _costmap = std::move(costmap);
    _global_frame = msg->header.frame_id;
  }

  // Maps raw Costmap2D byte values (0-255) to OccupancyGrid's [0, 100] + -1(unknown)
  // convention, mirroring nav2_costmap_2d::Costmap2DPublisher.
  static const std::array<int8_t, 256> & costTranslationTable()
  {
    static const std::array<int8_t, 256> table = [] {
      std::array<int8_t, 256> t{};
      t[0] = 0;  // no obstacle
      t[nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE] = 99;
      t[nav2_costmap_2d::LETHAL_OBSTACLE] = 100;
      t[nav2_costmap_2d::NO_INFORMATION] = -1;
      // Regular cost values scale the range 1 to 252 (inclusive) to 1 to 98 (inclusive).
      for (int i = 1; i < 253; ++i) {
        t[i] = static_cast<int8_t>(1 + (97 * (i - 1)) / 251);
      }
      return t;
    } ();
    return table;
  }

  void publishCostmap(const nav2_costmap_2d::Costmap2D & costmap, const std::string & frame_id)
  {
    if (_costmap_publisher->get_subscription_count() == 0) {
      return;
    }
    nav_msgs::msg::OccupancyGrid grid;
    grid.header.stamp = now();
    grid.header.frame_id = frame_id;
    grid.info.resolution = static_cast<float>(costmap.getResolution());
    grid.info.width = costmap.getSizeInCellsX();
    grid.info.height = costmap.getSizeInCellsY();

    double wx, wy;
    costmap.mapToWorld(0, 0, wx, wy);
    grid.info.origin.position.x = wx - costmap.getResolution() / 2.0;
    grid.info.origin.position.y = wy - costmap.getResolution() / 2.0;
    grid.info.origin.orientation.w = 1.0;

    grid.data.resize(grid.info.width * grid.info.height);
    const unsigned char * data = costmap.getCharMap();
    const auto & table = costTranslationTable();
    std::transform(
      data, data + grid.data.size(), grid.data.begin(),
      [&table](unsigned char c) {return table[c];});

    _costmap_publisher->publish(grid);
  }

  unsigned char costFromTraversability(float t) const
  {
    if (!std::isfinite(t)) {
      return nav2_costmap_2d::NO_INFORMATION;
    }
    t = std::clamp(t, 0.0f, 1.0f);
    if (t >= static_cast<float>(_lethal_threshold)) {
      return nav2_costmap_2d::LETHAL_OBSTACLE;
    }
    const float scaled =
      (t / static_cast<float>(_lethal_threshold)) * nav2_smac_planner::MAX_NON_OBSTACLE_COST;
    return static_cast<unsigned char>(std::lround(scaled));
  }

  // Build a Costmap2D sized to the cloud's XY extent. The cloud is assumed to be a
  // regular square grid with cell spacing == resolution. Returns nullptr on failure.
  std::shared_ptr<nav2_costmap_2d::Costmap2D> buildCostmap(
    const sensor_msgs::msg::PointCloud2 & cloud)
  {
    bool has_x = false, has_y = false, has_t = false;
    for (const auto & f : cloud.fields) {
      has_x |= (f.name == "x");
      has_y |= (f.name == "y");
      has_t |= (f.name == _traversability_field);
    }
    if (!has_x || !has_y || !has_t) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 5000,
        "Traversability cloud missing required fields (need x, y, %s).",
        _traversability_field.c_str());
      return nullptr;
    }

    const size_t n = static_cast<size_t>(cloud.width) * static_cast<size_t>(cloud.height);
    if (n == 0) {
      return nullptr;
    }

    // If limiting cloud points by distance from the robot, or enclosing a minimum
    // robot-centered rectangle, the robot's pose in the cloud's frame is needed up front.
    const bool need_robot_pose = _trav_max_dist > 0.0 ||
      (_costmap_width > 0.0 && _costmap_height > 0.0);
    geometry_msgs::msg::PoseStamped robot_pose;
    if (need_robot_pose && !getRobotPose(cloud.header.frame_id, robot_pose)) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 5000,
        "Could not look up robot pose in '%s'; skipping costmap update.",
        cloud.header.frame_id.c_str());
      return nullptr;
    }
    const double robot_x = robot_pose.pose.position.x;
    const double robot_y = robot_pose.pose.position.y;

    // First pass: XY bounds of valid (and, if trav_max_dist > 0, in-range) points.
    sensor_msgs::PointCloud2ConstIterator<float> it_x(cloud, "x");
    sensor_msgs::PointCloud2ConstIterator<float> it_y(cloud, "y");
    double min_x = std::numeric_limits<double>::max();
    double min_y = std::numeric_limits<double>::max();
    double max_x = std::numeric_limits<double>::lowest();
    double max_y = std::numeric_limits<double>::lowest();
    bool any = false;
    for (; it_x != it_x.end(); ++it_x, ++it_y) {
      const float x = *it_x;
      const float y = *it_y;
      if (!std::isfinite(x) || !std::isfinite(y)) {
        continue;
      }
      if (_trav_max_dist > 0.0 && std::hypot(x - robot_x, y - robot_y) > _trav_max_dist) {
        continue;
      }
      min_x = std::min(min_x, static_cast<double>(x));
      min_y = std::min(min_y, static_cast<double>(y));
      max_x = std::max(max_x, static_cast<double>(x));
      max_y = std::max(max_y, static_cast<double>(y));
      any = true;
    }
    if (!any) {
      return nullptr;
    }

    // Expand the bounds to enclose a minimum robot-centered rectangle, if configured
    // (costmap_width/height <= 0 disables this and leaves the cloud-only bounds above).
    expandToRobotRectangle(robot_pose, min_x, max_x, min_y, max_y);

    // Pad every side so the outermost points/rectangle aren't flush with the costmap edge.
    min_x -= _costmap_margin_x;
    max_x += _costmap_margin_x;
    min_y -= _costmap_margin_y;
    max_y += _costmap_margin_y;

    const double res = _costmap_resolution;
    const unsigned int size_x =
      static_cast<unsigned int>(std::lround((max_x - min_x) / res)) + 1u;
    const unsigned int size_y =
      static_cast<unsigned int>(std::lround((max_y - min_y) / res)) + 1u;
    // Origin is the lower-left cell corner; point at (min_x, min_y) lands in cell (0, 0)'s
    // center, i.e. cell center == origin + (i + 0.5) * res == min + i * res.
    const double origin_x = min_x - 0.5 * res;
    const double origin_y = min_y - 0.5 * res;

    auto costmap = std::make_shared<nav2_costmap_2d::Costmap2D>(
      size_x, size_y, res, origin_x, origin_y, nav2_costmap_2d::NO_INFORMATION);

    // Second pass: stamp costs.
    sensor_msgs::PointCloud2ConstIterator<float> px(cloud, "x");
    sensor_msgs::PointCloud2ConstIterator<float> py(cloud, "y");
    sensor_msgs::PointCloud2ConstIterator<float> pt(cloud, _traversability_field);
    for (; px != px.end(); ++px, ++py, ++pt) {
      const float x = *px;
      const float y = *py;
      if (!std::isfinite(x) || !std::isfinite(y)) {
        continue;
      }
      if (_trav_max_dist > 0.0 && std::hypot(x - robot_x, y - robot_y) > _trav_max_dist) {
        continue;
      }
      unsigned int mx, my;
      if (!costmap->worldToMap(static_cast<double>(x), static_cast<double>(y), mx, my)) {
        continue;
      }
      costmap->setCost(mx, my, costFromTraversability(*pt));
    }

    return costmap;
  }

  // Expands [min, max] bounds to also enclose the minimum robot-centered rectangle, if
  // costmap_width/height are both > 0. costmap_center_x/y are offsets in the robot's own frame
  // (e.g. positive x shifts the rectangle ahead of the robot), rotated into the global frame.
  void expandToRobotRectangle(
    const geometry_msgs::msg::PoseStamped & robot_pose,
    double & min_x, double & max_x, double & min_y, double & max_y) const
  {
    if (!(_costmap_width > 0.0 && _costmap_height > 0.0)) {
      return;
    }
    const double yaw = tf2::getYaw(robot_pose.pose.orientation);
    const double center_x = robot_pose.pose.position.x +
      std::cos(yaw) * _costmap_center_x - std::sin(yaw) * _costmap_center_y;
    const double center_y = robot_pose.pose.position.y +
      std::sin(yaw) * _costmap_center_x + std::cos(yaw) * _costmap_center_y;
    min_x = std::min(min_x, center_x - _costmap_width / 2.0);
    max_x = std::max(max_x, center_x + _costmap_width / 2.0);
    min_y = std::min(min_y, center_y - _costmap_height / 2.0);
    max_y = std::max(max_y, center_y + _costmap_height / 2.0);
  }

  // ----------------------------------------------------------------------- //
  // Per-heading feasibility GridMap -> heading map + 2D costmap
  // ----------------------------------------------------------------------- //
  void headingMapCallback(const grid_map_msgs::msg::GridMap::SharedPtr msg)
  {
    auto heading_map = std::make_shared<HeadingMap>();
    auto costmap = buildHeadingMap(*msg, *heading_map);
    if (!costmap) {
      return;
    }
    publishCostmap(*costmap, msg->header.frame_id);
    std::lock_guard<std::mutex> lock(_costmap_mutex);
    _costmap = std::move(costmap);
    _heading_map = std::move(heading_map);
    _global_frame = msg->header.frame_id;
  }

  // Fills `heading_map` from the GridMap's heading layers and returns the matching 2D costmap,
  // or nullptr on failure. Both cover the GridMap's extent, grown (on the GridMap's own cell
  // lattice, so cells stay aligned) to the minimum robot rectangle and margins; cells the
  // GridMap does not cover are unknown.
  //
  // The 2D costmap is what A* sizes itself by, what the obstacle heuristic searches and what
  // the smoother checks, so it must never be more restrictive than the heading map: a cell is
  // lethal only if every heading is lethal there, free if any heading is free, and otherwise
  // unknown. Unknown is written as MAX_NON_OBSTACLE_COST when allow_unknown is set, because the
  // obstacle heuristic treats NO_INFORMATION as an obstacle and would otherwise route around
  // ground the search itself may drive through (A* charges such a pose 255/252 of the
  // max cost, so 252 keeps the heuristic consistent with the search).
  std::shared_ptr<nav2_costmap_2d::Costmap2D> buildHeadingMap(
    const grid_map_msgs::msg::GridMap & msg, HeadingMap & heading_map)
  {
    // Heading layers: <prefix><index>, indices 0 .. N-1 all present.
    std::vector<std::string> layer_names;
    std::vector<int> layer_index;
    for (const auto & name : msg.layers) {
      if (name.rfind(_heading_layer_prefix, 0) != 0) {
        continue;
      }
      const std::string suffix = name.substr(_heading_layer_prefix.size());
      if (suffix.empty() ||
        !std::all_of(
          suffix.begin(), suffix.end(),
          [](char c) {return std::isdigit(static_cast<unsigned char>(c)) != 0;}))
      {
        continue;  // e.g. heading_mean
      }
      layer_names.push_back(name);
      layer_index.push_back(std::stoi(suffix));
    }
    const unsigned int n_headings = static_cast<unsigned int>(layer_names.size());
    if (n_headings == 0) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 5000,
        "Feasibility GridMap has no '%s<N>' layers; skipping it.", _heading_layer_prefix.c_str());
      return nullptr;
    }
    std::vector<std::string> by_heading(n_headings);
    for (size_t i = 0; i < layer_names.size(); ++i) {
      if (layer_index[i] < 0 || layer_index[i] >= static_cast<int>(n_headings) ||
        !by_heading[layer_index[i]].empty())
      {
        RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 5000,
          "Feasibility GridMap heading layers are not numbered 0..%u; skipping it.",
          n_headings - 1);
        return nullptr;
      }
      by_heading[layer_index[i]] = layer_names[i];
    }
    if (_angle_quantizations % n_headings != 0) {
      RCLCPP_WARN_ONCE(
        get_logger(),
        "angle_quantization_bins (%u) is not a multiple of the feasibility map's %u headings; "
        "search headings will be checked against the nearest map heading.",
        _angle_quantizations, n_headings);
    }

    // The search's motion primitives and lengths are in cells of `resolution`, fixed at startup.
    const double res = msg.info.resolution;
    if (std::abs(res - _costmap_resolution) > 1e-6 * std::max(1.0, _costmap_resolution)) {
      RCLCPP_ERROR_THROTTLE(
        get_logger(), *get_clock(), 5000,
        "Feasibility GridMap resolution %.4f m differs from the 'resolution' parameter %.4f m; "
        "skipping it. Set 'resolution' to the map's.", res, _costmap_resolution);
      return nullptr;
    }

    grid_map::GridMap map;
    if (!grid_map::GridMapRosConverter::fromMessage(msg, map, by_heading, false, false)) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 5000, "Could not convert the feasibility GridMap; skipping it.");
      return nullptr;
    }
    const grid_map::Size gm_size = map.getSize();
    if (gm_size(0) <= 0 || gm_size(1) <= 0) {
      return nullptr;
    }

    // Bounds of the GridMap (cell edges), then grown by whole cells to the robot rectangle and
    // margins, so the costmap's cells coincide with the GridMap's.
    const grid_map::Position center = map.getPosition();
    const grid_map::Length length = map.getLength();
    const double gm_min_x = center.x() - 0.5 * length.x();
    const double gm_min_y = center.y() - 0.5 * length.y();
    const double gm_max_x = center.x() + 0.5 * length.x();
    const double gm_max_y = center.y() + 0.5 * length.y();
    double min_x = gm_min_x, max_x = gm_max_x, min_y = gm_min_y, max_y = gm_max_y;

    if (_costmap_width > 0.0 && _costmap_height > 0.0) {
      geometry_msgs::msg::PoseStamped robot_pose;
      if (!getRobotPose(msg.header.frame_id, robot_pose)) {
        RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 5000,
          "Could not look up robot pose in '%s'; skipping costmap update.",
          msg.header.frame_id.c_str());
        return nullptr;
      }
      expandToRobotRectangle(robot_pose, min_x, max_x, min_y, max_y);
    }
    min_x -= _costmap_margin_x;
    max_x += _costmap_margin_x;
    min_y -= _costmap_margin_y;
    max_y += _costmap_margin_y;

    const auto cells_beyond = [res](double outer, double inner) {
        return static_cast<unsigned int>(std::max(0.0, std::ceil((outer - inner) / res - 1e-6)));
      };
    const unsigned int pad_left = cells_beyond(gm_min_x, min_x);
    const unsigned int pad_right = cells_beyond(max_x, gm_max_x);
    const unsigned int pad_bottom = cells_beyond(gm_min_y, min_y);
    const unsigned int pad_top = cells_beyond(max_y, gm_max_y);
    const unsigned int size_x = static_cast<unsigned int>(gm_size(0)) + pad_left + pad_right;
    const unsigned int size_y = static_cast<unsigned int>(gm_size(1)) + pad_bottom + pad_top;
    const double origin_x = gm_min_x - pad_left * res;
    const double origin_y = gm_min_y - pad_bottom * res;

    heading_map.reset(size_x, size_y, n_headings);
    std::vector<const grid_map::Matrix *> layers(n_headings);
    for (unsigned int h = 0; h < n_headings; ++h) {
      layers[h] = &map[by_heading[h]];
    }

    // Every GridMap cell, by its centre (robust to grid_map's circular-buffer start index).
    grid_map::Position pos;
    for (grid_map::GridMapIterator it(map); !it.isPastEnd(); ++it) {
      const grid_map::Index index = *it;
      map.getPosition(index, pos);
      const double fx = (pos.x() - origin_x) / res;
      const double fy = (pos.y() - origin_y) / res;
      if (fx < 0.0 || fy < 0.0) {
        continue;
      }
      const auto mx = static_cast<unsigned int>(fx);
      const auto my = static_cast<unsigned int>(fy);
      if (mx >= size_x || my >= size_y) {
        continue;
      }
      unsigned char * c = heading_map.cell(mx, my);
      for (unsigned int h = 0; h < n_headings; ++h) {
        c[h] = costFromFeasibility((*layers[h])(index(0), index(1)));
      }
    }

    // The 2D costmap: the most permissive heading per cell.
    const unsigned char unknown_2d = _allow_unknown ?
      static_cast<unsigned char>(nav2_smac_planner::MAX_NON_OBSTACLE_COST) :
      nav2_costmap_2d::LETHAL_OBSTACLE;
    auto costmap = std::make_shared<nav2_costmap_2d::Costmap2D>(
      size_x, size_y, res, origin_x, origin_y, unknown_2d);
    for (unsigned int my = 0; my < size_y; ++my) {
      for (unsigned int mx = 0; mx < size_x; ++mx) {
        const unsigned char * c = heading_map.cell(mx, my);
        bool any_free = false, any_unknown = false;
        for (unsigned int h = 0; h < n_headings; ++h) {
          any_free |= c[h] == nav2_costmap_2d::FREE_SPACE;
          any_unknown |= c[h] == nav2_costmap_2d::NO_INFORMATION;
        }
        costmap->setCost(
          mx, my, any_free ? nav2_costmap_2d::FREE_SPACE :
          (any_unknown ? unknown_2d : nav2_costmap_2d::LETHAL_OBSTACLE));
      }
    }
    return costmap;
  }

  // ----------------------------------------------------------------------- //
  // Action server
  // ----------------------------------------------------------------------- //
  rclcpp_action::GoalResponse handleGoal(
    const rclcpp_action::GoalUUID &,
    std::shared_ptr<const ComputePathToPose::Goal>)
  {
    std::lock_guard<std::mutex> lock(_costmap_mutex);
    if (!_costmap) {
      RCLCPP_WARN(get_logger(), "Rejecting goal: no traversability map received yet.");
      return rclcpp_action::GoalResponse::REJECT;
    }
    return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
  }

  rclcpp_action::CancelResponse handleCancel(const std::shared_ptr<GoalHandle>)
  {
    return rclcpp_action::CancelResponse::ACCEPT;
  }

  void handleAccepted(const std::shared_ptr<GoalHandle> goal_handle)
  {
    // Run planning off the executor thread; serialized via _planning_mutex.
    std::thread{std::bind(&SmacPlannerNode::execute, this, goal_handle)}.detach();
  }

  void execute(const std::shared_ptr<GoalHandle> goal_handle)
  {
    std::lock_guard<std::mutex> plan_lock(_planning_mutex);
    auto result = std::make_shared<ComputePathToPose::Result>();

    auto goal = *goal_handle->get_goal();
    
    goal.goal.header.stamp = rclcpp::Time(0);
    goal.goal.pose.position.z = 0.;
    RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 5000, "Using latest timestamp and 'z'=0. for the goal pose.");

    const auto t0 = std::chrono::steady_clock::now();

    // Snapshot the latest costmap and its frame.
    std::shared_ptr<nav2_costmap_2d::Costmap2D> costmap;
    std::shared_ptr<const HeadingMap> heading_map;
    std::string global_frame;
    {
      std::lock_guard<std::mutex> lock(_costmap_mutex);
      costmap = _costmap;
      heading_map = _heading_map;
      global_frame = _global_frame;
    }
    if (!costmap) {
      result->error_code = ComputePathToPose::Result::UNKNOWN;
      result->error_msg = "No traversability map available";
      goal_handle->abort(result);
      return;
    }

    // Resolve goal and start poses in the costmap (global) frame.
    geometry_msgs::msg::PoseStamped goal_pose;
    geometry_msgs::msg::PoseStamped start_pose;
    if (!transformToGlobal(goal.goal, global_frame, goal_pose)) {
      result->error_code = ComputePathToPose::Result::TF_ERROR;
      result->error_msg = "Could not transform goal into '" + global_frame + "'";
      goal_handle->abort(result);
      return;
    }
    if (goal.use_start) {
      if (!transformToGlobal(goal.start, global_frame, start_pose)) {
        result->error_code = ComputePathToPose::Result::TF_ERROR;
        result->error_msg = "Could not transform start into '" + global_frame + "'";
        goal_handle->abort(result);
        return;
      }
    } else if (!getRobotPose(global_frame, start_pose)) {
      result->error_code = ComputePathToPose::Result::TF_ERROR;
      result->error_msg = "Could not look up robot pose in '" + global_frame + "'";
      goal_handle->abort(result);
      return;
    }

    _planning_start_publisher->publish(start_pose);
    _planning_goal_publisher->publish(goal_pose);

    auto cancel_checker = [goal_handle]() {return goal_handle->is_canceling();};

    // "respect_heading" in planner_id forces the exact goal orientation (DEFAULT),
    // overriding the goal_heading_mode param for this request only.
    const nav2_smac_planner::GoalHeadingMode goal_heading_mode =
      goal.planner_id.find("respect_heading") != std::string::npos ?
      nav2_smac_planner::GoalHeadingMode::DEFAULT : _goal_heading_mode;

    nav_msgs::msg::Path path;
    uint16_t error_code = ComputePathToPose::Result::NONE;
    std::string error_msg;
    const bool ok = createPlan(
      start_pose, goal_pose, costmap, heading_map, global_frame, cancel_checker, path, error_code,
      error_msg, goal_heading_mode);

    if (goal_handle->is_canceling()) {
      result->error_code = ComputePathToPose::Result::UNKNOWN;
      result->error_msg = "Planning canceled";
      goal_handle->canceled(result);
      return;
    }

    if (!ok) {
      result->error_code = error_code;
      result->error_msg = error_msg;
      goal_handle->abort(result);
      RCLCPP_WARN(get_logger(), "Planning failed: %s", error_msg.c_str());
      return;
    }

    result->path = path;
    const auto t1 = std::chrono::steady_clock::now();
    const double planning_time_s = std::chrono::duration<double>(t1 - t0).count();
    result->planning_time = rclcpp::Duration::from_seconds(planning_time_s);
    result->error_code = ComputePathToPose::Result::NONE;

    if (!path.poses.empty()) {
      const auto & reached = path.poses.back().pose.position;
      const double goal_error = std::hypot(
        reached.x - goal_pose.pose.position.x, reached.y - goal_pose.pose.position.y);
      RCLCPP_INFO(
        get_logger(), "Planning took %.4f s, goal distance error %.3f m.",
        planning_time_s, goal_error);
    } else {
      RCLCPP_INFO(
        get_logger(), "Planning took %.4f s, empty path (no goal reached).", planning_time_s);
    }

    if (_plan_publisher->get_subscription_count() > 0) {
      _plan_publisher->publish(path);
    }
    goal_handle->succeed(result);
  }

  // Returns a copy of `costmap` surrounded by an extra border of NO_INFORMATION cells,
  // _smoother_costmap_padding metres wide, for _smoother->smooth() to run against instead
  // of the original. nav2_smac_planner::Smoother calls Costmap2D::worldToMap() and uses
  // its mx/my output regardless of whether the point was actually in bounds -- so smoothing
  // directly against our tightly-cropped planning costmap (dynamically sized to the latest
  // traversability cloud, not a padded global costmap) risks an out-of-bounds costmap read
  // whenever a smoothed point drifts past the original edge. _smoother_costmap_padding is
  // sized to keep every point Smoother evaluates inside this padded copy instead.
  std::shared_ptr<nav2_costmap_2d::Costmap2D> padCostmapForSmoothing(
    const nav2_costmap_2d::Costmap2D & costmap) const
  {
    const double res = costmap.getResolution();
    const unsigned int pad_cells =
      static_cast<unsigned int>(std::ceil(_smoother_costmap_padding / res)) + 1;

    auto padded = std::make_shared<nav2_costmap_2d::Costmap2D>(
      costmap.getSizeInCellsX() + 2 * pad_cells,
      costmap.getSizeInCellsY() + 2 * pad_cells,
      res,
      costmap.getOriginX() - pad_cells * res,
      costmap.getOriginY() - pad_cells * res,
      nav2_costmap_2d::NO_INFORMATION);

    for (unsigned int y = 0; y < costmap.getSizeInCellsY(); ++y) {
      for (unsigned int x = 0; x < costmap.getSizeInCellsX(); ++x) {
        padded->setCost(x + pad_cells, y + pad_cells, costmap.getCost(x, y));
      }
    }
    return padded;
  }

  // Clamps an out-of-bounds world point (wx, wy) to the nearest valid cell via
  // worldToMapEnforceBounds, and accepts it only if that cell's center is within
  // max_dist metres of the original point. On success, mx/my are set to the clamped cell.
  bool enforceBoundsWithinTolerance(
    const nav2_costmap_2d::Costmap2D & costmap,
    double wx, double wy, double max_dist,
    float & mx, float & my) const
  {
    int imx, imy;
    costmap.worldToMapEnforceBounds(wx, wy, imx, imy);
    double cwx, cwy;
    costmap.mapToWorld(static_cast<unsigned int>(imx), static_cast<unsigned int>(imy), cwx, cwy);
    if (std::hypot(cwx - wx, cwy - wy) > max_dist) {
      return false;
    }
    mx = static_cast<float>(imx);
    my = static_cast<float>(imy);
    return true;
  }

  // ----------------------------------------------------------------------- //
  // Planning core (mirrors SmacPlannerHybrid::createPlan)
  // ----------------------------------------------------------------------- //
  bool createPlan(
    const geometry_msgs::msg::PoseStamped & start,
    const geometry_msgs::msg::PoseStamped & goal,
    const std::shared_ptr<nav2_costmap_2d::Costmap2D> & costmap,
    const std::shared_ptr<const HeadingMap> & heading_map,
    const std::string & global_frame,
    std::function<bool()> cancel_checker,
    nav_msgs::msg::Path & plan,
    uint16_t & error_code,
    std::string & error_msg,
    const nav2_smac_planner::GoalHeadingMode & goal_heading_mode)
  {
    _plan_start = std::chrono::steady_clock::now();
    std::unique_lock<nav2_costmap_2d::Costmap2D::mutex_t> lock(*(costmap->getMutex()));

    // Point the collision checker and A* at the current costmap (and, for GridMap input, the
    // per-heading map, which then decides collisions instead of the costmap's centre cell).
    _collision_checker->setCostmap(costmap.get());
    nav2_costmap_2d::Footprint footprint;  // unused for circular checking
    _collision_checker->setFootprint(
      footprint, /*radius=*/ true, static_cast<double>(nav2_smac_planner::INSCRIBED_COST));
    _collision_checker->setHeadingMap(heading_map.get(), _heading_conservative);
    _a_star->setCollisionChecker(_collision_checker.get());

    // Start, in A* bin search coordinates.
    float mx_start, my_start, mx_goal, my_goal;
    if (!costmap->worldToMapContinuous(
        start.pose.position.x, start.pose.position.y, mx_start, my_start))
    {
      if (!enforceBoundsWithinTolerance(
          *costmap, start.pose.position.x, start.pose.position.y,
          _start_in_bounds_dist, mx_start, my_start))
      {
        error_code = ComputePathToPose::Result::START_OUTSIDE_MAP;
        error_msg = "Start outside costmap bounds (beyond start_in_bounds_dist)";
        return false;
      }
    }
    unsigned int start_bin = orientationToBin(tf2::getYaw(start.pose.orientation));
    _a_star->setStart(mx_start, my_start, start_bin);

    // Goal, in A* bin search coordinates.
    if (!costmap->worldToMapContinuous(
        goal.pose.position.x, goal.pose.position.y, mx_goal, my_goal))
    {
      if (!enforceBoundsWithinTolerance(
          *costmap, goal.pose.position.x, goal.pose.position.y,
          _goal_in_bounds_dist, mx_goal, my_goal))
      {
        error_code = ComputePathToPose::Result::GOAL_OUTSIDE_MAP;
        error_msg = "Goal outside costmap bounds (beyond goal_in_bounds_dist)";
        return false;
      }
    }
    unsigned int goal_bin = orientationToBin(tf2::getYaw(goal.pose.orientation));
    _a_star->setGoal(mx_goal, my_goal, goal_bin, goal_heading_mode, _coarse_search_resolution);

    // Setup output message.
    plan.header.stamp = now();
    plan.header.frame_id = global_frame;
    geometry_msgs::msg::PoseStamped pose;
    pose.header = plan.header;
    pose.pose.position.z = 0.0;
    pose.pose.orientation.w = 1.0;

    // Corner case: start and goal in the same cell + heading.
    if (std::floor(mx_start) == std::floor(mx_goal) &&
      std::floor(my_start) == std::floor(my_goal) && start_bin == goal_bin)
    {
      pose.pose = start.pose;
      pose.pose.orientation = goal.pose.orientation;
      plan.poses.push_back(pose);
      return true;
    }

    // Compute plan.
    // nav2_smac_planner throws nav2_core::PlannerException (and occasionally plain
    // std::runtime_error) from deep inside createPath()/smooth() for cases like a goal
    // in lethal cost or a mid-search cancellation, relying on the Nav2 planner server to
    // catch them. We have no such server, and this all runs on a detached std::thread, so
    // an uncaught exception here would call std::terminate() and kill the whole node.
    // Catch it, map it to the closest matching error code, and report it as a failure
    // (rather than the empty-path-but-"success" result this used to return, which hid
    // failures like a goal in lethal cost -- areInputsValid() throws GoalOccupied for that
    // before the search loop even starts).
    try {
      nav2_smac_planner::NodeHybrid::CoordinateVector path;
      int num_iterations = 0;
      const float tolerance = _tolerance / static_cast<float>(costmap->getResolution());
      const auto astar_t0 = std::chrono::steady_clock::now();
      const bool path_found = _a_star->createPath(
        path, num_iterations, tolerance, cancel_checker, nullptr);
      const double astar_time_s = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - astar_t0).count();
      RCLCPP_INFO(
        get_logger(), "AStar::createPath took %.4f s (%d iterations).",
        astar_time_s, num_iterations);
      if (!path_found) {
        RCLCPP_INFO(get_logger(), "astar num_iterations %d", num_iterations);
        if (num_iterations == 1) {
          error_code = ComputePathToPose::Result::START_OCCUPIED;
          error_msg = "Start occupied";
        } else if (num_iterations < _a_star->getMaxIterations()) {
          error_code = ComputePathToPose::Result::NO_VALID_PATH;
          std::ostringstream oss;
          oss << "No valid path found: search exhausted all reachable states after "
              << num_iterations << "/" << _a_star->getMaxIterations()
              << " iterations, within tolerance " << _tolerance << " m.";
          const float best_heuristic = _a_star->getBestHeuristicCost();
          if (std::isfinite(best_heuristic)) {
            oss << " Closest approach to goal (heuristic estimate, not path distance): ~"
                << (best_heuristic * costmap->getResolution())
                << " m -- if this is large, the goal is likely unreachable from the start"
                << " (e.g. blocked/narrow approach or a costmap region disconnected from"
                << " the goal); if small, the search likely just ran out of iterations/time"
                << " close to the goal.";
          }
          error_msg = oss.str();
        } else {
          error_code = ComputePathToPose::Result::TIMEOUT;
          error_msg = "Exceeded maximum iterations (" +
            std::to_string(_a_star->getMaxIterations()) + ")";
        }
        return false;
      }

      // Convert to world coordinates (backtrace yields goal-to-start order).
      plan.poses.reserve(path.size());
      for (int i = static_cast<int>(path.size()) - 1; i >= 0; --i) {
        pose.pose = nav2_smac_planner::getWorldCoords(path[i].x, path[i].y, costmap.get());
        pose.pose.orientation = nav2_smac_planner::getWorldOrientation(path[i].theta);
        plan.poses.push_back(pose);
      }

      if (_unsmoothed_plan_publisher->get_subscription_count() > 0) {
        _unsmoothed_plan_publisher->publish(plan);
      }

      // Smooth, with whatever time is left.
      if (_smoother && num_iterations > 1) {
        const auto elapsed = std::chrono::duration<double>(
          std::chrono::steady_clock::now() - _plan_start).count();
        double time_remaining = _max_planning_time - elapsed;
        auto smoothing_costmap = padCostmapForSmoothing(*costmap);
        const nav_msgs::msg::Path unsmoothed = heading_map ? plan : nav_msgs::msg::Path();
        _smoother->smooth(plan, smoothing_costmap.get(), time_remaining);
        // The smoother only checks the 2D costmap, which with a heading map is the most
        // permissive heading per cell: re-check its poses at their own headings.
        if (heading_map) {
          int bad = firstPoseInCollision(plan, *costmap);
          if (bad >= 0) {
            RCLCPP_WARN(
              get_logger(),
              "Smoothed path pose %d is infeasible at its heading; returning the unsmoothed "
              "path.", bad);
            plan = unsmoothed;
          }
        }
      }
    } catch (const nav2_core::GoalOccupied & ex) {
      error_code = ComputePathToPose::Result::GOAL_OCCUPIED;
      error_msg = ex.what();
      return false;
    } catch (const nav2_core::StartOccupied & ex) {
      error_code = ComputePathToPose::Result::START_OCCUPIED;
      error_msg = ex.what();
      return false;
    } catch (const nav2_core::StartOutsideMapBounds & ex) {
      error_code = ComputePathToPose::Result::START_OUTSIDE_MAP;
      error_msg = ex.what();
      return false;
    } catch (const nav2_core::GoalOutsideMapBounds & ex) {
      error_code = ComputePathToPose::Result::GOAL_OUTSIDE_MAP;
      error_msg = ex.what();
      return false;
    } catch (const nav2_core::PlannerTimedOut & ex) {
      error_code = ComputePathToPose::Result::TIMEOUT;
      error_msg = ex.what();
      return false;
    } catch (const std::exception & ex) {
      RCLCPP_WARN(get_logger(), "Planner threw an exception: %s", ex.what());
      error_code = ComputePathToPose::Result::UNKNOWN;
      error_msg = ex.what();
      return false;
    }

    return true;
  }

  // Index of the first pose after the start that the collision checker rejects at its own
  // heading, or -1. The start is skipped: it is where the robot already is.
  int firstPoseInCollision(
    const nav_msgs::msg::Path & plan, const nav2_costmap_2d::Costmap2D & costmap)
  {
    for (size_t i = 1; i < plan.poses.size(); ++i) {
      const auto & p = plan.poses[i].pose;
      float mx, my;
      if (!costmap.worldToMapContinuous(p.position.x, p.position.y, mx, my)) {
        return static_cast<int>(i);
      }
      double bin = tf2::getYaw(p.orientation) / _angle_bin_size;
      bin -= std::floor(bin / _angle_quantizations) * _angle_quantizations;
      if (_collision_checker->inCollision(mx, my, static_cast<float>(bin), _allow_unknown)) {
        return static_cast<int>(i);
      }
    }
    return -1;
  }

  unsigned int orientationToBin(double yaw) const
  {
    double bin = std::round(yaw / _angle_bin_size);
    while (bin < 0.0) {
      bin += static_cast<double>(_angle_quantizations);
    }
    if (bin >= static_cast<double>(_angle_quantizations)) {
      bin -= static_cast<double>(_angle_quantizations);
    }
    return static_cast<unsigned int>(bin);
  }

  // ----------------------------------------------------------------------- //
  // TF helpers
  // ----------------------------------------------------------------------- //
  bool transformToGlobal(
    const geometry_msgs::msg::PoseStamped & in,
    const std::string & global_frame,
    geometry_msgs::msg::PoseStamped & out)
  {
    if (in.header.frame_id.empty() || in.header.frame_id == global_frame) {
      out = in;
      out.header.frame_id = global_frame;
      return true;
    }
    try {
      out = _tf_buffer->transform(
        in, global_frame, tf2::durationFromSec(_transform_tolerance));
    } catch (const tf2::TransformException & ex) {
      RCLCPP_WARN(get_logger(), "TF transform to '%s' failed: %s", global_frame.c_str(), ex.what());
      return false;
    }
    return true;
  }

  bool getRobotPose(const std::string & global_frame, geometry_msgs::msg::PoseStamped & pose)
  {
    geometry_msgs::msg::TransformStamped tf;
    try {
      tf = _tf_buffer->lookupTransform(
        global_frame, _robot_base_frame, tf2::TimePointZero,
        tf2::durationFromSec(_transform_tolerance));
    } catch (const tf2::TransformException & ex) {
      RCLCPP_WARN(get_logger(), "Robot pose lookup failed: %s", ex.what());
      return false;
    }
    pose.header.frame_id = global_frame;
    pose.header.stamp = tf.header.stamp;
    pose.pose.position.x = tf.transform.translation.x;
    pose.pose.position.y = tf.transform.translation.y;
    pose.pose.position.z = tf.transform.translation.z;
    pose.pose.orientation = tf.transform.rotation;
    return true;
  }

  // ----------------------------------------------------------------------- //
  // Members
  // ----------------------------------------------------------------------- //
  // ROS interfaces
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr _traversability_sub;
  rclcpp::Subscription<grid_map_msgs::msg::GridMap>::SharedPtr _heading_map_sub;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr _plan_publisher;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr _unsmoothed_plan_publisher;
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr _costmap_publisher;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr _planning_start_publisher;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr _planning_goal_publisher;
  rclcpp_action::Server<ComputePathToPose>::SharedPtr _action_server;
  std::shared_ptr<tf2_ros::Buffer> _tf_buffer;
  std::shared_ptr<tf2_ros::TransformListener> _tf_listener;

  // Planner
  std::unique_ptr<nav2_smac_planner::AStarAlgorithm<nav2_smac_planner::NodeHybrid>> _a_star;
  std::unique_ptr<HeadingCollisionChecker> _collision_checker;
  std::unique_ptr<nav2_smac_planner::Smoother> _smoother;
  std::vector<float> _angles;

  // Costmap (rebuilt on every traversability message; only the latest is kept)
  std::shared_ptr<nav2_costmap_2d::Costmap2D> _costmap;
  std::shared_ptr<const HeadingMap> _heading_map;  // GridMap input only; same grid as _costmap
  std::string _global_frame;
  std::mutex _costmap_mutex;
  std::mutex _planning_mutex;
  std::chrono::steady_clock::time_point _plan_start;

  // Parameters
  std::string _traversability_topic, _action_name, _robot_base_frame, _traversability_field;
  bool _heading_input{false};
  std::string _heading_layer_prefix;
  bool _heading_conservative{false};
  double _transform_tolerance;
  double _costmap_resolution;
  double _lethal_threshold;
  double _costmap_width;
  double _costmap_height;
  double _costmap_center_x;
  double _costmap_center_y;
  double _costmap_margin_x;
  double _costmap_margin_y;
  double _trav_max_dist;
  double _start_in_bounds_dist;
  double _goal_in_bounds_dist;
  double _robot_radius;
  double _smoother_costmap_padding;
  float _tolerance;
  bool _allow_unknown;
  int _max_iterations;
  int _max_on_approach_iterations;
  int _terminal_checking_interval;
  bool _smooth_path;
  double _angle_bin_size;
  unsigned int _angle_quantizations;
  nav2_smac_planner::SearchInfo _search_info;
  double _max_planning_time;
  double _lookup_table_size;
  double _minimum_turning_radius_global_coords;
  float _lookup_table_dim;
  std::string _motion_model_for_search;
  nav2_smac_planner::MotionModel _motion_model;
  nav2_smac_planner::GoalHeadingMode _goal_heading_mode;
  int _coarse_search_resolution;
};

}  // namespace smac_planner_node

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<smac_planner_node::SmacPlannerNode>(rclcpp::NodeOptions());
  rclcpp::executors::MultiThreadedExecutor executor;
  executor.add_node(node);
  executor.spin();
  rclcpp::shutdown();
  return 0;
}
