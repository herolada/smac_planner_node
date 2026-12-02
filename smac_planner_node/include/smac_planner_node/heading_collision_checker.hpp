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

// Per-heading feasibility map and the collision checker that reads it. No ROS here: the node
// fills a HeadingMap from whatever message carries it.

#ifndef SMAC_PLANNER_NODE__HEADING_COLLISION_CHECKER_HPP_
#define SMAC_PLANNER_NODE__HEADING_COLLISION_CHECKER_HPP_

#include <cmath>
#include <vector>

#include "nav2_costmap_2d/cost_values.hpp"
#include "nav2_smac_planner/collision_checker.hpp"
#include "nav2_smac_planner/constants.hpp"

namespace smac_planner_node
{

/**
 * @brief Occupancy of the (x, y, heading) space, on the same grid as the planning costmap.
 *
 * Heading bin h means yaw = h * 2 pi / n_headings, counter-clockwise from the map frame's +x.
 * Each entry is a Costmap2D cost byte: FREE_SPACE, NO_INFORMATION or LETHAL_OBSTACLE. The full
 * robot body is already accounted for by whoever produced the map, so a lookup is the whole check.
 */
struct HeadingMap
{
  unsigned int size_x{0};
  unsigned int size_y{0};
  unsigned int n_headings{0};
  std::vector<unsigned char> costs;  // [(y * size_x + x) * n_headings + h]

  void reset(unsigned int sx, unsigned int sy, unsigned int nh)
  {
    size_x = sx;
    size_y = sy;
    n_headings = nh;
    costs.assign(static_cast<size_t>(sx) * sy * nh, nav2_costmap_2d::NO_INFORMATION);
  }

  unsigned char * cell(unsigned int x, unsigned int y)
  {
    return &costs[(static_cast<size_t>(y) * size_x + x) * n_headings];
  }

  const unsigned char * cell(unsigned int x, unsigned int y) const
  {
    return &costs[(static_cast<size_t>(y) * size_x + x) * n_headings];
  }
};

/// Trinary feasibility value (0 free, 0.5 blocked only by uncertainty, 1 blocked) -> cost byte.
/// NaN (never judged) is unknown.
inline unsigned char costFromFeasibility(float v)
{
  if (!std::isfinite(v)) {
    return nav2_costmap_2d::NO_INFORMATION;
  }
  if (v < 0.25f) {
    return nav2_costmap_2d::FREE_SPACE;
  }
  if (v > 0.75f) {
    return nav2_costmap_2d::LETHAL_OBSTACLE;
  }
  return nav2_costmap_2d::NO_INFORMATION;
}

/// The worse of two cost bytes in collision terms: lethal > unknown > graded cost.
inline unsigned char worseCost(unsigned char a, unsigned char b)
{
  auto rank = [](unsigned char c) {
      if (c == nav2_costmap_2d::LETHAL_OBSTACLE ||
        c == nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE)
      {
        return 2;
      }
      return c == nav2_costmap_2d::NO_INFORMATION ? 1 : 0;
    };
  const int ra = rank(a), rb = rank(b);
  if (ra != rb) {
    return ra > rb ? a : b;
  }
  return a > b ? a : b;
}

/**
 * @brief GridCollisionChecker that, when given a HeadingMap, answers from the map's layer for the
 *        pose's heading instead of the 2D costmap. With no HeadingMap it is the stock checker.
 *
 * The 2D costmap must still be set (setCostmap): A* takes its size and the obstacle heuristic
 * from it.
 */
class HeadingCollisionChecker : public nav2_smac_planner::GridCollisionChecker
{
public:
  HeadingCollisionChecker(std::vector<float> & angles, unsigned int n_search_bins)
  : nav2_smac_planner::GridCollisionChecker(nullptr, angles),
    n_search_bins_(n_search_bins)
  {
  }

  /// nullptr reverts to the stock 2D check. The map must outlive its use by the planner.
  void setHeadingMap(const HeadingMap * map, bool conservative)
  {
    heading_map_ = map;
    conservative_ = conservative;
  }

  using nav2_smac_planner::GridCollisionChecker::inCollision;

  bool inCollision(
    const float & x, const float & y, const float & angle_bin,
    const bool & traverse_unknown) override
  {
    if (!heading_map_) {
      return nav2_smac_planner::GridCollisionChecker::inCollision(
        x, y, angle_bin, traverse_unknown);
    }
    center_cost_ = static_cast<float>(lookup(x, y, angle_bin));
    if (center_cost_ == nav2_smac_planner::UNKNOWN_COST && traverse_unknown) {
      return false;
    }
    return center_cost_ >= nav2_smac_planner::INSCRIBED_COST;
  }

  /**
   * @brief Cost byte of the pose at continuous map coordinates (x, y) (cell i spans [i, i + 1),
   *        as worldToMapContinuous and getWorldCoords use) and search angle bin. Outside the map
   *        is lethal.
   */
  unsigned char lookup(float x, float y, float angle_bin) const
  {
    const HeadingMap & m = *heading_map_;
    if (!(x >= 0.0f) || !(y >= 0.0f)) {  // also rejects NaN
      return nav2_costmap_2d::LETHAL_OBSTACLE;
    }
    const auto mx = static_cast<unsigned int>(x);
    const auto my = static_cast<unsigned int>(y);
    if (mx >= m.size_x || my >= m.size_y) {
      return nav2_costmap_2d::LETHAL_OBSTACLE;
    }
    const unsigned char * c = m.cell(mx, my);
    const int nh = static_cast<int>(m.n_headings);

    // The search bin in units of map heading bins.
    float f = angle_bin / static_cast<float>(n_search_bins_) * static_cast<float>(nh);
    f -= std::floor(f / static_cast<float>(nh)) * static_cast<float>(nh);  // into [0, nh)

    const float lo = std::floor(f);
    const auto wrap = [nh](int h) {return ((h % nh) + nh) % nh;};
    if (!conservative_ || f - lo < 1e-3f || lo + 1.0f - f < 1e-3f) {
      return c[wrap(static_cast<int>(std::lround(f)))];
    }
    // Between two map headings: both must allow the pose.
    return worseCost(c[wrap(static_cast<int>(lo))], c[wrap(static_cast<int>(lo) + 1)]);
  }

private:
  const HeadingMap * heading_map_{nullptr};
  unsigned int n_search_bins_;
  bool conservative_{false};
};

}  // namespace smac_planner_node

#endif  // SMAC_PLANNER_NODE__HEADING_COLLISION_CHECKER_HPP_
