#pragma once
#include "igvc_rl/obstacle_detection.hpp"

namespace igvc::perception
{
struct GroundFilterConfig
{
    // Grade is rise / horizontal run. The band is measured perpendicular to the plane.
    double max_grade{0.25};
    double plane_band_m{0.062};
    double min_incline_grade{0.065};
    void validate() const;
};

struct GroundFilterResult
{
    std::vector<Point> obstacles;
    std::vector<Point> inclined_ground;
};

// leveled contains the same points rotated into a Z-up frame, still relative to the robot.
// ground_z is the expected ground level at the robot origin in those relative coordinates.
GroundFilterResult filter_ground_returns(
    const std::vector<Point> & robot_points, const std::vector<Point> & leveled,
    double ground_z, const DetectorConfig & detector, const GroundFilterConfig & terrain);
}  // namespace igvc::perception
