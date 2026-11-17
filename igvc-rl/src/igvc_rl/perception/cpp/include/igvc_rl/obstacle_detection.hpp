#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace igvc::perception
{
struct Point
{
    double x, y, z;
    double operator[](std::size_t axis) const {return axis == 0 ? x : (axis == 1 ? y : z);}
};
struct DetectorConfig
{
    double max_distance_m{8.0}, min_distance_m{0.6};
    char height_axis{'z'};
    double min_height_m{-0.2}, dbscan_eps_m{0.35};
    std::size_t dbscan_min_samples{5};
    void validate() const;
};
struct Detection
{
    std::vector<Point> points;
    std::vector<std::int32_t> labels;
};
std::vector<Point> filter_points(const std::vector<Point> &, const DetectorConfig &);
std::vector<std::int32_t> dbscan(const std::vector<Point> &, double, std::size_t);
Detection detect_obstacles(const std::vector<Point> &, const DetectorConfig &);
}  // namespace igvc::perception
