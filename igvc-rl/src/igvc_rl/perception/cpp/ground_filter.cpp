#include "igvc_rl/ground_filter.hpp"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>

namespace igvc::perception
{
namespace
{
constexpr std::size_t ray_count = 160;
constexpr double pi = 3.14159265358979323846;
constexpr double range_bin_m = 0.10;
constexpr double seed_range_m = 1.80;
constexpr double max_return_gap_m = 2.30;
constexpr double seed_height_tolerance_m = 0.035;
constexpr double seed_band_m = 0.085;
constexpr double tile_size_m = 0.35;
constexpr std::array<double, 5> fit_radii_m{0.72, 1.0, 1.25, 1.6, 2.2};
constexpr double max_normal_variance = 0.0025;
constexpr double min_second_variance = 0.00010;
constexpr std::size_t min_fit_points = 6;
constexpr double incline_max_normal_variance = 0.00022;
constexpr double incline_min_horizontal_spread_m = 0.12;
constexpr double incline_min_vertical_spread_m = 0.012;
constexpr double incline_min_change_from_base_m = 0.045;
constexpr double footprint_inlier_band_m = 0.025;
constexpr double footprint_along_margin_m = 0.12;
constexpr double footprint_cross_margin_m = 0.28;

struct InclinePatch
{
    Eigen::Vector3d origin;
    Eigen::Vector3d normal;
    Eigen::Vector2d downslope;
    Eigen::Vector2d lower;
    Eigen::Vector2d upper;

    Eigen::Vector2d coordinates(const Eigen::Vector3d & point) const
    {
        const Eigen::Vector2d offset = point.head<2>() - origin.head<2>();
        return {downslope.dot(offset), -downslope.y() * offset.x() + downslope.x() * offset.y()};
    }

    bool contains(const Eigen::Vector3d & point, double band_m) const
    {
        const Eigen::Vector2d uv = coordinates(point);
        return (uv.array() >= lower.array()).all() && (uv.array() <= upper.array()).all() &&
               std::abs(normal.dot(point - origin)) <= band_m;
    }
};

bool finite(const Point & point)
{
    return std::isfinite(point.x) && std::isfinite(point.y) && std::isfinite(point.z);
}

Eigen::Vector3d vector(const Point & point)
{
    return {point.x, point.y, point.z};
}

using Tile = std::pair<int, int>;
Tile tile_for(const Point & point)
{
    return {static_cast<int>(std::floor(point.x / tile_size_m)),
        static_cast<int>(std::floor(point.y / tile_size_m))};
}

struct Sample
{
    std::size_t index;
    double range;
};

// Only use observations that continue from the level under the robot as plane-fit seeds.
// Offset the sectors on a second pass so boundaries do not cut a LiDAR return strip in two.
std::vector<bool> ground_seeds(
    const std::vector<Point> & points, const std::vector<std::size_t> & indices,
    double ground_z, double max_grade)
{
    std::vector<bool> seeds(points.size(), false);
    for (const double offset : {0.0, 0.5}) {
        std::array<std::vector<Sample>, ray_count> sectors;
        for (const auto index : indices) {
            const auto & point = points[index];
            const double angle = std::atan2(point.y, point.x) + 2 * pi;
            const auto sector = static_cast<std::size_t>(angle * ray_count / (2 * pi) + offset);
            sectors[sector % ray_count].push_back({index, std::hypot(point.x, point.y)});
        }
        for (auto & ray : sectors) {
            std::sort(ray.begin(), ray.end(), [](const Sample & a, const Sample & b) {
                return a.range < b.range;
            });
            double previous_range = 0;
            double previous_z = ground_z;
            bool established = false;
            for (auto first = ray.begin(); first != ray.end();) {
                const double bin_end = (std::floor(first->range / range_bin_m) + 1) * range_bin_m;
                auto last = first + 1;
                double lowest = points[first->index].z;
                double sum_range = first->range;
                while (last != ray.end() && last->range < bin_end) {
                    lowest = std::min(lowest, points[last->index].z);
                    sum_range += last->range;
                    ++last;
                }
                const double range = sum_range / static_cast<double>(last - first);
                const double gap = range - previous_range;
                const double allowed_gap = established ? max_return_gap_m : seed_range_m;
                if (gap <= allowed_gap &&
                    std::abs(lowest - previous_z) <= seed_height_tolerance_m + max_grade * gap)
                {
                    for (auto it = first; it != last; ++it) {
                        if (points[it->index].z <= lowest + seed_band_m) {
                            seeds[it->index] = true;
                        }
                    }
                    previous_z = lowest;
                    previous_range = range;
                    established = true;
                }
                first = last;
            }
        }
    }
    return seeds;
}
}  // namespace

void GroundFilterConfig::validate() const
{
    if (!std::isfinite(max_grade) || max_grade <= 0 || max_grade > 1 ||
        !std::isfinite(plane_band_m) || plane_band_m <= 0 || plane_band_m > 0.10 ||
        !std::isfinite(min_incline_grade) || min_incline_grade <= 0 || min_incline_grade > max_grade)
    {
        throw std::invalid_argument("Invalid ground grade range or plane distance tolerance");
    }
}

GroundFilterResult filter_ground_returns(
    const std::vector<Point> & robot_points, const std::vector<Point> & leveled,
    double ground_z, const DetectorConfig & detector, const GroundFilterConfig & terrain)
{
    detector.validate();
    terrain.validate();
    if (robot_points.size() != leveled.size() || !std::isfinite(ground_z) ||
        detector.height_axis != 'z' || detector.max_distance_m > 100.0)
    {
        throw std::invalid_argument("Ground filtering requires aligned Z-up points and bounded range");
    }

    std::vector<std::size_t> in_range;
    for (std::size_t i = 0; i < robot_points.size(); ++i) {
        if (!finite(robot_points[i]) || !finite(leveled[i])) {continue;}
        const double distance = vector(robot_points[i]).squaredNorm();
        if (vector(leveled[i]).squaredNorm() > 100.001 * 100.001) {continue;}
        if (distance >= detector.min_distance_m * detector.min_distance_m &&
            distance <= detector.max_distance_m * detector.max_distance_m)
        {
            in_range.push_back(i);
        }
    }
    const auto seeds = ground_seeds(leveled, in_range, ground_z, std::min(terrain.max_grade, 0.22));
    std::map<Tile, std::vector<std::size_t>> seed_tiles, candidate_tiles;
    for (const auto i : in_range) {
        const auto tile = tile_for(leveled[i]);
        if (seeds[i]) {seed_tiles[tile].push_back(i);}
        if (seeds[i] || robot_points[i].z >= detector.min_height_m) {
            candidate_tiles[tile].push_back(i);
        }
    }

    std::vector<bool> on_plane(robot_points.size(), false);
    std::vector<bool> inclined(robot_points.size(), false);
    std::vector<InclinePatch> incline_patches;
    const double min_normal_z = 1 / std::sqrt(1 + terrain.max_grade * terrain.max_grade);
    const int tile_reach = static_cast<int>(std::ceil(fit_radii_m.back() / tile_size_m));
    for (const auto & [tile, candidates] : candidate_tiles) {
        const Eigen::Vector2d tile_center(
            (tile.first + 0.5) * tile_size_m, (tile.second + 0.5) * tile_size_m);
        Eigen::Vector3d reference = Eigen::Vector3d::Zero();
        const auto own_seeds = seed_tiles.find(tile);
        if (own_seeds != seed_tiles.end()) {
            for (const auto i : own_seeds->second) {reference += vector(leveled[i]);}
            reference /= static_cast<double>(own_seeds->second.size());
        } else {
            // A return can be supported by a measured surface in an adjacent tile.
            // Never use the elevation of an untrusted return to start that fit.
            double nearest_sq = 0.50 * 0.50;
            bool found_seed = false;
            for (int x = tile.first - 2; x <= tile.first + 2; ++x) {
                for (int y = tile.second - 2; y <= tile.second + 2; ++y) {
                    const auto tile_seeds = seed_tiles.find({x, y});
                    if (tile_seeds == seed_tiles.end()) {continue;}
                    for (const auto i : tile_seeds->second) {
                        const auto sample = vector(leveled[i]);
                        const double separation_sq = (sample.head<2>() - tile_center).squaredNorm();
                        if (separation_sq < nearest_sq) {
                            nearest_sq = separation_sq;
                            reference = sample;
                            found_seed = true;
                        }
                    }
                }
            }
            if (!found_seed) {continue;}
        }

        struct Neighbor {Eigen::Vector3d point; double tile_distance_sq;};
        std::vector<Neighbor> neighbors;
        for (int x = tile.first - tile_reach; x <= tile.first + tile_reach; ++x) {
            for (int y = tile.second - tile_reach; y <= tile.second + tile_reach; ++y) {
                const auto found = seed_tiles.find({x, y});
                if (found == seed_tiles.end()) {continue;}
                for (const auto i : found->second) {
                    const auto point = vector(leveled[i]);
                    const double tile_distance_sq = (point.head<2>() - tile_center).squaredNorm();
                    const double separation = (point - reference).head<2>().norm();
                    // Separate a ramp patch from adjacent lower ground or from an isolated top.
                    if (tile_distance_sq <= fit_radii_m.back() * fit_radii_m.back() &&
                        std::abs(point.z() - reference.z()) <= terrain.max_grade * separation + 0.045)
                    {
                        neighbors.push_back({point, tile_distance_sq});
                    }
                }
            }
        }

        for (const double radius : fit_radii_m) {
            Eigen::Vector3d sum = Eigen::Vector3d::Zero();
            Eigen::Matrix3d sum_outer = Eigen::Matrix3d::Zero();
            std::size_t count = 0;
            for (const auto & sample : neighbors) {
                if (sample.tile_distance_sq > radius * radius) {continue;}
                sum += sample.point;
                sum_outer.noalias() += sample.point * sample.point.transpose();
                ++count;
            }
            if (count < min_fit_points) {continue;}
            const auto mean = (sum / static_cast<double>(count)).eval();
            const Eigen::Matrix3d covariance = sum_outer / static_cast<double>(count) -
                mean * mean.transpose();
            const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> fit(covariance);
            if (fit.info() != Eigen::Success || fit.eigenvalues()[1] < min_second_variance ||
                fit.eigenvalues()[0] > max_normal_variance ||
                fit.eigenvalues()[1] < 4 * fit.eigenvalues()[0])
            {
                continue;
            }
            const auto normal = fit.eigenvectors().col(0);
            if (std::abs(normal.z()) < min_normal_z) {continue;}
            const double slope_horizontal = normal.head<2>().norm();
            const double grade = slope_horizontal / std::abs(normal.z());
            bool supported_incline = false;
            if (grade >= terrain.min_incline_grade) {
                const Eigen::Vector2d direction = normal.head<2>() / slope_horizontal;
                const double variance_along_slope =
                    direction.dot(covariance.topLeftCorner<2, 2>() * direction);
                // A narrow curved scan line can be good enough to suppress ground,
                // while its apparent grade is dominated by measurement noise.
                supported_incline = fit.eigenvalues()[0] <= incline_max_normal_variance &&
                    variance_along_slope >=
                    incline_min_horizontal_spread_m * incline_min_horizontal_spread_m &&
                    grade * grade * variance_along_slope >=
                    incline_min_vertical_spread_m * incline_min_vertical_spread_m;
                if (supported_incline && std::abs(mean.z() - ground_z) >=
                    incline_min_change_from_base_m)
                {
                    InclinePatch patch{
                        mean, normal, direction,
                        Eigen::Vector2d::Constant(std::numeric_limits<double>::infinity()),
                        Eigen::Vector2d::Constant(-std::numeric_limits<double>::infinity())};
                    std::size_t support_count = 0;
                    for (const auto & sample : neighbors) {
                        if (sample.tile_distance_sq > radius * radius ||
                            std::abs(normal.dot(sample.point - mean)) > footprint_inlier_band_m)
                        {
                            continue;
                        }
                        const auto uv = patch.coordinates(sample.point);
                        patch.lower = patch.lower.cwiseMin(uv);
                        patch.upper = patch.upper.cwiseMax(uv);
                        ++support_count;
                    }
                    if (support_count >= min_fit_points) {
                        const Eigen::Vector2d margin(footprint_along_margin_m, footprint_cross_margin_m);
                        patch.lower -= margin;
                        patch.upper += margin;
                        incline_patches.push_back(patch);
                    }
                }
            }
            bool all_on_plane = true;
            for (const auto i : candidates) {
                if (!on_plane[i] &&
                    std::abs(normal.dot(vector(leveled[i]) - mean)) <= terrain.plane_band_m)
                {
                    on_plane[i] = true;
                    inclined[i] = supported_incline &&
                        std::abs(leveled[i].z - ground_z) >= incline_min_change_from_base_m;
                }
                all_on_plane = all_on_plane && on_plane[i];
            }
            if (all_on_plane) {break;}
        }
    }

    GroundFilterResult result;
    for (const auto i : in_range) {
        if (robot_points[i].z >= detector.min_height_m && !on_plane[i]) {
            // Carry a measured plane across sparse scan strips. The footprint limits
            // extrapolation, and each return still has to agree with the surface height.
            const auto point = vector(leveled[i]);
            const bool continues_incline = std::any_of(
                incline_patches.begin(), incline_patches.end(), [&](const auto & patch) {
                    return patch.contains(point, terrain.plane_band_m);
                });
            if (continues_incline) {
                inclined[i] = std::abs(leveled[i].z - ground_z) >= incline_min_change_from_base_m;
            } else {
                result.obstacles.push_back(robot_points[i]);
            }
        }
        if (inclined[i]) {result.inclined_ground.push_back(robot_points[i]);}
    }
    return result;
}
}  // namespace igvc::perception
