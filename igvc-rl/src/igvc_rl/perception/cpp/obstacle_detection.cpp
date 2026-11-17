#include "igvc_rl/obstacle_detection.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace igvc::perception
{
namespace
{
bool finite(const Point & p)
{
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
}
double distance_sq(const Point & a, const Point & b)
{
    const double x = a.x - b.x, y = a.y - b.y, z = a.z - b.z;
    return x * x + y * y + z * z;
}
// Double-precision balanced KD-tree. One neighborhood at a time; linear storage.
class RadiusIndex
{
public:
    explicit RadiusIndex(const std::vector<Point> & points)
        : points_(points), order_(points.size()), nodes_(points.size())
    {
        std::iota(order_.begin(), order_.end(), std::size_t{0});
        root_ = build(0, order_.size(), 0);
    }
    bool has_neighbors(std::size_t index, double radius_sq, std::size_t minimum) const
    {
        std::size_t count = 0;
        auto visitor = [&](std::size_t) {return ++count >= minimum;};
        visit(root_, points_[index], radius_sq, visitor);
        return count >= minimum;
    }
    void neighbors(std::size_t index, double radius_sq, std::vector<std::size_t> & result) const
    {
        result.clear();
        auto visitor = [&](std::size_t other) {result.push_back(other); return false;};
        visit(root_, points_[index], radius_sq, visitor);
    }
private:
    static constexpr std::size_t none = std::numeric_limits<std::size_t>::max();
    struct Node {std::size_t point, left, right, axis;};
    std::size_t build(std::size_t begin, std::size_t end, std::size_t depth)
    {
        if (begin == end) {return none;}
        const auto axis = depth % 3, mid = begin + (end - begin) / 2;
        std::nth_element(
            order_.begin() + begin, order_.begin() + mid, order_.begin() + end,
            [&](std::size_t a, std::size_t b) {
                if (points_[a][axis] == points_[b][axis]) {return a < b;}
                return points_[a][axis] < points_[b][axis];
            });
        nodes_[mid] = {order_[mid], build(begin, mid, depth + 1), build(mid + 1, end, depth + 1), axis};
        return mid;
    }
    template<typename Visitor>
    bool visit(std::size_t id, const Point & point, double radius_sq, Visitor & visitor) const
    {
        if (id == none) {return false;}
        const auto & node = nodes_[id];
        const auto & other = points_[node.point];
        if (distance_sq(point, other) <= radius_sq && visitor(node.point)) {return true;}
        const double delta = point[node.axis] - other[node.axis];
        const auto near = delta <= 0 ? node.left : node.right;
        const auto far = delta <= 0 ? node.right : node.left;
        if (visit(near, point, radius_sq, visitor)) {return true;}
        return delta * delta <= radius_sq && visit(far, point, radius_sq, visitor);
    }
    const std::vector<Point> & points_;
    std::vector<std::size_t> order_;
    std::vector<Node> nodes_;
    std::size_t root_;
};
}  // namespace
void DetectorConfig::validate() const
{
    if (!std::isfinite(max_distance_m) || !std::isfinite(min_distance_m) ||
        !std::isfinite(min_height_m) || !std::isfinite(dbscan_eps_m))
    {throw std::invalid_argument("Filter distances and DBSCAN radius must be finite");}
    if (min_distance_m < 0 || min_distance_m >= max_distance_m) {
        throw std::invalid_argument("Require 0 <= min_distance_m < max_distance_m");
    }
    if (height_axis != 'x' && height_axis != 'y' && height_axis != 'z') {
        throw std::invalid_argument("height_axis must be x, y or z");
    }
    if (dbscan_eps_m <= 0 || dbscan_min_samples == 0) {
        throw std::invalid_argument("Require positive DBSCAN radius and min_samples");
    }
}
std::vector<Point> filter_points(const std::vector<Point> & points, const DetectorConfig & config)
{
    config.validate();
    std::vector<Point> filtered;
    filtered.reserve(points.size());
    const double maximum = config.max_distance_m * config.max_distance_m;
    const double minimum = config.min_distance_m * config.min_distance_m;
    const auto axis = static_cast<std::size_t>(config.height_axis - 'x');
    for (const auto & p : points) {
        if (!finite(p)) {continue;}
        const double distance = distance_sq(p, {0, 0, 0});
        if (distance <= maximum && distance >= minimum && p[axis] >= config.min_height_m) {
            filtered.push_back(p);
        }
    }
    return filtered;
}
std::vector<std::int32_t> dbscan(
    const std::vector<Point> & points, double eps, std::size_t min_samples)
{
    if (!std::isfinite(eps) || eps <= 0 || min_samples == 0) {
        throw std::invalid_argument("Require positive finite eps and min_samples");
    }
    if (!std::all_of(points.begin(), points.end(), finite)) {
        throw std::invalid_argument("Expected finite XYZ points");
    }
    if (points.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("Too many points for int32 cluster labels");
    }
    std::vector<std::int32_t> labels(points.size(), -1);
    if (points.empty() || min_samples > points.size()) {return labels;}
    const RadiusIndex tree(points);
    const double radius_sq = eps * eps;
    std::vector<bool> core(points.size());
    for (std::size_t i = 0; i < points.size(); ++i) {
        core[i] = tree.has_neighbors(i, radius_sq, min_samples);
    }
    std::vector<std::size_t> pending, neighbors;
    std::int32_t cluster_id = 0;
    // Stable seed order preserves Python labels, including ambiguous border points.
    for (std::size_t seed = 0; seed < points.size(); ++seed) {
        if (!core[seed] || labels[seed] != -1) {continue;}
        labels[seed] = cluster_id;
        pending.push_back(seed);
        while (!pending.empty()) {
            const auto current = pending.back();
            pending.pop_back();
            tree.neighbors(current, radius_sq, neighbors);
            for (const auto other : neighbors) {
                if (labels[other] != -1) {continue;}
                labels[other] = cluster_id;
                if (core[other]) {pending.push_back(other);}
            }
        }
        ++cluster_id;
    }
    return labels;
}
Detection detect_obstacles(const std::vector<Point> & points, const DetectorConfig & config)
{
    auto filtered = filter_points(points, config);
    auto labels = dbscan(filtered, config.dbscan_eps_m, config.dbscan_min_samples);
    return {std::move(filtered), std::move(labels)};
}
}  // namespace igvc::perception
