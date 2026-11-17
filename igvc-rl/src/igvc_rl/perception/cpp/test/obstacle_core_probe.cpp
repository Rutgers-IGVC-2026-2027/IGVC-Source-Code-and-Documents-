// Test-only adapter for comparison with the Python/SciPy reference.
#include "igvc_rl/obstacle_detection.hpp"
#include "igvc_rl/ground_filter.hpp"
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>
double number()
{
    std::string token;
    if (!(std::cin >> token)) {throw std::runtime_error("Missing coordinate");}
    return std::stod(token);
}
int main(int argc, char ** argv)
{
    try {
        igvc::perception::DetectorConfig config;
        config.max_distance_m = number(); config.min_distance_m = number();
        std::cin >> config.height_axis;
        config.min_height_m = number(); config.dbscan_eps_m = number();
        long long minimum;
        std::size_t count;
        if (!(std::cin >> minimum >> count) || minimum < 1) {
            throw std::invalid_argument("Invalid configuration");
        }
        config.dbscan_min_samples = static_cast<std::size_t>(minimum);
        std::vector<igvc::perception::Point> points;
        for (std::size_t i = 0; i < count; ++i) {points.push_back({number(), number(), number()});}
        igvc::perception::Detection detection;
        if (argc == 2 && (std::string(argv[1]) == "--terrain" ||
            std::string(argv[1]) == "--inclines"))
        {
            const double ground_z = number();
            std::vector<igvc::perception::Point> leveled;
            for (std::size_t i = 0; i < count; ++i) {
                leveled.push_back({number(), number(), number()});
            }
            auto ground = igvc::perception::filter_ground_returns(
                points, leveled, ground_z, config, {});
            if (std::string(argv[1]) == "--inclines") {
                detection.points = std::move(ground.inclined_ground);
                detection.labels.assign(detection.points.size(), 0);
            } else {
                detection.points = std::move(ground.obstacles);
                detection.labels = igvc::perception::dbscan(
                    detection.points, config.dbscan_eps_m, config.dbscan_min_samples);
            }
        } else {
            detection = igvc::perception::detect_obstacles(points, config);
        }
        std::cout << std::setprecision(17) << detection.points.size() << '\n';
        for (std::size_t i = 0; i < detection.points.size(); ++i) {
            const auto & p = detection.points[i];
            std::cout << p.x << ' ' << p.y << ' ' << p.z << ' ' << detection.labels[i] << '\n';
        }
    } catch (const std::exception & error) {std::cerr << error.what() << '\n'; return 1;}
}
