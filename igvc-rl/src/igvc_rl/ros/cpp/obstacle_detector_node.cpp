#include "igvc_rl/obstacle_detection.hpp"
#include "igvc_rl/ground_filter.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <geometry_msgs/msg/point.hpp>
#include <rcl_interfaces/msg/parameter_descriptor.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/point_field.hpp>
#include <std_msgs/msg/header.hpp>
#include <std_msgs/msg/string.hpp>
#include <tf2/LinearMath/Matrix3x3.hpp>
#include <tf2/LinearMath/Quaternion.hpp>
#include <tf2/LinearMath/Vector3.hpp>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/transform_listener.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

namespace
{
using igvc::perception::Point;
using Cloud = sensor_msgs::msg::PointCloud2;
using Field = sensor_msgs::msg::PointField;
using Header = std_msgs::msg::Header;
using Marker = visualization_msgs::msg::Marker;
using Markers = visualization_msgs::msg::MarkerArray;
using Steady = std::chrono::steady_clock;
constexpr std::array<std::array<std::uint32_t, 3>, 6> palette{{
    {{255, 64, 64}}, {{255, 220, 40}}, {{30, 220, 255}},
    {{255, 80, 220}}, {{100, 255, 80}}, {{255, 150, 40}}
}};
bool host_big_endian()
{
    const std::uint16_t test = 1;
    return *reinterpret_cast<const std::uint8_t *>(&test) == 0;
}
template<typename T>
T load(const std::uint8_t * source, bool big_endian)
{
    std::array<std::uint8_t, sizeof(T)> bytes;
    std::copy_n(source, sizeof(T), bytes.begin());
    if (big_endian != host_big_endian()) {std::reverse(bytes.begin(), bytes.end());}
    T value;
    std::memcpy(&value, bytes.data(), sizeof(T));
    return value;
}
template<typename T>
void store(std::uint8_t * destination, T value)
{
    std::array<std::uint8_t, sizeof(T)> bytes;
    std::memcpy(bytes.data(), &value, sizeof(T));
    if (host_big_endian()) {std::reverse(bytes.begin(), bytes.end());}
    std::copy(bytes.begin(), bytes.end(), destination);
}
std::size_t field_size(std::uint8_t type)
{
    switch (type) {
        case Field::INT8: case Field::UINT8: return 1;
        case Field::INT16: case Field::UINT16: return 2;
        case Field::INT32: case Field::UINT32: case Field::FLOAT32: return 4;
        case Field::FLOAT64: return 8;
        default: throw std::invalid_argument("Unsupported XYZ datatype");
    }
}
double coordinate(const std::uint8_t * point, const Field & field, bool big)
{
    const auto * data = point + field.offset;
    switch (field.datatype) {
        case Field::INT8: return load<std::int8_t>(data, big);
        case Field::UINT8: return load<std::uint8_t>(data, big);
        case Field::INT16: return load<std::int16_t>(data, big);
        case Field::UINT16: return load<std::uint16_t>(data, big);
        case Field::INT32: return load<std::int32_t>(data, big);
        case Field::UINT32: return load<std::uint32_t>(data, big);
        case Field::FLOAT32: return load<float>(data, big);
        case Field::FLOAT64: return load<double>(data, big);
        default: throw std::invalid_argument("Unsupported XYZ datatype");
    }
}
std::vector<Point> decode(const Cloud & cloud)
{
    if (cloud.point_step == 0 ||
        cloud.row_step < static_cast<std::uint64_t>(cloud.width) * cloud.point_step ||
        cloud.data.size() != static_cast<std::uint64_t>(cloud.height) * cloud.row_step)
    {throw std::invalid_argument("Invalid point-cloud strides or byte length");}
    std::array<Field, 3> xyz;
    const std::array<std::string, 3> names{"x", "y", "z"};
    for (std::size_t i = 0; i < names.size(); ++i) {
        const auto it = std::find_if(
            cloud.fields.begin(), cloud.fields.end(), [&](const Field & f) {return f.name == names[i];});
        if (it == cloud.fields.end() || it->count != 1) {
            throw std::invalid_argument("Point cloud must contain scalar x, y and z");
        }
        const auto bytes = field_size(it->datatype);
        if (it->offset > cloud.point_step || bytes > cloud.point_step - it->offset) {
            throw std::invalid_argument("XYZ field exceeds point_step");
        }
        xyz[i] = *it;
    }
    std::vector<Point> points;
    points.reserve(static_cast<std::size_t>(cloud.width) * cloud.height);
    for (std::size_t row = 0; row < cloud.height; ++row) {
        for (std::size_t col = 0; col < cloud.width; ++col) {
            const auto * data = cloud.data.data() + row * cloud.row_step + col * cloud.point_step;
            points.push_back({coordinate(data, xyz[0], cloud.is_bigendian),
                coordinate(data, xyz[1], cloud.is_bigendian), coordinate(data, xyz[2], cloud.is_bigendian)});
        }
    }
    return points;
}
void transform_points(std::vector<Point> & points, const geometry_msgs::msg::Transform & transform)
{
    const auto & q = transform.rotation;
    const auto & t = transform.translation;
    tf2::Quaternion rotation(q.x, q.y, q.z, q.w);
    const double norm_sq = rotation.length2();
    if (!std::isfinite(norm_sq) || norm_sq <= 0 ||
        !std::isfinite(t.x) || !std::isfinite(t.y) || !std::isfinite(t.z))
    {throw std::invalid_argument("Invalid cloud transform");}
    rotation.normalize();
    const tf2::Matrix3x3 matrix(rotation);
    for (auto & point : points) {
        const auto p = matrix * tf2::Vector3(point.x, point.y, point.z);
        point = {p.x() + t.x, p.y() + t.y, p.z() + t.z};
    }
}
Field field(const std::string & name, std::uint32_t offset, std::uint8_t type)
{
    Field result;
    result.name = name; result.offset = offset; result.datatype = type; result.count = 1;
    return result;
}
Cloud make_cloud(const Header & header, std::size_t count, bool colored)
{
    Cloud result;
    result.header = header;
    result.height = 1;
    result.point_step = colored ? 20 : 12;
    if (count > std::numeric_limits<std::uint32_t>::max() / result.point_step) {
        throw std::invalid_argument("Output cloud exceeds uint32 row_step");
    }
    result.width = static_cast<std::uint32_t>(count);
    result.row_step = result.width * result.point_step;
    result.is_bigendian = false;
    result.is_dense = false;
    result.fields = {field("x", 0, Field::FLOAT32), field("y", 4, Field::FLOAT32),
        field("z", 8, Field::FLOAT32)};
    if (colored) {
        result.fields.push_back(field("rgb", 12, Field::UINT32));
        result.fields.push_back(field("label", 16, Field::UINT32));
    }
    result.data.resize(result.row_step);
    return result;
}
void store_xyz(Cloud & cloud, std::size_t index, const Point & point)
{
    auto * data = cloud.data.data() + index * cloud.point_step;
    store(data, static_cast<float>(point.x));
    store(data + 4, static_cast<float>(point.y));
    store(data + 8, static_cast<float>(point.z));
}
geometry_msgs::msg::Point ros_point(const Point & p)
{
    geometry_msgs::msg::Point point;
    point.x = p.x; point.y = p.y; point.z = p.z;
    return point;
}
std::string escape_json(const std::string & value)
{
    std::ostringstream out;
    for (const unsigned char c : value) {
        if (c == '"' || c == '\\') {out << '\\' << c;}
        else if (c < 0x20) {out << "\\u00" << std::hex << std::setw(2) << std::setfill('0') << int(c);}
        else {out << c;}
    }
    return out.str();
}
class ObstacleDetector : public rclcpp::Node
{
public:
    ObstacleDetector() : Node("obstacle_detector"), throttle_clock_(RCL_STEADY_TIME)
    {
        rcl_interfaces::msg::ParameterDescriptor descriptor;
        descriptor.read_only = true;
        const auto number = [&](const std::string & name, double value) {
            return declare_parameter<double>(name, value, descriptor);
        };
        config_.max_distance_m = number("max_distance_m", 8.0);
        config_.min_distance_m = number("min_distance_m", 0.6);
        config_.min_height_m = number("min_height_m", -0.2);
        config_.dbscan_eps_m = number("dbscan_eps_m", 0.35);
        const auto samples = declare_parameter<std::int64_t>("dbscan_min_samples", 5, descriptor);
        if (samples < 1) {throw std::invalid_argument("dbscan_min_samples must be positive");}
        config_.dbscan_min_samples = static_cast<std::size_t>(samples);
        const auto axis = declare_parameter<std::string>("height_axis", "z", descriptor);
        if (axis.size() != 1) {throw std::invalid_argument("height_axis must be x, y or z");}
        config_.height_axis = axis[0];
        config_.validate();
        target_frame_ = declare_parameter<std::string>("target_frame", "base_link", descriptor);
        const auto input = declare_parameter<std::string>("input_topic", "/lidar/points", descriptor);
        ground_fixed_frame_ = declare_parameter<std::string>("ground_fixed_frame", "", descriptor);
        ground_base_height_ = number("ground_base_height_m", 0.30);
        ground_config_.max_grade = number("ground_max_grade", 0.25);
        ground_config_.min_incline_grade = number("ground_min_incline_grade", 0.065);
        ground_config_.plane_band_m = number("ground_plane_band_m", 0.062);
        if (!ground_fixed_frame_.empty()) {
            ground_config_.validate();
            if (!std::isfinite(ground_base_height_) || ground_base_height_ <= 0 ||
                config_.height_axis != 'z' || config_.max_distance_m > 100.0)
            {
                throw std::invalid_argument("Ground filtering requires Z-up, a positive base height and range at most 100 m");
            }
        }
        const double rate = number("max_processing_hz", 5.0);
        stale_timeout_ = number("stale_timeout_sec", 1.5);
        if (target_frame_.empty() || input.empty() || !std::isfinite(rate) || rate <= 0 ||
            !std::isfinite(stale_timeout_) || stale_timeout_ <= 0)
        {throw std::invalid_argument("Require frames/topics and positive finite rate/timeout");}
        const double seconds = 1.0 / rate;
        if (seconds < 1e-9 || seconds >= 9e9) {
            throw std::invalid_argument("Processing period is outside nanosecond timer range");
        }
        buffer_ = std::make_unique<tf2_ros::Buffer>(get_clock());
        listener_ = std::make_unique<tf2_ros::TransformListener>(*buffer_, this, false);
        const auto qos = rclcpp::QoS(rclcpp::KeepLast(1)).best_effort();
        filtered_pub_ = create_publisher<Cloud>("/obstacles/filtered", qos);
        cluster_pub_ = create_publisher<Cloud>("/obstacles/clusters", qos);
        incline_pub_ = create_publisher<Cloud>("/terrain/inclined_ground", qos);
        marker_pub_ = create_publisher<Markers>("/obstacles/markers", 1);
        status_pub_ = create_publisher<std_msgs::msg::String>("/obstacles/status", 1);
        subscription_ = create_subscription<Cloud>(input, qos, [this](Cloud::ConstSharedPtr cloud) {
                latest_ = std::move(cloud);
                received_at_ = Steady::now();
            });
        timer_ = create_wall_timer(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double>(seconds)),
            std::bind(&ObstacleDetector::process, this));
        if (!ground_fixed_frame_.empty()) {
            RCLCPP_INFO(get_logger(), "Local PCA ground filtering enabled, level frame: %s",
                ground_fixed_frame_.c_str());
        }
        RCLCPP_INFO(get_logger(), "C++ DBSCAN: %s in %s, %.3f–%.3f m, %c >= %.3f m",
            input.c_str(), target_frame_.c_str(), config_.min_distance_m,
            config_.max_distance_m, config_.height_axis, config_.min_height_m);
    }
private:
    void publish(const Header & header, const igvc::perception::Detection & detection,
        const std::string & state, double elapsed_ms = 0,
        const std::vector<Point> & inclined_ground = {})
    {
        const auto & points = detection.points;
        const auto & labels = detection.labels;
        const auto count = static_cast<std::size_t>(std::count_if(
                labels.begin(), labels.end(), [](std::int32_t label) {return label >= 0;}));
        auto filtered = make_cloud(header, points.size(), false);
        auto clusters = make_cloud(header, count, true);
        std::size_t output = 0, cluster_count = 0;
        for (std::size_t i = 0; i < points.size(); ++i) {
            store_xyz(filtered, i, points[i]);
            if (labels[i] < 0) {continue;}
            const auto label = static_cast<std::uint32_t>(labels[i]);
            const auto & rgb = palette[label % palette.size()];
            store_xyz(clusters, output, points[i]);
            auto * data = clusters.data.data() + output++ * clusters.point_step;
            store(data + 12, (rgb[0] << 16) | (rgb[1] << 8) | rgb[2]);
            store(data + 16, label);
            cluster_count = std::max(cluster_count, static_cast<std::size_t>(label) + 1);
        }
        Markers markers;
        Marker clear;
        clear.header = header; clear.action = Marker::DELETEALL;
        markers.markers.push_back(clear);
        struct Bounds
        {
            Point low{INFINITY, INFINITY, INFINITY}, high{-INFINITY, -INFINITY, -INFINITY};
            std::size_t count{0};
        };
        std::vector<Bounds> bounds(cluster_count);
        for (std::size_t i = 0; i < points.size(); ++i) {
            if (labels[i] < 0) {continue;}
            auto & b = bounds[labels[i]];
            const auto & p = points[i];
            b.low = {std::min(b.low.x, p.x), std::min(b.low.y, p.y), std::min(b.low.z, p.z)};
            b.high = {std::max(b.high.x, p.x), std::max(b.high.y, p.y), std::max(b.high.z, p.z)};
            ++b.count;
        }
        for (std::size_t label = 0; label < bounds.size(); ++label) {
            const auto & b = bounds[label];
            const Point low{b.low.x - 0.025, b.low.y - 0.025, b.low.z - 0.025};
            const Point high{b.high.x + 0.025, b.high.y + 0.025, b.high.z + 0.025};
            Marker box;
            box.header = header; box.ns = "obstacle_boxes"; box.id = static_cast<std::int32_t>(label);
            box.type = Marker::LINE_LIST; box.action = Marker::ADD;
            box.pose.orientation.w = 1; box.scale.x = 0.035;
            const auto & rgb = palette[label % palette.size()];
            box.color.r = rgb[0] / 255.0F; box.color.g = rgb[1] / 255.0F; box.color.b = rgb[2] / 255.0F;
            box.color.a = 1; box.lifetime.sec = 1;
            std::array<Point, 8> corners;
            for (std::size_t i = 0; i < corners.size(); ++i) {
                corners[i] = {i & 4 ? high.x : low.x, i & 2 ? high.y : low.y, i & 1 ? high.z : low.z};
            }
            for (std::size_t i = 0; i < corners.size(); ++i) {
                for (std::size_t axis = 0; axis < 3; ++axis) {
                    const auto j = i ^ (std::size_t{1} << axis);
                    if (i < j) {
                        box.points.push_back(ros_point(corners[i])); box.points.push_back(ros_point(corners[j]));
                    }
                }
            }
            Marker text;
            text.header = header; text.ns = "obstacle_labels"; text.id = box.id;
            text.type = Marker::TEXT_VIEW_FACING; text.action = Marker::ADD; text.pose.orientation.w = 1;
            text.pose.position = ros_point({(low.x + high.x) / 2, (low.y + high.y) / 2, high.z + 0.2});
            text.scale.z = 0.2; text.color.r = text.color.g = text.color.b = text.color.a = 1;
            text.lifetime.sec = 1;
            text.text = "Obstacle " + std::to_string(label + 1) + " (" + std::to_string(b.count) + " pts)";
            markers.markers.push_back(std::move(box)); markers.markers.push_back(std::move(text));
        }
        auto incline = make_cloud(header, inclined_ground.size(), false);
        for (std::size_t i = 0; i < inclined_ground.size(); ++i) {
            store_xyz(incline, i, inclined_ground[i]);
        }
        incline_pub_->publish(std::move(incline));
        std::ostringstream json;
        json.imbue(std::locale::classic());
        json << std::setprecision(17) << "{\"state\":\"" << state << "\",\"frame_id\":\""
             << escape_json(header.frame_id) << "\",\"stamp_sec\":"
             << header.stamp.sec + header.stamp.nanosec / 1e9
             << ",\"filtered_points\":" << points.size() << ",\"clustered_points\":" << count
             << ",\"noise_points\":" << points.size() - count << ",\"clusters\":" << cluster_count
             << ",\"inclined_ground_points\":" << inclined_ground.size()
             << ",\"processing_ms\":" << elapsed_ms << "}";
        std_msgs::msg::String status; status.data = json.str();
        filtered_pub_->publish(std::move(filtered)); cluster_pub_->publish(std::move(clusters));
        marker_pub_->publish(std::move(markers)); status_pub_->publish(std::move(status));
    }
    void clear(const Header & header, const std::string & state)
    {
        publish(header, {}, state);
        cleared_ = true;
    }
    void process()
    {
        if (!received_at_) {return;}
        if (std::chrono::duration<double>(Steady::now() - *received_at_).count() > stale_timeout_) {
            latest_.reset();
            if (!cleared_) {
                Header header; header.frame_id = target_frame_; header.stamp = now();
                clear(header, "stale_input");
            }
            return;
        }
        if (!latest_) {return;}
        const auto cloud = latest_;
        Header header = cloud->header; header.frame_id = target_frame_;
        const auto started = Steady::now();
        igvc::perception::Detection detection;
        std::vector<Point> inclined_ground;
        try {
            if (cloud->header.frame_id.empty()) {throw std::invalid_argument("Input cloud has no frame_id");}
            auto points = decode(*cloud);
            if (cloud->header.frame_id != target_frame_) {
                const auto transform = buffer_->lookupTransform(
                    target_frame_, cloud->header.frame_id, rclcpp::Time(cloud->header.stamp));
                transform_points(points, transform.transform);
            }
            if (ground_fixed_frame_.empty()) {
                detection = igvc::perception::detect_obstacles(points, config_);
            } else {
                auto rotation = buffer_->lookupTransform(
                    ground_fixed_frame_, target_frame_, rclcpp::Time(cloud->header.stamp)).transform;
                rotation.translation.x = 0.0;
                rotation.translation.y = 0.0;
                rotation.translation.z = 0.0;
                auto leveled = points;
                transform_points(leveled, rotation);
                auto ground = igvc::perception::filter_ground_returns(
                    points, leveled, -ground_base_height_, config_, ground_config_);
                detection.points = std::move(ground.obstacles);
                inclined_ground = std::move(ground.inclined_ground);
                detection.labels = igvc::perception::dbscan(
                    detection.points, config_.dbscan_eps_m, config_.dbscan_min_samples);
            }
        } catch (const tf2::TransformException & error) {
            RCLCPP_WARN_THROTTLE(get_logger(), throttle_clock_, 5000, "Waiting for cloud TF: %s", error.what());
            if (!cleared_) {clear(header, "waiting_for_tf");}
            return;
        } catch (const std::exception & error) {
            RCLCPP_WARN_THROTTLE(get_logger(), throttle_clock_, 5000, "Rejected cloud: %s", error.what());
            latest_.reset(); clear(header, "invalid_input");
            return;
        }
        latest_.reset();
        publish(header, detection, "ok",
            std::chrono::duration<double, std::milli>(Steady::now() - started).count(), inclined_ground);
        cleared_ = false;
    }
    igvc::perception::DetectorConfig config_;
    igvc::perception::GroundFilterConfig ground_config_;
    std::string target_frame_, ground_fixed_frame_;
    double ground_base_height_;
    double stale_timeout_;
    std::unique_ptr<tf2_ros::Buffer> buffer_;
    std::unique_ptr<tf2_ros::TransformListener> listener_;
    rclcpp::Clock throttle_clock_;
    Cloud::ConstSharedPtr latest_;
    std::optional<Steady::time_point> received_at_;
    bool cleared_{true};
    rclcpp::Publisher<Cloud>::SharedPtr filtered_pub_, cluster_pub_, incline_pub_;
    rclcpp::Publisher<Markers>::SharedPtr marker_pub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
    rclcpp::Subscription<Cloud>::SharedPtr subscription_;
    rclcpp::TimerBase::SharedPtr timer_;
};
}  // namespace
int main(int argc, char ** argv)
{
    rclcpp::init(argc, argv);
    int result = 0;
    try {rclcpp::spin(std::make_shared<ObstacleDetector>());}
    catch (const std::exception & error) {
        std::cerr << "obstacle_detector: " << error.what() << '\n'; result = 1;
    }
    rclcpp::shutdown();
    return result;
}
