#include "c5e_hardware_interface.hpp"
#include "hardware_interface/types/hardware_interface_type_values.hpp"
#include "pluginlib/class_list_macros.hpp"
#include <algorithm>
#include <limits>

namespace motor_driver {
using Callback = hardware_interface::CallbackReturn;
using Return = hardware_interface::return_type;
namespace {
const std::array<motorSide, 2> sides{motorSide::Left, motorSide::Right};
double positiveParameter(const std::unordered_map<std::string, std::string>& values,
                         const std::string& name, double fallback) {
    const auto found = values.find(name);
    if (found == values.end()) return fallback;
    std::size_t consumed = 0;
    const double value = std::stod(found->second, &consumed);
    if (consumed != found->second.size() || !std::isfinite(value) || value <= 0)
        throw std::invalid_argument(name + " must be finite and positive.");
    return value;
}
std::uint32_t serialParameter(const std::unordered_map<std::string, std::string>& values,
                              const std::string& name, std::uint32_t fallback) {
    const auto found = values.find(name);
    if (found == values.end()) return fallback;
    std::size_t consumed = 0;
    const auto value = std::stoull(found->second, &consumed, 16);
    if (consumed != found->second.size() || value == 0 || value > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument(name + " must be a hexadecimal 32-bit serial number.");
    return static_cast<std::uint32_t>(value);
}
} // namespace

C5eHardwareInterface::~C5eHardwareInterface() { (void)stopDrives(); release(); }
void C5eHardwareInterface::report(const std::exception& error) const {
    RCLCPP_ERROR(rclcpp::get_logger("motor_driver"), "%s", error.what());
}

Callback C5eHardwareInterface::on_init(const hardware_interface::HardwareComponentInterfaceParams& params) {
    if (SystemInterface::on_init(params) != Callback::SUCCESS) return Callback::ERROR;
    try {
        const auto& info = params.hardware_info;
        if (info.joints.size() != 2) throw std::invalid_argument("C5-E hardware requires exactly two wheel joints.");
        leftSerial_ = serialParameter(info.hardware_parameters, "left_serial", leftSerial_);
        rightSerial_ = serialParameter(info.hardware_parameters, "right_serial", rightSerial_);
        if (leftSerial_ == rightSerial_) throw std::invalid_argument("Motor serial numbers must differ.");
        const auto motion = info.hardware_parameters.find("allow_motion");
        if (motion != info.hardware_parameters.end()) {
            if (motion->second != "true" && motion->second != "false") throw std::invalid_argument("allow_motion must be true or false.");
            allowMotion_ = motion->second == "true";
        }
        const auto left = info.hardware_parameters.find("left_joint");
        const auto right = info.hardware_parameters.find("right_joint");
        joints_[0] = left == info.hardware_parameters.end() ? "left_wheel_joint" : left->second;
        joints_[1] = right == info.hardware_parameters.end() ? "right_wheel_joint" : right->second;
        if (joints_[0] == joints_[1]) throw std::invalid_argument("Wheel joint names must differ.");
        for (std::size_t i = 0; i < 2; ++i) {
            const auto joint = std::find_if(info.joints.begin(), info.joints.end(),
                [&](const auto& entry) { return entry.name == joints_[i]; });
            if (joint == info.joints.end()) throw std::invalid_argument("Missing configured wheel joint: " + joints_[i]);
            if (joint->command_interfaces.size() != 1 || joint->command_interfaces[0].name != "velocity")
                throw std::invalid_argument("Each wheel requires exactly one velocity command interface.");
            if (joint->state_interfaces.size() != 2 ||
                std::none_of(joint->state_interfaces.begin(), joint->state_interfaces.end(), [](const auto& s) { return s.name == "position"; }) ||
                std::none_of(joint->state_interfaces.begin(), joint->state_interfaces.end(), [](const auto& s) { return s.name == "velocity"; }))
                throw std::invalid_argument("Each wheel requires position and velocity state interfaces.");
            gear_[i] = positiveParameter(joint->parameters, "gear_ratio", 1);
            motorRpmLimit_[i] = positiveParameter(joint->parameters, "max_motor_rpm", 350);
            const auto direction = joint->parameters.find("direction");
            if (direction != joint->parameters.end()) {
                if (direction->second != "1" && direction->second != "-1") throw std::invalid_argument("Joint direction must be 1 or -1.");
                direction_[i] = direction->second == "1" ? 1 : -1;
            }
        }
        return Callback::SUCCESS;
    } catch (const std::exception& error) { report(error); return Callback::ERROR; }
}

std::vector<hardware_interface::StateInterface::ConstSharedPtr> C5eHardwareInterface::on_export_state_interfaces() {
    return SystemInterface::on_export_state_interfaces();
}
std::vector<hardware_interface::CommandInterface::SharedPtr> C5eHardwareInterface::on_export_command_interfaces() {
    return SystemInterface::on_export_command_interfaces();
}
std::unique_ptr<motorManager> C5eHardwareInterface::createMotorManager(std::uint32_t left, std::uint32_t right) {
    return std::make_unique<motorManager>(left, right);
}

Callback C5eHardwareInterface::on_configure(const rclcpp_lifecycle::State&) {
    if (configured_) return Callback::ERROR;
    try {
        manager_ = createMotorManager(leftSerial_, rightSerial_);
        const auto connected = manager_->connectMotors();
        if (!connected.ok || connected.state != motorConnectionState::Both)
            throw std::runtime_error("Both motors must connect: " + connected.error);
        for (std::size_t i = 0; i < 2; ++i) {
            objects_[i] = std::make_unique<c5e::C5eObjects>(*manager_, sides[i]);
            objects_[i]->validateVelocityUnits();
            positionScale_[i] = objects_[i]->positionRadiansPerUnit() * direction_[i] / gear_[i];
            previousRaw_[i] = objects_[i]->position();
            unwrapped_[i] = previousRaw_[i];
            set_state(joints_[i] + "/position", double(unwrapped_[i]) * positionScale_[i]);
            set_state(joints_[i] + "/velocity", objects_[i]->velocity() * c5e::Pi / 30 * direction_[i] / gear_[i]);
            set_command(joints_[i] + "/velocity", 0.0);
        }
        configured_ = true;
        return Callback::SUCCESS;
    } catch (const std::exception& error) { report(error); release(); return Callback::ERROR; }
}

Callback C5eHardwareInterface::on_activate(const rclcpp_lifecycle::State&) {
    if (!configured_ || active_) return Callback::ERROR;
    try {
        for (const auto& name : joints_) set_command(name + "/velocity", 0.0);
        if (allowMotion_) {
            // Check both controllers before the first enabling write.
            for (auto& object : objects_) object->validateVelocityConfiguration();
            for (auto& object : objects_) object->startProfileVelocity();
        }
        active_ = true;
        return Callback::SUCCESS;
    } catch (const std::exception& error) {
        report(error); (void)stopDrives(); return Callback::ERROR;
    }
}
bool C5eHardwareInterface::stopDrives() noexcept {
    bool ok = true;
    active_ = false;
    // Request zero from both before waiting on either controller's ramp.
    for (auto& object : objects_) {
        if (!object) continue;
        try { object->requestStop(); }
        catch (const std::exception& error) { report(error); object->emergencyDisable(); ok = false; }
    }
    for (auto& object : objects_) {
        if (!object) continue;
        try { object->stopAndDisable(); }
        catch (const std::exception& error) { report(error); object->emergencyDisable(); ok = false; }
    }
    return ok;
}
void C5eHardwareInterface::release() noexcept {
    for (auto& object : objects_) object.reset();
    if (manager_) {
        const auto closed = manager_->disconnectMotors();
        if (!closed.ok) RCLCPP_ERROR(rclcpp::get_logger("motor_driver"), "USB cleanup: %s", closed.error.c_str());
    }
    manager_.reset(); configured_ = false;
}
Callback C5eHardwareInterface::on_deactivate(const rclcpp_lifecycle::State&) {
    return stopDrives() ? Callback::SUCCESS : Callback::ERROR;
}
Callback C5eHardwareInterface::on_cleanup(const rclcpp_lifecycle::State&) {
    const bool ok = stopDrives(); release(); return ok ? Callback::SUCCESS : Callback::ERROR;
}
Callback C5eHardwareInterface::on_shutdown(const rclcpp_lifecycle::State& state) { return on_cleanup(state); }
Callback C5eHardwareInterface::on_error(const rclcpp_lifecycle::State& state) { return on_cleanup(state); }

Return C5eHardwareInterface::read(const rclcpp::Time&, const rclcpp::Duration&) {
    if (!configured_) return Return::ERROR;
    try {
        for (std::size_t i = 0; i < 2; ++i) {
            const auto raw = objects_[i]->position();
            const auto delta = std::uint32_t(raw) - std::uint32_t(previousRaw_[i]);
            unwrapped_[i] += delta >= 0x80000000u ? std::int64_t(delta) - 0x100000000LL : std::int64_t(delta);
            previousRaw_[i] = raw;
            set_state(joints_[i] + "/position", double(unwrapped_[i]) * positionScale_[i]);
            set_state(joints_[i] + "/velocity", objects_[i]->velocity() * c5e::Pi / 30 * direction_[i] / gear_[i]);
        }
        return Return::OK;
    } catch (const std::exception& error) {
        report(error); (void)stopDrives(); return Return::ERROR;
    }
}
Return C5eHardwareInterface::write(const rclcpp::Time&, const rclcpp::Duration&) {
    if (!configured_ || !active_) return Return::ERROR;
    try {
        std::array<std::int32_t, 2> targets{};
        for (std::size_t i = 0; i < 2; ++i) {
            const auto command = get_command(joints_[i] + "/velocity");
            const double rpm = command * gear_[i] * direction_[i] * 30 / c5e::Pi;
            if (!std::isfinite(rpm) || std::abs(rpm) > motorRpmLimit_[i] ||
                std::abs(rpm) > std::numeric_limits<std::int32_t>::max())
                throw std::out_of_range("Wheel velocity is invalid or exceeds max_motor_rpm.");
            if (!allowMotion_ && command != 0)
                throw std::runtime_error("Hardware is read only; set allow_motion=true to command motors.");
            if (allowMotion_ && std::abs(rpm) > objects_[i]->read(c5e::C5eObjectDictionary::ProfileVelocityLimit))
                throw std::out_of_range("Wheel velocity exceeds the drive profile limit.");
            targets[i] = static_cast<std::int32_t>(std::llround(rpm));
        }
        if (allowMotion_) for (std::size_t i = 0; i < 2; ++i) objects_[i]->commandVelocity(targets[i], motorRpmLimit_[i]);
        return Return::OK;
    } catch (const std::exception& error) {
        report(error); (void)stopDrives(); return Return::ERROR;
    }
}
} // namespace motor_driver
PLUGINLIB_EXPORT_CLASS(motor_driver::C5eHardwareInterface, hardware_interface::SystemInterface)
