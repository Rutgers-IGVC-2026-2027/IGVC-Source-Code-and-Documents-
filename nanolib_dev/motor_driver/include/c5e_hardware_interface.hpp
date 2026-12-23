#pragma once
#include "c5e_objects.hpp"
#include <array>
#include <memory>
#include "hardware_interface/system_interface.hpp"
#include "hardware_interface/types/hardware_component_interface_params.hpp"
#include "rclcpp/rclcpp.hpp"

namespace motor_driver {
class C5eHardwareInterface : public hardware_interface::SystemInterface {
public:
    ~C5eHardwareInterface() override;
    hardware_interface::CallbackReturn on_init(
        const hardware_interface::HardwareComponentInterfaceParams& params) override;
    std::vector<hardware_interface::StateInterface::ConstSharedPtr> on_export_state_interfaces() override;
    std::vector<hardware_interface::CommandInterface::SharedPtr> on_export_command_interfaces() override;
    hardware_interface::CallbackReturn on_configure(const rclcpp_lifecycle::State&) override;
    hardware_interface::CallbackReturn on_activate(const rclcpp_lifecycle::State&) override;
    hardware_interface::CallbackReturn on_deactivate(const rclcpp_lifecycle::State&) override;
    hardware_interface::CallbackReturn on_cleanup(const rclcpp_lifecycle::State&) override;
    hardware_interface::CallbackReturn on_shutdown(const rclcpp_lifecycle::State&) override;
    hardware_interface::CallbackReturn on_error(const rclcpp_lifecycle::State&) override;
    hardware_interface::return_type read(const rclcpp::Time&, const rclcpp::Duration&) override;
    hardware_interface::return_type write(const rclcpp::Time&, const rclcpp::Duration&) override;
protected:
    // Overridable transport factory permits lifecycle tests without USB or motors.
    virtual std::unique_ptr<motorManager> createMotorManager(std::uint32_t left, std::uint32_t right);
private:
    bool stopDrives() noexcept;
    void release() noexcept;
    void report(const std::exception& error) const;
    std::array<std::string, 2> joints_;
    std::array<double, 2> gear_{1, 1}, direction_{1, 1}, positionScale_{}, motorRpmLimit_{350, 350};
    std::array<std::int32_t, 2> previousRaw_{};
    std::array<std::int64_t, 2> unwrapped_{};
    std::uint32_t leftSerial_ = 0x03140039, rightSerial_ = 0x031400CA;
    bool allowMotion_ = false, configured_ = false, active_ = false;
    std::unique_ptr<motorManager> manager_;
    std::array<std::unique_ptr<c5e::C5eObjects>, 2> objects_;
};
} // namespace motor_driver
