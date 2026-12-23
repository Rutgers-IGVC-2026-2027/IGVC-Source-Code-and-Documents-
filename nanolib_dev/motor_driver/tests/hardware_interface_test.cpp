#include "c5e_hardware_interface.hpp"
#include "test_support.hpp"
#include "gtest/gtest.h"
#include "pluginlib/class_loader.hpp"
#include <algorithm>
#include <map>
#include <sstream>
#include <tuple>

namespace {
using OD = c5e::C5eObjectDictionary;
using Callback = hardware_interface::CallbackReturn;
using Return = hardware_interface::return_type;
using Key = std::tuple<motorSide, std::uint16_t, std::uint8_t>;
struct Write { motorSide side; std::uint16_t index; std::uint8_t sub; std::int64_t value; unsigned bits; };
struct Registers {
    std::map<Key, std::int64_t> values;
    std::vector<Write> writes;
    bool connected = false, failLeftRead = false, failRightTarget = false;
    unsigned disconnects = 0;
    void set(motorSide side, c5e::Object object, std::int64_t value) { values[{side, object.index, object.sub}] = value; }
    std::int64_t get(motorSide side, c5e::Object object) const { return values.at({side, object.index, object.sub}); }
    Registers() {
        for (const auto side : {motorSide::Left, motorSide::Right}) {
            set(side, OD::SerialNumber, side == motorSide::Left ? 0x03140039 : 0x031400CA);
            set(side, OD::Statusword, 0x0040); set(side, OD::ErrorRegister, 0); set(side, OD::ErrorCode, 0);
            set(side, OD::PositionActual, 3600); set(side, OD::VelocityActual, 60);
            set(side, OD::VelocityDemand, 0); set(side, OD::TargetVelocity, 0);
            set(side, OD::PositionUnit, 0xFF410000); set(side, OD::VelocityUnit, 0x00B44700);
            set(side, OD::GearMotorRevolutions, 1); set(side, OD::GearShaftRevolutions, 1);
            set(side, OD::VelocityFactorNumerator, 1); set(side, OD::VelocityFactorDenominator, 1);
            set(side, OD::AccelerationFactorNumerator, 1); set(side, OD::AccelerationFactorDenominator, 1);
            set(side, OD::EncoderIncrements, 4096); set(side, OD::EncoderRevolutions, 1);
            set(side, OD::NanoJControl, 0); set(side, OD::MotorDriveSubmode, 0x41);
            set(side, OD::FeedbackCount, 3); set(side, OD::ProfileType, 0);
            set(side, OD::ProfileAcceleration, 50); set(side, OD::ProfileDeceleration, 50);
            set(side, OD::MaxAcceleration, 100); set(side, OD::MaxDeceleration, 100);
            set(side, OD::ProfileVelocityLimit, 350); set(side, OD::MotorSpeedLimit, 350);
            set(side, OD::MaxMotorCurrent, 3000); set(side, OD::RatedMotorCurrent, 3000); set(side, OD::MaxCurrent, 1000);
            set(side, OD::ModeDisplay, 3);
            for (std::uint8_t channel : {1, 2, 3}) {
                set(side, OD::FeedbackMapping.at(channel), channel == 1 ? 0x3380 : channel == 2 ? 0x3390 : 0x33A0);
                set(side, OD::FeedbackSelection.at(channel), channel == 2 ? 4 : channel == 3 ? 3 : 0);
                set(side, OD::FeedbackIncrements.at(channel), channel == 2 ? 24 : 4096);
                set(side, OD::FeedbackRevolutions.at(channel), 1);
                set(side, OD::FeedbackGearMotor.at(channel), 1); set(side, OD::FeedbackGearShaft.at(channel), 1);
                set(side, OD::FeedbackPosition.at(channel), 3600); set(side, OD::FeedbackVelocity.at(channel), 0);
            }
        }
    }
};
class FakeManager final : public motorManager {
public:
    explicit FakeManager(std::shared_ptr<Registers> registers) : registers_(std::move(registers)) {}
    motorConnectResult connectMotors(motorConnectionTarget = motorConnectionTarget::Both) override {
        registers_->connected = true; return {true, motorConnectionState::Both, {}};
    }
    motorConnectResult disconnectMotors() noexcept override {
        registers_->connected = false; ++registers_->disconnects; return {true, motorConnectionState::None, {}};
    }
    std::int64_t readNumber(motorSide side, nlc::OdIndex address) override {
        if (registers_->failLeftRead && side == motorSide::Left && address.getIndex() == OD::PositionActual.index)
            throw std::runtime_error("Injected USB read failure");
        return registers_->values.at({side, address.getIndex(), address.getSubIndex()});
    }
    std::string readString(motorSide, nlc::OdIndex) override { return "FIR-v2039"; }
    void writeNumber(motorSide side, nlc::OdIndex address, std::int64_t value, unsigned bits) override {
        registers_->writes.push_back({side, address.getIndex(), address.getSubIndex(), value, bits});
        if (registers_->failRightTarget && side == motorSide::Right && address.getIndex() == OD::TargetVelocity.index && value != 0)
            throw std::runtime_error("Injected right USB write failure");
        registers_->values[{side, address.getIndex(), address.getSubIndex()}] = value;
        if (address.getIndex() == OD::OperationMode.index) registers_->set(side, OD::ModeDisplay, value);
        if (address.getIndex() == OD::Controlword.index) {
            if (value == 0) registers_->set(side, OD::Statusword, 0x40);
            if (value == 6) registers_->set(side, OD::Statusword, 0x21);
            if (value == 7) registers_->set(side, OD::Statusword, 0x23);
            if (value == 15) registers_->set(side, OD::Statusword, 0x27);
        }
        if (address.getIndex() == OD::TargetVelocity.index) {
            registers_->set(side, OD::VelocityActual, value); registers_->set(side, OD::VelocityDemand, value);
            registers_->set(side, OD::FeedbackVelocity.at(3), value);
        }
    }
private:
    std::shared_ptr<Registers> registers_;
};
class TestHardware final : public motor_driver::C5eHardwareInterface {
public:
    std::shared_ptr<Registers> registers = std::make_shared<Registers>();
protected:
    std::unique_ptr<motorManager> createMotorManager(std::uint32_t, std::uint32_t) override {
        return std::make_unique<FakeManager>(registers);
    }
};
hardware_interface::HardwareComponentInterfaceParams parameters(bool motion = false) {
    hardware_interface::HardwareComponentInterfaceParams params;
    auto& info = params.hardware_info;
    info.name = "C5eWheels"; info.type = "system";
    info.hardware_parameters["allow_motion"] = motion ? "true" : "false";
    for (const std::string name : {"left_wheel_joint", "right_wheel_joint"}) {
        hardware_interface::ComponentInfo joint;
        joint.name = name; joint.type = "joint";
        hardware_interface::InterfaceInfo velocity;
        velocity.name = "velocity"; velocity.data_type = "double";
        joint.command_interfaces.push_back(velocity);
        joint.state_interfaces.push_back(velocity);
        auto position = velocity; position.name = "position";
        joint.state_interfaces.push_back(position);
        info.joints.push_back(joint);
    }
    return params;
}
void initialize(TestHardware& hardware, hardware_interface::HardwareComponentInterfaceParams params) {
    ASSERT_EQ(hardware.on_init(params), Callback::SUCCESS);
    EXPECT_EQ(hardware.on_export_state_interfaces().size(), 4u);
    EXPECT_EQ(hardware.on_export_command_interfaces().size(), 2u);
    ASSERT_EQ(hardware.on_configure(rclcpp_lifecycle::State{}), Callback::SUCCESS);
}

TEST(ObjectDictionary, SignedValuesWidthsAndReadOnlyProtection) {
    auto registers = std::make_shared<Registers>(); FakeManager manager(registers);
    c5e::C5eObjects object(manager, motorSide::Left);
    registers->set(motorSide::Left, OD::VelocityActual, 0xFFFFFF9C);
    registers->set(motorSide::Left, OD::ModeDisplay, 0xFF);
    EXPECT_EQ(object.velocity(), -100); EXPECT_EQ(object.read(OD::ModeDisplay), -1);
    EXPECT_EQ(object.serialNumber(), 0x03140039u);
    EXPECT_THROW(object.write(OD::Statusword, 0), std::invalid_argument);
    EXPECT_THROW(object.write(OD::OperationMode, 128), std::out_of_range);
    EXPECT_THROW(object.write(OD::TargetVelocity, 0x80000000LL), std::out_of_range);
    EXPECT_THROW(OD::FeedbackVelocity.at(0), std::out_of_range);
    EXPECT_THROW(OD::FeedbackVelocity.at(4), std::out_of_range);
    object.write(OD::TargetVelocity, -100); EXPECT_EQ(registers->writes.back().bits, 32u);
    object.write(OD::OperationMode, 3); EXPECT_EQ(registers->writes.back().bits, 8u);
}
TEST(EncoderTest, ReadsSignedCountsIndependentlyOfUserPosition) {
    auto registers = std::make_shared<Registers>(); FakeManager manager(registers);
    c5e::C5eObjects object(manager, motorSide::Right);
    registers->set(motorSide::Right, OD::EncoderIncrements, -4096);
    registers->set(motorSide::Right, OD::PositionActual, 0);
    registers->values[{motorSide::Right, 0x6063, 0}] = 0xFFFFFFE9; // -23
    bench::EncoderMonitor monitor(object, "Right");
    std::ostringstream out;
    monitor.print(out);
    EXPECT_NE(out.str().find("Right | counts=-23 delta_counts=0"), std::string::npos);
    EXPECT_NE(out.str().find("incremental encoder 1 position=3600 velocity=0"), std::string::npos);
    EXPECT_NE(out.str().find("selected position=0 velocity=60"), std::string::npos);
    registers->set(motorSide::Right, OD::PositionActualInternal, 4073);
    monitor.print(out);
    EXPECT_NE(out.str().find("counts=4073 delta_counts=4096"), std::string::npos);
    EXPECT_THROW(object.write(OD::PositionActualInternal, 0), std::invalid_argument);
    EXPECT_TRUE(registers->writes.empty());
}
TEST(EncoderTest, HandlesCounterRolloverAndMissingResolutionPerMotor) {
    auto registers = std::make_shared<Registers>(); FakeManager manager(registers);
    c5e::C5eObjects left(manager, motorSide::Left), right(manager, motorSide::Right);
    registers->set(motorSide::Left, OD::EncoderIncrements, 0);
    bench::EncoderMonitor a(left, "Left"), b(right, "Right");
    std::ostringstream out;
    registers->set(motorSide::Right, OD::PositionActualInternal, 0x80000001LL);
    b.print(out);
    a.print(out);
    registers->set(motorSide::Right, OD::PositionActualInternal, 0x7FFFFFFE);
    b.print(out);
    EXPECT_NE(out.str().find("Left | counts=unavailable"), std::string::npos);
    EXPECT_NE(out.str().find("Right | counts=2147483646 delta_counts=-3"), std::string::npos);
    EXPECT_TRUE(registers->writes.empty());
}
TEST(EncoderTest, DefaultsToBothAndAllowsEitherSideWithSamples) {
    const char* both[] = {"encoder_test", "--samples", "2"};
    EXPECT_EQ(bench::parseEncoderOptions(1, both).samples, 0u);
    EXPECT_EQ(bench::parseEncoderOptions(3, both).target, motorConnectionTarget::Both);
    const char* right[] = {"encoder_test", "--right", "--samples", "3"};
    const auto options = bench::parseEncoderOptions(4, right);
    EXPECT_EQ(options.target, motorConnectionTarget::Right);
    EXPECT_EQ(options.samples, 3u);
    const char* left[] = {"encoder_test", "--samples", "5", "--left", "--right"};
    EXPECT_EQ(bench::parseEncoderOptions(4, left).target, motorConnectionTarget::Left);
    EXPECT_THROW(bench::parseEncoderOptions(5, left), std::exception);
    const char* invalid[] = {"encoder_test", "--samples", "0"};
    EXPECT_THROW(bench::parseEncoderOptions(3, invalid), std::exception);
}
TEST(ObjectDictionary, PositionUnitsIncludeDecimalExponentAndEncoderResolution) {
    auto registers = std::make_shared<Registers>(); FakeManager manager(registers);
    c5e::C5eObjects object(manager, motorSide::Left);
    EXPECT_NEAR(object.positionRadiansPerUnit() * 3600, 2 * c5e::Pi, 1e-12);
    registers->set(motorSide::Left, OD::PositionUnit, 0x00B50000);
    EXPECT_NEAR(object.positionRadiansPerUnit() * 4096, 2 * c5e::Pi, 1e-12);
    registers->set(motorSide::Left, OD::PositionUnit, 0xFD010000);
    EXPECT_THROW(object.positionRadiansPerUnit(), std::runtime_error);
}
TEST(ObjectDictionary, FaultAndPreflightChecksDoNotWrite) {
    auto registers = std::make_shared<Registers>(); FakeManager manager(registers);
    c5e::C5eObjects object(manager, motorSide::Left);
    EXPECT_NO_THROW(object.validateVelocityConfiguration(true));
    EXPECT_EQ(c5e::C5eObjects::decodeState(0x208), c5e::DriveState::Fault);
    registers->set(motorSide::Left, OD::Statusword, 0x208);
    EXPECT_THROW(object.startProfileVelocity(), std::runtime_error);
    EXPECT_TRUE(registers->writes.empty());
}
TEST(HardwareInterface, ValidatesJointsAndParametersBeforeConnecting) {
    TestHardware hardware;
    auto params = parameters(); params.hardware_info.joints.pop_back();
    EXPECT_EQ(hardware.on_init(params), Callback::ERROR); EXPECT_FALSE(hardware.registers->connected);
    TestHardware invalid; params = parameters(); params.hardware_info.joints[0].parameters["gear_ratio"] = "nan";
    EXPECT_EQ(invalid.on_init(params), Callback::ERROR); EXPECT_TRUE(invalid.registers->writes.empty());
}
TEST(HardwareInterface, ConvertsSiUnitsAndKeepsLeftRightIndependentOfUrdfOrder) {
    TestHardware hardware;
    auto params = parameters();
    params.hardware_info.joints[0].parameters["gear_ratio"] = "2";
    params.hardware_info.joints[0].parameters["direction"] = "-1";
    std::reverse(params.hardware_info.joints.begin(), params.hardware_info.joints.end());
    initialize(hardware, params);
    EXPECT_NEAR(hardware.get_state("left_wheel_joint/position"), -c5e::Pi, 1e-12);
    EXPECT_NEAR(hardware.get_state("left_wheel_joint/velocity"), -c5e::Pi, 1e-12);
    EXPECT_NEAR(hardware.get_state("right_wheel_joint/position"), 2 * c5e::Pi, 1e-12);
    EXPECT_TRUE(hardware.registers->writes.empty());
}
TEST(HardwareInterface, ReadOnlyActivationDoesNotWrite) {
    TestHardware hardware; initialize(hardware, parameters());
    EXPECT_EQ(hardware.on_activate(rclcpp_lifecycle::State{}), Callback::SUCCESS);
    EXPECT_EQ(hardware.write(rclcpp::Time{}, rclcpp::Duration::from_seconds(0.2)), Return::OK);
    hardware.set_command("left_wheel_joint/velocity", 1.0);
    EXPECT_EQ(hardware.write(rclcpp::Time{}, rclcpp::Duration::from_seconds(0.2)), Return::ERROR);
    EXPECT_TRUE(hardware.registers->writes.empty());
}
TEST(HardwareInterface, ConvertsCommandsAndStopsBothOnDeactivation) {
    TestHardware hardware; initialize(hardware, parameters(true));
    ASSERT_EQ(hardware.on_activate(rclcpp_lifecycle::State{}), Callback::SUCCESS);
    hardware.set_command("left_wheel_joint/velocity", c5e::Pi);
    hardware.set_command("right_wheel_joint/velocity", -2 * c5e::Pi);
    EXPECT_EQ(hardware.write(rclcpp::Time{}, rclcpp::Duration::from_seconds(0.2)), Return::OK);
    EXPECT_EQ(hardware.registers->get(motorSide::Left, OD::TargetVelocity), 30);
    EXPECT_EQ(hardware.registers->get(motorSide::Right, OD::TargetVelocity), -60);
    EXPECT_EQ(hardware.on_deactivate(rclcpp_lifecycle::State{}), Callback::SUCCESS);
    for (const auto side : {motorSide::Left, motorSide::Right}) {
        EXPECT_EQ(hardware.registers->get(side, OD::TargetVelocity), 0);
        EXPECT_EQ(hardware.registers->get(side, OD::Statusword), 0x40);
    }
}
TEST(HardwareInterface, ChecksBothControllersBeforeEnable) {
    TestHardware hardware; initialize(hardware, parameters(true));
    hardware.registers->set(motorSide::Right, OD::Statusword, 0x1608);
    EXPECT_EQ(hardware.on_activate(rclcpp_lifecycle::State{}), Callback::ERROR);
    EXPECT_TRUE(hardware.registers->writes.empty());
}
TEST(HardwareInterface, RejectsInvalidCommandsBeforeWritingEitherTarget) {
    TestHardware hardware; initialize(hardware, parameters(true));
    ASSERT_EQ(hardware.on_activate(rclcpp_lifecycle::State{}), Callback::SUCCESS);
    hardware.set_command("left_wheel_joint/velocity", 1.0);
    hardware.set_command("right_wheel_joint/velocity", std::numeric_limits<double>::quiet_NaN());
    hardware.registers->writes.clear();
    EXPECT_EQ(hardware.write(rclcpp::Time{}, rclcpp::Duration::from_seconds(0.2)), Return::ERROR);
    EXPECT_TRUE(std::none_of(hardware.registers->writes.begin(), hardware.registers->writes.end(),
        [](const auto& write) { return write.index == OD::TargetVelocity.index && write.value != 0; }));
}
TEST(HardwareInterface, StopsBothDrivesOnPartialWriteFailure) {
    TestHardware hardware; initialize(hardware, parameters(true));
    ASSERT_EQ(hardware.on_activate(rclcpp_lifecycle::State{}), Callback::SUCCESS);
    hardware.set_command("left_wheel_joint/velocity", 1.0); hardware.set_command("right_wheel_joint/velocity", 1.0);
    hardware.registers->failRightTarget = true;
    EXPECT_EQ(hardware.write(rclcpp::Time{}, rclcpp::Duration::from_seconds(0.2)), Return::ERROR);
    EXPECT_EQ(hardware.registers->get(motorSide::Left, OD::TargetVelocity), 0);
    EXPECT_EQ(hardware.registers->get(motorSide::Right, OD::Statusword), 0x40);
}
TEST(HardwareInterface, StopsBothOnReadFailureAndReleasesConnections) {
    TestHardware hardware; initialize(hardware, parameters(true));
    ASSERT_EQ(hardware.on_activate(rclcpp_lifecycle::State{}), Callback::SUCCESS);
    hardware.registers->failLeftRead = true;
    EXPECT_EQ(hardware.read(rclcpp::Time{}, rclcpp::Duration::from_seconds(0.2)), Return::ERROR);
    EXPECT_EQ(hardware.registers->get(motorSide::Left, OD::Statusword), 0x40);
    EXPECT_EQ(hardware.registers->get(motorSide::Right, OD::Statusword), 0x40);
    EXPECT_EQ(hardware.on_cleanup(rclcpp_lifecycle::State{}), Callback::SUCCESS);
    EXPECT_FALSE(hardware.registers->connected);
}
TEST(HardwareInterface, UnwrapsSignedPositionCounterRollover) {
    TestHardware hardware;
    hardware.registers->set(motorSide::Left, OD::PositionActual, 0x7FFFFFFE);
    initialize(hardware, parameters());
    const auto previous = hardware.get_state("left_wheel_joint/position");
    hardware.registers->set(motorSide::Left, OD::PositionActual, 0x80000001LL);
    EXPECT_EQ(hardware.read(rclcpp::Time{}, rclcpp::Duration::from_seconds(0.2)), Return::OK);
    EXPECT_NEAR(hardware.get_state("left_wheel_joint/position") - previous, 3 * c5e::Pi / 1800, 1e-9);
}
TEST(HardwareInterface, PluginCanBeLoadedWithoutOpeningUsb) {
    pluginlib::ClassLoader<hardware_interface::SystemInterface> loader("hardware_interface", "hardware_interface::SystemInterface");
    EXPECT_NO_THROW({ auto instance = loader.createSharedInstance("motor_driver/C5eHardwareInterface"); });
}
} // namespace
