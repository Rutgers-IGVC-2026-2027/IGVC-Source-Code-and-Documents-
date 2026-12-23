#pragma once
#include "motorManager.hpp"
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <thread>

namespace c5e {
inline constexpr double Pi = 3.14159265358979323846;

struct Object {
    std::uint16_t index;
    std::uint8_t sub;
    unsigned bits;
    bool isSigned;
    bool writable;
    const char* name;
    nlc::OdIndex address() const { return nlc::OdIndex(index, sub); }
    Object at(std::uint8_t channel) const {
        if (channel < 1 || channel > 3) throw std::out_of_range("Feedback channel must be 1..3.");
        auto result = *this;
        result.sub = channel;
        return result;
    }
};

// Source: C5-E CANopen/USB manual 3.1.0, FIR-v2039, chapters 5, 6, 10.
// Array subindex zero has its own UNSIGNED8 descriptor, never the element type.
struct C5eObjectDictionary {
    inline static constexpr Object SerialNumber{0x1018, 4, 32, false, false, "Serial number"};
    inline static constexpr Object Firmware{0x100A, 0, 0, false, false, "Firmware"};
    inline static constexpr Object ErrorRegister{0x1001, 0, 8, false, false, "Error register"};
    inline static constexpr Object ErrorCode{0x603F, 0, 16, false, false, "Error code"};
    inline static constexpr Object Controlword{0x6040, 0, 16, false, true, "Controlword"};
    inline static constexpr Object Statusword{0x6041, 0, 16, false, false, "Statusword"};
    inline static constexpr Object OperationMode{0x6060, 0, 8, true, true, "Operation mode"};
    inline static constexpr Object ModeDisplay{0x6061, 0, 8, true, false, "Mode display"};
    inline static constexpr Object PositionActualInternal{0x6063, 0, 32, true, false, "Position actual internal (increments)"};
    inline static constexpr Object PositionActual{0x6064, 0, 32, true, false, "Position actual"};
    inline static constexpr Object VelocityDemand{0x606B, 0, 32, true, false, "Velocity demand"};
    inline static constexpr Object VelocityActual{0x606C, 0, 32, true, false, "Velocity actual"};
    inline static constexpr Object TargetVelocity{0x60FF, 0, 32, true, true, "Target velocity"};
    inline static constexpr Object PositionUnit{0x60A8, 0, 32, false, true, "Position unit"};
    inline static constexpr Object VelocityUnit{0x60A9, 0, 32, false, true, "Velocity unit"};
    inline static constexpr Object ProfileVelocityLimit{0x607F, 0, 32, false, true, "Max profile velocity"};
    inline static constexpr Object MotorSpeedLimit{0x6080, 0, 32, false, true, "Max motor speed"};
    inline static constexpr Object ProfileAcceleration{0x6083, 0, 32, false, true, "Profile acceleration"};
    inline static constexpr Object ProfileDeceleration{0x6084, 0, 32, false, true, "Profile deceleration"};
    inline static constexpr Object ProfileType{0x6086, 0, 16, true, true, "Motion profile type"};
    inline static constexpr Object MaxAcceleration{0x60C5, 0, 32, false, true, "Max acceleration"};
    inline static constexpr Object MaxDeceleration{0x60C6, 0, 32, false, true, "Max deceleration"};
    inline static constexpr Object VelocityFactorNumerator{0x6096, 1, 32, false, true, "Velocity factor numerator"};
    inline static constexpr Object VelocityFactorDenominator{0x6096, 2, 32, false, true, "Velocity factor denominator"};
    inline static constexpr Object AccelerationFactorNumerator{0x6097, 1, 32, false, true, "Acceleration factor numerator"};
    inline static constexpr Object AccelerationFactorDenominator{0x6097, 2, 32, false, true, "Acceleration factor denominator"};
    inline static constexpr Object GearMotorRevolutions{0x6091, 1, 32, false, true, "Gear motor revolutions"};
    inline static constexpr Object GearShaftRevolutions{0x6091, 2, 32, false, true, "Gear shaft revolutions"};
    inline static constexpr Object EncoderIncrements{0x608F, 1, 32, true, true, "Encoder increments"};
    inline static constexpr Object EncoderRevolutions{0x608F, 2, 32, true, true, "Encoder revolutions"};
    inline static constexpr Object MotorDriveSubmode{0x3202, 0, 32, false, true, "Motor drive submode"};
    inline static constexpr Object NanoJControl{0x2300, 0, 32, false, true, "NanoJ control"};
    inline static constexpr Object EncoderConfiguration{0x2059, 0, 32, false, true, "Encoder configuration"};
    inline static constexpr Object MaxMotorCurrent{0x2031, 0, 32, false, true, "Max motor current"};
    inline static constexpr Object RatedMotorCurrent{0x6075, 0, 32, false, true, "Rated motor current"};
    inline static constexpr Object MaxCurrent{0x6073, 0, 16, false, true, "Max current (0.1% rated)"};
    inline static constexpr Object FeedbackCount{0x3204, 0, 8, false, false, "Feedback count"};
    inline static constexpr Object FeedbackMapping{0x3204, 1, 16, false, false, "Feedback mapping"};
    inline static constexpr Object FeedbackSelection{0x3203, 1, 8, false, true, "Feedback selection"};
    inline static constexpr Object FeedbackPosition{0x60E4, 1, 32, true, false, "Feedback position (user units)"};
    inline static constexpr Object FeedbackVelocity{0x60E5, 1, 32, true, false, "Feedback velocity (user units)"};
    inline static constexpr Object FeedbackIncrements{0x60E6, 1, 32, true, true, "Feedback increments"};
    inline static constexpr Object FeedbackRevolutions{0x60EB, 1, 32, false, true, "Feedback motor revolutions"};
    inline static constexpr Object FeedbackGearMotor{0x60E8, 1, 32, false, true, "Feedback gear motor"};
    inline static constexpr Object FeedbackGearShaft{0x60ED, 1, 32, false, true, "Feedback gear shaft"};
};

enum class DriveState {
    NotReady, SwitchOnDisabled, ReadyToSwitchOn, SwitchedOn, OperationEnabled,
    QuickStopActive, FaultReactionActive, Fault, Unknown
};

class C5eObjects {
public:
    using OD = C5eObjectDictionary;
    C5eObjects(motorManager& manager, motorSide side) : manager_(manager), side_(side) {}
    ~C5eObjects() { if (ownsControl_) emergencyDisable(); }
    C5eObjects(const C5eObjects&) = delete;
    C5eObjects& operator=(const C5eObjects&) = delete;

    std::int64_t read(Object object) const {
        if (object.bits != 8 && object.bits != 16 && object.bits != 32)
            throw std::invalid_argument("Use firmware() for a string object.");
        const auto raw = static_cast<std::uint64_t>(manager_.readNumber(side_, object.address()));
        const auto modulus = std::uint64_t{1} << object.bits;
        const auto value = raw & (modulus - 1);
        return object.isSigned && (value & (modulus >> 1)) ?
            static_cast<std::int64_t>(value) - static_cast<std::int64_t>(modulus) :
            static_cast<std::int64_t>(value);
    }
    void write(Object object, std::int64_t value) {
        if (!object.writable) throw std::invalid_argument(std::string(object.name) + " is read only.");
        if (object.bits != 8 && object.bits != 16 && object.bits != 32)
            throw std::invalid_argument("Unsupported object width.");
        const auto minimum = object.isSigned ? -(std::int64_t{1} << (object.bits - 1)) : 0;
        const auto maximum = (std::int64_t{1} << (object.bits - (object.isSigned ? 1 : 0))) - 1;
        if (value < minimum || value > maximum) throw std::out_of_range(std::string(object.name) + " value exceeds its data type.");
        manager_.writeNumber(side_, object.address(), value, object.bits);
    }
    std::uint32_t serialNumber() const { return static_cast<std::uint32_t>(read(OD::SerialNumber)); }
    std::string firmware() const { return manager_.readString(side_, OD::Firmware.address()); }
    std::uint16_t statusword() const { return static_cast<std::uint16_t>(read(OD::Statusword)); }
    std::int32_t internalPositionCounts() const { return static_cast<std::int32_t>(read(OD::PositionActualInternal)); }
    std::int32_t position() const { return static_cast<std::int32_t>(read(OD::PositionActual)); }
    std::int32_t velocity() const { return static_cast<std::int32_t>(read(OD::VelocityActual)); }
    std::int32_t feedbackPosition(std::uint8_t channel) const { return static_cast<std::int32_t>(read(OD::FeedbackPosition.at(channel))); }
    std::int32_t feedbackVelocity(std::uint8_t channel) const { return static_cast<std::int32_t>(read(OD::FeedbackVelocity.at(channel))); }
    unsigned feedbackCount() const {
        const auto count = read(OD::FeedbackCount);
        require(count >= 1 && count <= 3, "Unsupported C5-E feedback count.");
        return static_cast<unsigned>(count);
    }
    static const char* feedbackName(std::int64_t mapping) {
        switch (mapping) {
        case 0x3380: return "sensorless";
        case 0x3390: return "Hall";
        case 0x33A0: return "incremental encoder 1";
        case 0x33A1: return "incremental encoder 2";
        case 0x33A2: return "incremental encoder 3";
        default: return "unknown";
        }
    }
    static DriveState decodeState(std::uint16_t status) {
        if ((status & 0x004F) == 0x0000) return DriveState::NotReady;
        if ((status & 0x004F) == 0x0040) return DriveState::SwitchOnDisabled;
        if ((status & 0x006F) == 0x0021) return DriveState::ReadyToSwitchOn;
        if ((status & 0x006F) == 0x0023) return DriveState::SwitchedOn;
        if ((status & 0x006F) == 0x0027) return DriveState::OperationEnabled;
        if ((status & 0x006F) == 0x0007) return DriveState::QuickStopActive;
        if ((status & 0x004F) == 0x000F) return DriveState::FaultReactionActive;
        if ((status & 0x004F) == 0x0008) return DriveState::Fault;
        return DriveState::Unknown;
    }
    DriveState state() const { return decodeState(statusword()); }

    // Returned scale converts selected position USER units to motor radians.
    // Internal drive gearing must be 1:1; physical gearing belongs to the ROS joint.
    double positionRadiansPerUnit() const {
        requireUnityRatio(OD::GearMotorRevolutions, OD::GearShaftRevolutions);
        const auto unit = static_cast<std::uint32_t>(read(OD::PositionUnit));
        const int exponentByte = static_cast<int>(unit >> 24);
        const int exponent = exponentByte >= 128 ? exponentByte - 256 : exponentByte;
        require(exponent >= -6 && exponent <= 6 && (unit & 0xFFFF) == 0, "Invalid position SI encoding.");
        double radians = 0;
        switch ((unit >> 16) & 0xFF) {
        case 0x10: radians = 1; break;
        case 0x40: radians = 2 * Pi / 400; break;
        case 0x41: radians = Pi / 180; break;
        case 0x42: radians = Pi / (180 * 60); break;
        case 0x43: radians = Pi / (180 * 3600); break;
        case 0xB4: radians = 2 * Pi; break;
        case 0xB5: {
            const auto increments = read(OD::EncoderIncrements);
            const auto revolutions = read(OD::EncoderRevolutions);
            require(increments > 0 && revolutions > 0, "Position encoder resolution is not configured.");
            radians = 2 * Pi * double(revolutions) / double(increments);
            break;
        }
        default: throw std::runtime_error("Wheel position must use an angular or encoder-increment unit in 0x60A8.");
        }
        return radians * std::pow(10.0, exponent);
    }
    void validateVelocityUnits() const {
        require(read(OD::VelocityUnit) == 0x00B44700, "Configure velocity user units as RPM (0x60A9=0x00B44700).");
        requireUnityRatio(OD::VelocityFactorNumerator, OD::VelocityFactorDenominator);
        requireUnityRatio(OD::AccelerationFactorNumerator, OD::AccelerationFactorDenominator);
        requireUnityRatio(OD::GearMotorRevolutions, OD::GearShaftRevolutions);
    }
    // Read-only commissioning checks shared by ROS activation and motion tests.
    void validateVelocityConfiguration(bool benchLimits = false) const {
        require(state() == DriveState::SwitchOnDisabled, "Start with the drive in Switch on disabled; clear faults in Plug & Drive.");
        require(read(OD::ErrorRegister) == 0, "Controller error register is nonzero.");
        require(!(read(OD::NanoJControl) & 1), "Stop the NanoJ program before host control.");
        require(read(OD::MotorDriveSubmode) & 1, "Closed-loop configuration is not enabled.");
        require(feedbackCount() == 3 && read(OD::FeedbackMapping.at(1)) == 0x3380 &&
                read(OD::FeedbackMapping.at(2)) == 0x3390 && read(OD::FeedbackMapping.at(3)) == 0x33A0,
                "Expected C5-E mapping: sensorless=1, Hall=2, encoder=3.");
        unsigned velocitySource = 0, commutationSource = 0;
        for (std::uint8_t channel : {2, 3}) {
            const auto mask = read(OD::FeedbackSelection.at(channel));
            require(read(OD::FeedbackIncrements.at(channel)) > 0 && read(OD::FeedbackRevolutions.at(channel)) > 0,
                    "Hall/encoder resolution is missing.");
            requireUnityRatio(OD::FeedbackGearMotor.at(channel), OD::FeedbackGearShaft.at(channel));
            if (!velocitySource && (mask & 2)) velocitySource = channel;
            if (!commutationSource && (mask & 4)) commutationSource = channel;
            (void)feedbackPosition(channel); (void)feedbackVelocity(channel);
        }
        require(velocitySource == 3, "Select encoder velocity feedback and clear Hall velocity selection.");
        require(commutationSource == 2 || commutationSource == 3, "Select Hall or encoder commutation.");
        validateVelocityUnits();
        require(read(OD::ProfileAcceleration) > 0 && read(OD::ProfileDeceleration) > 0,
                "Profile acceleration/deceleration must be positive.");
        require(read(OD::ProfileType) == 0, "Linear profile (0x6086=0) is required.");
        require(read(OD::MaxAcceleration) >= read(OD::ProfileAcceleration) &&
                read(OD::MaxDeceleration) >= read(OD::ProfileDeceleration), "Maximum ramps restrict the saved profile ramps.");
        if (benchLimits) {
            require(read(OD::MaxMotorCurrent) > 0 && read(OD::MaxMotorCurrent) <= 3000 &&
                    read(OD::RatedMotorCurrent) > 0 && read(OD::RatedMotorCurrent) <= 3000 &&
                    read(OD::MaxCurrent) > 0 && read(OD::MaxCurrent) <= 1000,
                    "Bench setup requires <=3000 mA current and no peak allowance.");
            require(read(OD::ProfileAcceleration) >= 25 && read(OD::ProfileAcceleration) <= 100 &&
                    read(OD::ProfileDeceleration) >= 25 && read(OD::ProfileDeceleration) <= 100,
                    "Bench acceleration/deceleration must be 25..100 RPM/s.");
        }
    }
    void startProfileVelocity(const std::function<bool()>& running = [] { return true; }) {
        validateVelocityConfiguration();
        ownsControl_ = true; // Include uncertain/failed writes in cleanup.
        try {
            require(running(), "Enable interrupted.");
            write(OD::TargetVelocity, 0);
            write(OD::OperationMode, 3);
            waitFor([&] { return read(OD::ModeDisplay) == 3; }, running, "Profile velocity mode not acknowledged.");
            for (const auto& step : {std::pair{0x0006, DriveState::ReadyToSwitchOn},
                                    std::pair{0x0007, DriveState::SwitchedOn},
                                    std::pair{0x000F, DriveState::OperationEnabled}}) {
                require(running(), "Enable interrupted.");
                write(OD::Controlword, step.first);
                waitFor([&] { return state() == step.second; }, running, "Drive state transition timed out.");
            }
        } catch (...) { emergencyDisable(); throw; }
    }
    void commandVelocity(std::int32_t rpm, double maxRpm = 350) {
        require(ownsControl_ && state() == DriveState::OperationEnabled, "Drive is not enabled by this object.");
        require(read(OD::ErrorRegister) == 0 && read(OD::ModeDisplay) == 3, "Drive error or operation mode changed.");
        require(std::abs(double(rpm)) <= maxRpm && std::abs(double(rpm)) <= double(read(OD::ProfileVelocityLimit)),
                "Velocity exceeds configured/test limits.");
        write(OD::TargetVelocity, rpm);
    }
    void requestStop() {
        if (ownsControl_) write(OD::TargetVelocity, 0);
    }
    void stopAndDisable() {
        if (!ownsControl_) return;
        std::string error;
        try {
            write(OD::TargetVelocity, 0);
            unsigned stable = 0;
            waitFor([&] {
                if (std::abs(double(velocity())) <= 5 && std::abs(double(feedbackVelocity(3))) <= 5 && read(OD::VelocityDemand) == 0) ++stable;
                else stable = 0;
                return stable >= 3;
            }, [] { return true; }, "Zero-speed confirmation timed out.", std::chrono::seconds(16));
        } catch (const std::exception& e) { error = e.what(); }
        try {
            write(OD::Controlword, 0);
            waitFor([&] { return state() == DriveState::SwitchOnDisabled; },
                    [] { return true; }, "Power-stage disable was not confirmed.");
            ownsControl_ = false;
        } catch (const std::exception& e) { error += std::string(" | Disable: ") + e.what(); }
        if (!error.empty()) throw std::runtime_error(error);
    }
    void emergencyDisable() noexcept {
        // Attempt both writes independently even after a transport error.
        try { write(OD::TargetVelocity, 0); } catch (...) {}
        try { write(OD::Controlword, 0); ownsControl_ = false; } catch (...) {}
    }
private:
    static void require(bool condition, const char* message) {
        if (!condition) throw std::runtime_error(message);
    }
    void requireUnityRatio(Object numerator, Object denominator) const {
        const auto n = read(numerator), d = read(denominator);
        require(n > 0 && n == d, "Controller/feedback ratios must be 1:1; configure physical gearing in the ROS joint.");
    }
    template<class Predicate>
    void waitFor(Predicate predicate, const std::function<bool()>& running,
                 const char* message, std::chrono::seconds timeout = std::chrono::seconds(3)) const {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        while (running() && std::chrono::steady_clock::now() < deadline) {
            if (predicate()) return;
            require(!(statusword() & 8), "Controller fault during drive transition.");
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        throw std::runtime_error(message);
    }
    motorManager& manager_;
    motorSide side_;
    bool ownsControl_ = false;
};
} // namespace c5e
