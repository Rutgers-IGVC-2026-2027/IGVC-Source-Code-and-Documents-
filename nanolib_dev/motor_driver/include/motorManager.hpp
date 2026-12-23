#pragma once
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "nano_lib_accessor.hpp"

enum class motorSide { Left, Right };
enum class motorConnectionState { None, Left, Right, Both };
enum class motorConnectionTarget { Left, Right, Both };

struct motorConnectResult {
    bool ok = false;
    motorConnectionState state = motorConnectionState::None;
    std::string error;
};
class motorConnectionError : public std::runtime_error {
public:
    explicit motorConnectionError(motorConnectResult result)
        : std::runtime_error(result.error), result_(std::move(result)) {}
    const motorConnectResult& result() const noexcept { return result_; }
private:
    motorConnectResult result_;
};

// NanoLib transport: connection ownership and raw object-dictionary I/O only.
// Construction performs no discovery or USB I/O.
class motorManager {
public:
    using motorSide = ::motorSide;
    motorManager(std::uint32_t leftSerial = 0x03140039,
                 std::uint32_t rightSerial = 0x031400CA);
    virtual ~motorManager();
    motorManager(const motorManager&) = delete;
    motorManager& operator=(const motorManager&) = delete;
    [[nodiscard]] virtual motorConnectResult connectMotors(
        motorConnectionTarget target = motorConnectionTarget::Both);
    [[nodiscard]] virtual motorConnectResult disconnectMotors() noexcept;
    virtual std::int64_t readNumber(motorSide side, nlc::OdIndex address);
    virtual std::string readString(motorSide side, nlc::OdIndex address);
    virtual void writeNumber(motorSide side, nlc::OdIndex address,
                             std::int64_t value, unsigned int bits);
private:
    nlc::DeviceHandle handleFor(motorSide side) const;
    motorConnectionState connectionState() const noexcept;
    nlc::NanoLibAccessor* nanolib_ = nullptr; // SDK-owned singleton.
    std::optional<nlc::BusHardwareId> motorBus_;
    std::optional<nlc::DeviceHandle> leftDevice_, rightDevice_;
    std::optional<nlc::DeviceId> leftLocation_, rightLocation_;
    std::vector<nlc::DeviceHandle> registered_, connected_;
    std::uint32_t leftSerial_, rightSerial_;
};
