#include "motorManager.hpp"
#include "c5e_objects.hpp"
#include "accessor_factory.hpp"
#include "bus_hardware_options.hpp"
#include "nano_lib_hw_strings.hpp"
#include "nlc_callback.hpp"
#include <algorithm>
#include <iomanip>
#include <sstream>

namespace {
class QuietScanCallback final : public nlc::NlcScanBusCallback {
public:
    nlc::ResultVoid callback(nlc::BusScanInfo,
                            const std::vector<nlc::DeviceId>&,
                            std::int32_t) override { return nlc::ResultVoid(); }
};
std::string serialText(std::uint32_t value) {
    std::ostringstream text;
    text << std::hex << std::uppercase << std::setfill('0') << std::setw(8) << value;
    return text.str();
}
std::string locationText(nlc::OdIndex address) {
    std::ostringstream text;
    text << "0x" << std::hex << address.getIndex() << ':' << unsigned(address.getSubIndex());
    return text.str();
}
} // namespace

motorManager::motorManager(std::uint32_t leftSerial, std::uint32_t rightSerial)
    : leftSerial_(leftSerial), rightSerial_(rightSerial) {}
motorManager::~motorManager() { (void)disconnectMotors(); }

motorConnectionState motorManager::connectionState() const noexcept {
    if (leftDevice_ && rightDevice_) return motorConnectionState::Both;
    if (leftDevice_) return motorConnectionState::Left;
    if (rightDevice_) return motorConnectionState::Right;
    return motorConnectionState::None;
}

motorConnectResult motorManager::connectMotors(motorConnectionTarget target) {
    const bool needLeft = target == motorConnectionTarget::Left || target == motorConnectionTarget::Both;
    const bool needRight = target == motorConnectionTarget::Right || target == motorConnectionTarget::Both;
    auto fail = [&](std::string error) -> motorConnectResult {
        if (!leftDevice_ && !rightDevice_) {
            const auto closed = disconnectMotors();
            if (!closed.ok) error += " | " + closed.error;
        }
        throw motorConnectionError({false, connectionState(), std::move(error)});
    };
    if (!needLeft && !needRight) return fail("Invalid connection target.");
    if (leftSerial_ == rightSerial_) return fail("Left and right serial numbers must differ.");
    if ((!needLeft || leftDevice_) && (!needRight || rightDevice_))
        return {true, connectionState(), {}};
    if (!nanolib_) nanolib_ = getNanoLibAccessor();
    if (!nanolib_) return fail("Could not get the NanoLib accessor.");
    if (!motorBus_) {
        const auto buses = nanolib_->listAvailableBusHardware();
        if (buses.hasError()) return fail("Bus discovery failed: " + buses.getError());
        for (const auto& bus : buses.getResult()) {
            if (bus.getBusHardware() != nlc::BUS_HARDWARE_ID_USB_BUS ||
                bus.getProtocol() != nlc::BUS_HARDWARE_ID_PROTOCOL_MODBUS_VCP) continue;
            if (motorBus_) return fail("More than one Modbus VCP USB bus found.");
            motorBus_ = bus;
        }
        if (!motorBus_) return fail("Modbus VCP USB bus was not found.");
        const auto opened = nanolib_->openBusHardwareWithProtocol(*motorBus_, nlc::BusHardwareOptions{});
        if (opened.hasError()) {
            motorBus_.reset();
            return fail("USB bus open failed: " + opened.getError());
        }
    }
    QuietScanCallback callback;
    const auto scanned = nanolib_->scanDevices(*motorBus_, &callback);
    if (scanned.hasError()) return fail("Device scan failed: " + scanned.getError());
    std::string found, errors;
    auto addError = [&](const std::string& text) {
        if (!errors.empty()) errors += " | ";
        errors += text;
    };
    auto eraseHandle = [](auto& handles, nlc::DeviceHandle handle) {
        handles.erase(std::remove_if(handles.begin(), handles.end(),
            [&](auto existing) { return existing.equals(handle); }), handles.end());
    };
    auto release = [&](nlc::DeviceHandle handle, bool isConnected) {
        if (isConnected) {
            const auto result = nanolib_->disconnectDevice(handle);
            if (result.hasError()) { addError("Disconnect failed: " + result.getError()); return; }
            eraseHandle(connected_, handle);
        }
        const auto result = nanolib_->removeDevice(handle);
        if (result.hasError()) addError("Remove failed: " + result.getError());
        else eraseHandle(registered_, handle);
    };
    for (const auto& device : scanned.getResult()) {
        if ((leftLocation_ && device.equals(*leftLocation_)) ||
            (rightLocation_ && device.equals(*rightLocation_))) continue;
        const auto added = nanolib_->addDevice(device);
        if (added.hasError()) { addError(added.getError()); continue; }
        const auto handle = added.getResult();
        registered_.push_back(handle);
        const auto opened = nanolib_->connectDevice(handle);
        if (opened.hasError()) {
            addError("Connect failed: " + opened.getError()); release(handle, false); continue;
        }
        connected_.push_back(handle);
        const auto identity = nanolib_->readNumber(handle, c5e::C5eObjectDictionary::SerialNumber.address());
        if (identity.hasError()) {
            addError("Serial read failed: " + identity.getError()); release(handle, true); continue;
        }
        const auto serial = static_cast<std::uint32_t>(identity.getResult());
        if (!found.empty()) found += ", ";
        found += serialText(serial);
        if (needLeft && serial == leftSerial_) {
            if (leftDevice_) { addError("Duplicate left serial: " + serialText(serial)); release(handle, true); }
            else { leftDevice_ = handle; leftLocation_ = device; }
        } else if (needRight && serial == rightSerial_) {
            if (rightDevice_) { addError("Duplicate right serial: " + serialText(serial)); release(handle, true); }
            else { rightDevice_ = handle; rightLocation_ = device; }
        } else release(handle, true);
    }
    if (needLeft && !leftDevice_) addError("Left serial not found: " + serialText(leftSerial_));
    if (needRight && !rightDevice_) addError("Right serial not found: " + serialText(rightSerial_));
    if (!errors.empty()) return fail(errors + ". Scanned serials: " + (found.empty() ? "none" : found));
    return {true, connectionState(), {}};
}

motorConnectResult motorManager::disconnectMotors() noexcept {
    std::string errors;
    try {
        auto append = [&](const auto& result) {
            if (result.hasError()) {
                if (!errors.empty()) errors += " | ";
                errors += result.getError();
            }
        };
        if (nanolib_) {
            for (const auto handle : connected_) append(nanolib_->disconnectDevice(handle));
            for (const auto handle : registered_) append(nanolib_->removeDevice(handle));
            if (motorBus_) append(nanolib_->closeBusHardware(*motorBus_));
        }
    } catch (const std::exception& error) { errors += error.what(); }
    catch (...) { errors += "Unexpected NanoLib cleanup failure."; }
    connected_.clear(); registered_.clear();
    leftDevice_.reset(); rightDevice_.reset(); leftLocation_.reset(); rightLocation_.reset(); motorBus_.reset();
    return {errors.empty(), motorConnectionState::None, errors};
}

nlc::DeviceHandle motorManager::handleFor(motorSide side) const {
    if (side != motorSide::Left && side != motorSide::Right) throw std::invalid_argument("Invalid motor side.");
    const auto& handle = side == motorSide::Left ? leftDevice_ : rightDevice_;
    if (!handle) throw std::logic_error(side == motorSide::Left ? "Left motor is not connected." : "Right motor is not connected.");
    return *handle;
}
std::int64_t motorManager::readNumber(motorSide side, nlc::OdIndex address) {
    if (!nanolib_) throw std::logic_error("Connect the motor before reading.");
    const auto result = nanolib_->readNumber(handleFor(side), address);
    if (result.hasError()) throw std::runtime_error("Read " + locationText(address) + ": " + result.getError());
    return result.getResult();
}
std::string motorManager::readString(motorSide side, nlc::OdIndex address) {
    if (!nanolib_) throw std::logic_error("Connect the motor before reading.");
    const auto result = nanolib_->readString(handleFor(side), address);
    if (result.hasError()) throw std::runtime_error("Read " + locationText(address) + ": " + result.getError());
    return result.getResult();
}
void motorManager::writeNumber(motorSide side, nlc::OdIndex address, std::int64_t value, unsigned int bits) {
    if (!nanolib_) throw std::logic_error("Connect the motor before writing.");
    if (bits != 8 && bits != 16 && bits != 32) throw std::invalid_argument("Numeric write width must be 8, 16, or 32 bits.");
    const auto result = nanolib_->writeNumber(handleFor(side), value, address, bits);
    if (result.hasError()) throw std::runtime_error("Write " + locationText(address) + ": " + result.getError());
}
