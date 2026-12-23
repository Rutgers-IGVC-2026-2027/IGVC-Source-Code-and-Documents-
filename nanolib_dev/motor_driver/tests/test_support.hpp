#pragma once
#include "c5e_objects.hpp"
#include <charconv>
#include <csignal>
#include <iomanip>
#include <iostream>
#include <optional>
#include <string_view>

namespace bench {
inline volatile std::sig_atomic_t running = 1;
inline void installSignals() {
    running = 1;
    std::signal(SIGINT, [](int) { running = 0; });
    std::signal(SIGTERM, [](int) { running = 0; });
}
inline void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}
inline void printIdentity(const c5e::C5eObjects& object, const char* name) {
    std::cout << name << " serial=" << std::hex << std::uppercase << std::setfill('0')
              << std::setw(8) << object.serialNumber() << ", status=0x"
              << std::setw(4) << object.statusword() << ", error=0x"
              << object.read(c5e::C5eObjectDictionary::ErrorCode) << std::dec
              << ", firmware=" << object.firmware() << '\n';
}
struct EncoderOptions {
    motorConnectionTarget target = motorConnectionTarget::Both;
    unsigned samples = 0; // Until Ctrl+C.
};
inline constexpr char encoderUsage[] = "Usage: encoder_test [--left|--right] [--samples N]";
inline EncoderOptions parseEncoderOptions(int argc, const char* const* argv) {
    EncoderOptions options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--left" || arg == "--right") {
            require(options.target == motorConnectionTarget::Both, encoderUsage);
            options.target = arg == "--left" ? motorConnectionTarget::Left : motorConnectionTarget::Right;
        } else if (arg == "--samples" && i + 1 < argc && !options.samples) {
            const std::string_view value = argv[++i];
            const auto end = value.data() + value.size();
            const auto result = std::from_chars(value.data(), end, options.samples);
            require(result.ec == std::errc{} && result.ptr == end && options.samples > 0 && options.samples <= 100000,
                    "Samples must be 1..100000.");
        } else throw std::invalid_argument(encoderUsage);
    }
    return options;
}
inline void printFeedback(const c5e::C5eObjects& object, std::ostream& out = std::cout) {
    using OD = c5e::C5eObjectDictionary;
    const auto count = object.feedbackCount();
    for (std::uint8_t channel = 1; channel <= count; ++channel) {
        out << " | " << c5e::C5eObjects::feedbackName(object.read(OD::FeedbackMapping.at(channel)))
            << " position=" << object.feedbackPosition(channel)
            << " velocity=" << object.feedbackVelocity(channel);
    }
    out << " | selected position=" << object.position() << " velocity=" << object.velocity() << '\n';
}

inline constexpr char readOnlyHeader[] =
    "READ-ONLY. counts = internal position (0x6063), delta_counts = change since the first sample.\n"
    "Position and velocity use the configured user units.\n";

struct EncoderMonitor {
    using OD = c5e::C5eObjectDictionary;
    const c5e::C5eObjects& object;
    const char* name;
    const bool validResolution;
    std::optional<std::int32_t> previous;
    std::int64_t deltaCounts = 0;

    EncoderMonitor(const c5e::C5eObjects& device, const char* label)
        : object(device), name(label),
          validResolution(device.read(OD::EncoderIncrements) != 0 && device.read(OD::EncoderRevolutions) != 0) {}

    std::optional<std::int32_t> sampleCounts() {
        if (!validResolution) return std::nullopt;
        const auto counts = object.internalPositionCounts();
        // Accumulate signed movement across the 32-bit counter rollover.
        const auto step = std::uint32_t(counts) - std::uint32_t(previous.value_or(counts));
        deltaCounts += step >= 0x80000000u ? std::int64_t(step) - 0x100000000LL : std::int64_t(step);
        previous = counts;
        return counts;
    }

    void print(std::ostream& out = std::cout) {
        const auto counts = sampleCounts();
        out << name;
        if (counts) {
            out << " | counts=" << *counts << " delta_counts=" << deltaCounts;
        } else {
            out << " | counts=unavailable (zero resolution in 0x608F)";
        }
        printFeedback(object, out);
    }
};

inline constexpr char velocityCsvHeader[] =
    "seconds,target_rpm,demand_rpm,selected_rpm,encoder_rpm,hall_rpm,encoder_position_user_units,statusword,counts,delta_counts\n";
inline void printVelocityCsvRow(EncoderMonitor& monitor, double seconds, int targetRpm,
                                std::int32_t velocity, std::int32_t encoder, std::ostream& out = std::cout) {
    const auto& object = monitor.object;
    const auto counts = monitor.sampleCounts();
    out << seconds << ',' << targetRpm << ',' << object.read(c5e::C5eObjectDictionary::VelocityDemand) << ','
        << velocity << ',' << encoder << ',' << object.feedbackVelocity(2) << ','
        << object.feedbackPosition(3) << ',' << object.statusword() << ',';
    if (counts) out << *counts << ',' << monitor.deltaCounts;
    else out << ','; // Keep both count columns empty when 0x608F is invalid.
    out << '\n';
}

inline int runVelocityTest(int argc, char** argv, bool stepResponse) {
    installSignals();
    bool readOnly = false;
    unsigned samples = 0;
    motorSide side = motorSide::Left;
    bool sideChosen = false;
    int rpm = 0;
    bool rpmChosen = false;
    for (int i = 1; i < argc; ++i) {
        const std::string option = argv[i];
        if (option == "--read-only") readOnly = true;
        else if (option == "--left") { side = motorSide::Left; sideChosen = true; }
        else if (option == "--right") { side = motorSide::Right; sideChosen = true; }
        else if (option == "--samples" && i + 1 < argc) {
            const auto value = std::stol(argv[++i]);
            require(value > 0 && value <= 100000, "Samples must be 1..100000.");
            samples = static_cast<unsigned>(value);
        } else if (option == "--rpm" && i + 1 < argc) {
            rpm = std::stoi(argv[++i]); rpmChosen = true;
        } else if (option == "--help") {
            std::cout << "[--left|--right] [--rpm N] [--read-only] [--samples N]\n"
                      << "Motion always requires typing RUN; --read-only never writes.\n";
            return 0;
        } else throw std::invalid_argument("Unknown/incomplete option: " + option);
    }
    if (!readOnly && !sideChosen) {
        std::cout << "Select motor (left/right): ";
        std::string choice;
        require(bool(std::cin >> choice) && (choice == "left" || choice == "right"), "Choose left or right.");
        side = choice == "left" ? motorSide::Left : motorSide::Right;
    }
    motorManager manager;
    const auto target = side == motorSide::Left ? motorConnectionTarget::Left : motorConnectionTarget::Right;
    (void)manager.connectMotors(target);
    c5e::C5eObjects object(manager, side);
    const char* name = side == motorSide::Left ? "Left" : "Right";
    printIdentity(object, name);
    EncoderMonitor monitor(object, name);
    if (readOnly) {
        std::cout << readOnlyHeader;
        for (unsigned n = 0; running && (!samples || n < samples); ++n) {
            monitor.print();
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
        return 0;
    }
    object.validateVelocityConfiguration(true); // Preserve original bench checks.
    if (!rpmChosen) {
        std::cout << "Target RPM (-350..350, nonzero; start at 100): ";
        require(bool(std::cin >> rpm), "Invalid speed input.");
    }
    require(rpm != 0 && std::abs(double(rpm)) <= 350 &&
            std::abs(double(rpm)) <= object.read(c5e::C5eObjectDictionary::ProfileVelocityLimit), "RPM exceeds bench/profile limits.");
    std::cout << "Runs for 10 seconds, commands zero, confirms stop, and disables.\n"
              << "Use a secured unloaded motor and the hardware stop. Type RUN to move: ";
    std::string confirmation;
    require(bool(std::cin >> confirmation) && confirmation == "RUN", "Motion cancelled.");
    require(running, "Interrupted before enabling.");
    int result = 0;
    try {
        object.startProfileVelocity([] { return running != 0; });
        const auto started = std::chrono::steady_clock::now();
        bool commanded = false;
        std::cout << velocityCsvHeader;
        for (unsigned n = 0; running && (!samples || n < samples); ++n) {
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            if (seconds >= 10) break;
            if (!commanded && (!stepResponse || seconds >= 1)) {
                object.commandVelocity(rpm); commanded = true;
            }
            require(object.state() == c5e::DriveState::OperationEnabled, "Drive left Operation enabled.");
            require(object.read(c5e::C5eObjectDictionary::ErrorRegister) == 0, "Controller error during motion.");
            require(object.read(c5e::C5eObjectDictionary::ModeDisplay) == 3, "Operation mode changed during motion.");
            const auto encoder = object.feedbackVelocity(3), velocity = object.velocity();
            require(std::abs(double(encoder)) <= 400 && std::abs(double(velocity)) <= 400 &&
                    !(double(rpm) * encoder < 0 && std::abs(double(encoder)) > 50), "Unexpected direction or excessive speed.");
            printVelocityCsvRow(monitor, seconds, commanded ? rpm : 0, velocity, encoder);
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
    } catch (const std::exception& error) {
        std::cerr << "Test stopped: " << error.what() << '\n'; result = 1;
    }
    try { object.stopAndDisable(); }
    catch (const std::exception& error) { std::cerr << "Stop/disable failed: " << error.what() << '\n'; result = 1; }
    return result;
}
} // namespace bench
