#include "test_support.hpp"
#include <vector>

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << bench::encoderUsage << "\nRead-only. Defaults to both controllers until Ctrl+C.\n";
            return 0;
        }
        const auto [target, samples] = bench::parseEncoderOptions(argc, argv);
        bench::installSignals();
        motorManager manager;
        (void)manager.connectMotors(target);
        c5e::C5eObjects left(manager, motorSide::Left), right(manager, motorSide::Right);
        std::vector<bench::EncoderMonitor> monitors;
        if (target != motorConnectionTarget::Right) monitors.emplace_back(left, "Left");
        if (target != motorConnectionTarget::Left) monitors.emplace_back(right, "Right");
        using OD = c5e::C5eObjectDictionary;
        for (const auto& monitor : monitors) {
            const auto& object = monitor.object;
            bench::printIdentity(object, monitor.name);
            const auto count = object.feedbackCount();
            for (std::uint8_t channel = 1; channel <= count; ++channel) {
                std::cout << "  Feedback " << unsigned(channel) << ' '
                          << c5e::C5eObjects::feedbackName(object.read(OD::FeedbackMapping.at(channel)))
                          << " mask=" << object.read(OD::FeedbackSelection.at(channel))
                          << " resolution=" << object.read(OD::FeedbackIncrements.at(channel))
                          << '/' << object.read(OD::FeedbackRevolutions.at(channel)) << '\n';
            }
            std::cout << "  Position unit=0x" << std::hex << object.read(OD::PositionUnit)
                      << " velocity unit=0x" << object.read(OD::VelocityUnit)
                      << " encoder configuration=0x" << object.read(OD::EncoderConfiguration) << std::dec << '\n';
        }
        std::cout << bench::readOnlyHeader
                  << "With the power stage disabled, turn the shaft by hand. Ctrl+C stops.\n";
        for (unsigned n = 0; bench::running && (!samples || n < samples); ++n) {
            for (auto& monitor : monitors) monitor.print();
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
        return 0;
    } catch (const std::exception& error) { std::cerr << "Encoder test failed: " << error.what() << '\n'; return 1; }
}
