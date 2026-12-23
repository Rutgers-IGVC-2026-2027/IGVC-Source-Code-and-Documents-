#include "test_support.hpp"

int main(int argc, char** argv) {
    try {
        motorManager manager;
        motorConnectionTarget target = motorConnectionTarget::Both;
        bool sequential = false;
        if (argc == 2) {
            const std::string option = argv[1];
            if (option == "--left") target = motorConnectionTarget::Left;
            else if (option == "--right") target = motorConnectionTarget::Right;
            else if (option == "--sequential") sequential = true;
            else throw std::invalid_argument("Usage: connection_test [--left|--right|--sequential]");
        } else if (argc != 1) throw std::invalid_argument("Usage: connection_test [--left|--right|--sequential]");
        if (sequential) {
            const auto left = manager.connectMotors(motorConnectionTarget::Left);
            bench::require(left.state == motorConnectionState::Left, "Left-only connection returned the wrong state.");
            const auto both = manager.connectMotors(motorConnectionTarget::Right);
            bench::require(both.state == motorConnectionState::Both, "Adding right returned the wrong state.");
        }
        const auto connected = manager.connectMotors(target);
        bench::require(connected.ok, connected.error);
        std::cout << "Connected: true | Error: " << connected.error << '\n';
        if (target != motorConnectionTarget::Right) {
            c5e::C5eObjects left(manager, motorSide::Left); bench::printIdentity(left, "Left");
        }
        if (target != motorConnectionTarget::Left) {
            c5e::C5eObjects right(manager, motorSide::Right); bench::printIdentity(right, "Right");
        }
        const auto repeated = manager.connectMotors(target);
        bench::require(repeated.ok && repeated.state == connected.state, "Repeated connect changed the state.");
        const auto closed = manager.disconnectMotors();
        bench::require(closed.ok, "Disconnect failed: " + closed.error);
        std::cout << "Connections closed. No configuration, enable, or motion writes.\n";
        return 0;
    } catch (const std::exception& error) { std::cerr << "Connection failed: " << error.what() << '\n'; return 1; }
}
