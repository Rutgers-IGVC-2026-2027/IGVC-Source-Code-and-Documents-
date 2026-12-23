#include "test_support.hpp"
int main(int argc, char** argv) {
    try { return bench::runVelocityTest(argc, argv, false); }
    catch (const std::exception& error) { std::cerr << "Velocity test: " << error.what() << '\n'; return 1; }
}
