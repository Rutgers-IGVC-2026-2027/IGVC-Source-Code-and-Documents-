#include "test_support.hpp"
int main(int argc, char** argv) {
    try { return bench::runVelocityTest(argc, argv, true); }
    catch (const std::exception& error) { std::cerr << "Response test: " << error.what() << '\n'; return 1; }
}
