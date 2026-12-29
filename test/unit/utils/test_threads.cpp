#include <algorithm>
#include <atomic>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <chrono>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <thread>

#include "pycanha-core/utils/parallel_for.hpp"
#include "pycanha-core/utils/threads.hpp"

using namespace pycanha;  // NOLINT(build/namespaces)

namespace {

// Leaves both counts at their defaults, also when an assertion fails.
class RestoreThreads {
  public:
    RestoreThreads() { set_threads(0); }
    ~RestoreThreads() { set_threads(0); }
    RestoreThreads(const RestoreThreads&) = delete;
    RestoreThreads& operator=(const RestoreThreads&) = delete;
    RestoreThreads(RestoreThreads&&) = delete;
    RestoreThreads& operator=(RestoreThreads&&) = delete;
};

}  // namespace

TEST_CASE("The default solver threads are at least one", "[threads]") {
    const RestoreThreads restore;
    REQUIRE(logical_cpus() ==
            std::max(static_cast<int>(std::thread::hardware_concurrency()), 1));
    REQUIRE(physical_cores() >= 1);
    REQUIRE(physical_cores() <= logical_cpus());
    REQUIRE(solver_threads() >= 1);
}

TEST_CASE("The CPUs other processes keep busy are measured", "[threads]") {
    using Clock = std::chrono::steady_clock;
    // More than 0.1 s after the previous measurement.
    constexpr std::chrono::milliseconds pause{150};
    std::optional<double> busy;
    // Right after it there is nothing to measure over, and the call returns
    // at once: waiting there made the first initialize() of each process
    // 0.1 s slower. On a loaded machine this thread may leave the CPU between
    // the two calls, so one prompt pair out of several is enough: a call that
    // waits never makes one.
    constexpr int attempts = 20;
    bool prompt = false;
    for (int attempt = 0; attempt < attempts && !prompt; ++attempt) {
        std::this_thread::sleep_for(pause);
        busy = other_busy_cpus();
        const auto start = Clock::now();
        const std::optional<double> again = other_busy_cpus();
        const std::chrono::duration<double> took = Clock::now() - start;
#ifdef __APPLE__
        // The load average there, known at every call.
        prompt = took.count() < 0.05 && again.has_value();
#else
        prompt = took.count() < 0.05 && !again.has_value();
#endif
    }
    REQUIRE(prompt);
#if defined(_WIN32) || defined(__linux__)
    // This process's own CPU time is left out, and the rest cannot exceed
    // every CPU busy for the whole interval (with room for the system's
    // clock ticks). A missing value reads as -1.
    const double measured = busy.value_or(-1.0);
    REQUIRE(measured >= 0.0);
    REQUIRE(measured <= 2.0 * static_cast<double>(logical_cpus()));
#else
    REQUIRE(busy.value_or(0.0) >= 0.0);
#endif
}

TEST_CASE("The default application threads are the logical CPUs", "[threads]") {
    const RestoreThreads restore;
    REQUIRE(application_threads() == logical_cpus());
}

TEST_CASE("Both thread counts can be set and restored together", "[threads]") {
    const RestoreThreads restore;
    const int default_solver = solver_threads();
    set_threads(3);
    REQUIRE(solver_threads() == 3);
    REQUIRE(application_threads() == 3);
    REQUIRE_THROWS_AS(set_threads(-1), std::invalid_argument);
    REQUIRE(solver_threads() == 3);
    REQUIRE(application_threads() == 3);
    set_threads(0);
    REQUIRE(solver_threads() == default_solver);
    REQUIRE(application_threads() == logical_cpus());
}

TEST_CASE("Each thread count can be set on its own", "[threads]") {
    const RestoreThreads restore;
    const int default_solver = solver_threads();
    set_solver_threads(3);
    REQUIRE(solver_threads() == 3);
    REQUIRE(application_threads() == logical_cpus());
    set_application_threads(5);
    REQUIRE(solver_threads() == 3);
    REQUIRE(application_threads() == 5);
    REQUIRE_THROWS_AS(set_solver_threads(-1), std::invalid_argument);
    REQUIRE_THROWS_AS(set_application_threads(-1), std::invalid_argument);
    REQUIRE(solver_threads() == 3);
    REQUIRE(application_threads() == 5);

    // The last call wins.
    set_threads(4);
    set_solver_threads(6);
    REQUIRE(solver_threads() == 6);
    REQUIRE(application_threads() == 4);
    set_solver_threads(0);
    REQUIRE(solver_threads() == default_solver);
    REQUIRE(application_threads() == 4);
    set_application_threads(0);
    REQUIRE(application_threads() == logical_cpus());
}

TEST_CASE("Independent tasks use at most the application threads",
          "[threads]") {
    const RestoreThreads restore;
    set_application_threads(4);
    REQUIRE(utils::workers_for(0U) == 0U);
    REQUIRE(utils::workers_for(1U) == 1U);
    REQUIRE(utils::workers_for(3U) == 3U);
    REQUIRE(utils::workers_for(100U) == 4U);
    // The count is used as given, also above the logical CPUs.
    const int many = logical_cpus() + 5;
    set_application_threads(many);
    REQUIRE(utils::workers_for(static_cast<std::size_t>(many) + 1U) ==
            static_cast<unsigned>(many));
}

TEST_CASE("An exception of a parallel item reaches the caller", "[threads]") {
    // Items 3 and 5 fail, item 3 last: the caller gets the exception of the
    // lowest one, as from one thread. Items after them take a while, so a loop
    // that went on handing them out would start them all.
    constexpr std::size_t items = 200;
    std::atomic<std::size_t> started{0};
    const auto run = [&](unsigned threads) {
        utils::parallel_for_index(items, threads, [&](std::size_t index) {
            started.fetch_add(1);
            if (index == 5) {
                throw std::runtime_error("item 5 failed");
            }
            if (index >= 3) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            if (index == 3) {
                throw std::runtime_error("item 3 failed");
            }
        });
    };
    for (const unsigned threads : {1U, 2U, 8U}) {
        CAPTURE(threads);
        started = 0;
        CHECK_THROWS_WITH(run(threads),
                          Catch::Matchers::Equals("item 3 failed"));
        CHECK(started.load() < items);
    }
}
