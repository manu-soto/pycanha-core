#include "pycanha-core/utils/threads.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <exception>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>

#if PYCANHA_USE_MKL
#include <mkl_service.h>
#endif

#ifdef _WIN32
// Without it, <windows.h> defines min and max macros that break std::max.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <cstdint>
#endif

#ifdef __APPLE__
#include <sys/sysctl.h>

#include <cstdlib>
#endif

#ifdef __linux__
#include <sched.h>
#include <unistd.h>

#include <ctime>
#include <fstream>
#include <set>
#endif

namespace pycanha {

namespace {

// 0 while the default is in use.
std::atomic<int>& chosen_solver_threads() {
    static std::atomic<int> count{0};
    return count;
}

std::atomic<int>& chosen_application_threads() {
    static std::atomic<int> count{0};
    return count;
}

void store_threads(std::atomic<int>& chosen, int threads) {
    if (threads < 0) {
        throw std::invalid_argument("The thread count cannot be negative");
    }
    chosen.store(threads, std::memory_order_relaxed);
}

#if defined(_WIN32) || defined(__linux__)
// CPU seconds of every logical CPU outside its idle time, of this process, and
// the time of the reading.
struct CpuTimes {
    double busy = 0.0;
    double own = 0.0;
    double wall = 0.0;
};

[[nodiscard]] double steady_seconds() {
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
#endif

#ifdef _WIN32
[[nodiscard]] double filetime_seconds(const FILETIME& time) {
    constexpr double tick = 1e-7;  // 100 ns
    constexpr unsigned shift = 32;
    return tick *
           static_cast<double>(
               (static_cast<std::uint64_t>(time.dwHighDateTime) << shift) |
               time.dwLowDateTime);
}

[[nodiscard]] std::optional<CpuTimes> read_cpu_times() {
    FILETIME idle{};
    FILETIME kernel{};
    FILETIME user{};
    FILETIME created{};
    FILETIME exited{};
    FILETIME own_kernel{};
    FILETIME own_user{};
    if (GetSystemTimes(&idle, &kernel, &user) == FALSE ||
        GetProcessTimes(GetCurrentProcess(), &created, &exited, &own_kernel,
                        &own_user) == FALSE) {
        return std::nullopt;
    }
    // The kernel time of the system includes its idle time.
    return CpuTimes{
        .busy = filetime_seconds(kernel) + filetime_seconds(user) -
                filetime_seconds(idle),
        .own = filetime_seconds(own_kernel) + filetime_seconds(own_user),
        .wall = steady_seconds()};
}
#endif

#ifdef __linux__
[[nodiscard]] std::optional<CpuTimes> read_cpu_times() {
    // First line of /proc/stat: cpu user nice system idle iowait irq softirq
    // steal ..., in clock ticks over every logical CPU.
    std::ifstream stat("/proc/stat");
    std::string label;
    std::array<double, 8> ticks{};
    if (!(stat >> label) || label != "cpu") {
        return std::nullopt;
    }
    for (double& value : ticks) {
        if (!(stat >> value)) {
            return std::nullopt;
        }
    }
    constexpr std::size_t idle = 3;
    constexpr std::size_t iowait = 4;
    double busy = 0.0;
    for (std::size_t field = 0; field < ticks.size(); ++field) {
        if (field != idle && field != iowait) {
            busy += ticks.at(field);
        }
    }
    const auto per_second = sysconf(_SC_CLK_TCK);
    // The user and system time of every thread of the process.
    const std::clock_t own = std::clock();
    if (per_second <= 0 || own == static_cast<std::clock_t>(-1)) {
        return std::nullopt;
    }
    return CpuTimes{
        .busy = busy / static_cast<double>(per_second),
        .own = static_cast<double>(own) / static_cast<double>(CLOCKS_PER_SEC),
        .wall = steady_seconds()};
}
#endif

#ifdef _WIN32
// The physical cores with at least one logical CPU in the process's affinity
// mask, else the logical CPUs. The mask covers one processor group: with more
// than one group (over 64 logical CPUs) every core counts.
[[nodiscard]] int count_physical_cores() {
    DWORD_PTR process_mask = 0;
    DWORD_PTR system_mask = 0;
    const bool masked =
        (GetActiveProcessorGroupCount() == 1) &&
        (GetProcessAffinityMask(GetCurrentProcess(), &process_mask,
                                &system_mask) != FALSE) &&
        (process_mask != 0);
    DWORD length = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &length);
    if (length == 0) {
        return logical_cpus();
    }
    std::string buffer(length, '\0');
    auto* const first = static_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(
        static_cast<void*>(buffer.data()));
    if (GetLogicalProcessorInformationEx(RelationProcessorCore, first,
                                         &length) == FALSE) {
        return logical_cpus();
    }
    // Variable-size records, one per core; a core's logical CPUs are all in
    // one group, so its first group mask holds them.
    int cores = 0;
    for (DWORD offset = 0; offset < length;) {
        const auto* const record =
            static_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(
                static_cast<const void*>(&buffer.at(offset)));
        if (!masked ||
            ((record->Processor.GroupMask[0].Mask & process_mask) != 0)) {
            ++cores;
        }
        offset += record->Size;
    }
    return std::max(cores, 1);
}
#endif

#ifdef __APPLE__
[[nodiscard]] int count_physical_cores() {
    int cores = 0;
    std::size_t size = sizeof(cores);
    if ((sysctlbyname("hw.physicalcpu", &cores, &size, nullptr, 0) != 0) ||
        (cores < 1)) {
        return logical_cpus();
    }
    return cores;
}
#endif

#ifdef __linux__
[[nodiscard]] int count_physical_cores() {
    // Logical CPUs of one core list the same siblings: count the distinct
    // lists over the CPUs this process may use.
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
        return logical_cpus();
    }
    std::set<std::string> cores;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (CPU_ISSET(cpu, &allowed) == 0) {
            continue;
        }
        const std::string topology =
            "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/";
        std::ifstream siblings(topology + "core_cpus_list");
        if (!siblings) {
            siblings.open(topology + "thread_siblings_list");
        }
        std::string list;
        if (!std::getline(siblings, list)) {
            return logical_cpus();
        }
        cores.insert(list);
    }
    return cores.empty() ? logical_cpus() : static_cast<int>(cores.size());
}
#endif

#if !defined(_WIN32) && !defined(__APPLE__) && !defined(__linux__)
[[nodiscard]] int count_physical_cores() { return logical_cpus(); }
#endif

#if defined(_WIN32) || defined(__linux__)
[[nodiscard]] std::optional<CpuTimes> cpu_times_at_load() noexcept {
    try {
        return read_cpu_times();
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

// The first measurement of other_busy_cpus() starts when the library is
// loaded, so that no call has to wait for an interval to measure over.
const std::optional<CpuTimes> loaded_cpu_times = cpu_times_at_load();
#endif

}  // namespace

int logical_cpus() noexcept {
    return std::max(static_cast<int>(std::thread::hardware_concurrency()), 1);
}

std::optional<double> other_busy_cpus() {
#if defined(_WIN32) || defined(__linux__)
    static std::mutex mutex;
    static std::optional<CpuTimes> last = loaded_cpu_times;
    const std::scoped_lock lock(mutex);
    constexpr double shortest = 0.1;  // [s]
    const std::optional<CpuTimes> now = read_cpu_times();
    if (!now.has_value()) {
        return std::nullopt;
    }
    if (!last.has_value()) {
        // The reading at load failed: the measurement starts here.
        last = now;
        return std::nullopt;
    }
    // Over a shorter interval the system's clock ticks tell too little. No
    // waiting (a solve would pay it): the next call measures from the same
    // start.
    const double wall = now->wall - last->wall;
    if (wall < shortest) {
        return std::nullopt;
    }
    const double other =
        ((now->busy - last->busy) - (now->own - last->own)) / wall;
    last = now;
    return std::max(other, 0.0);
#elifdef __APPLE__
    std::array<double, 1> load{};
    if (getloadavg(load.data(), 1) != 1) {
        return std::nullopt;
    }
    return load[0];
#else
    return std::nullopt;
#endif
}

int physical_cores() noexcept {
    static const int cores = [] {
        try {
            return count_physical_cores();
        } catch (const std::exception&) {
            return logical_cpus();
        }
    }();
    return cores;
}

int solver_threads() noexcept {
    const int chosen = chosen_solver_threads().load(std::memory_order_relaxed);
    if (chosen > 0) {
        return chosen;
    }
#if PYCANHA_USE_MKL
    // MKL_NUM_THREADS when set, else the physical cores.
    return std::max(mkl_get_max_threads(), 1);
#else
    return physical_cores();
#endif
}

int application_threads() noexcept {
    const int chosen =
        chosen_application_threads().load(std::memory_order_relaxed);
    return chosen > 0 ? chosen : logical_cpus();
}

void set_threads(int threads) {
    set_solver_threads(threads);
    set_application_threads(threads);
}

void set_solver_threads(int threads) {
    store_threads(chosen_solver_threads(), threads);
}

void set_application_threads(int threads) {
    store_threads(chosen_application_threads(), threads);
}

}  // namespace pycanha
