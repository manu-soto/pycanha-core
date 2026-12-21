#pragma once

// Benchmark harness: the case registry, the problem sizes and the JSON
// report. A case builds its synthetic problem, times only the part it
// measures and returns that time with one number of its result (a checksum
// of the work done, so a faster run that computes something else shows).

#include <chrono>
#include <cstdint>
#include <functional>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pycanha::benchmark {

// Problem sizes of one run. The presets are scaled so that on a desktop
// GPU and CPU each case takes between a tenth of a second and a few seconds
// at "medium"; "smoke" only checks that every case runs and is consistent.
struct Sizes {
    std::string name = "medium";
    int lattice_side = 20;      // network: side^3 nodes
    int transient_steps = 100;  // network: Crank-Nicolson steps
    int fins = 3;               // scene: fins inside the open box
    int mesh_divisions = 25;    // scene: divisions per plate side
    std::uint64_t rays_per_face = 1'000;
    int orbit_positions = 12;  // orbit: positions per period
    std::uint64_t orbit_rays_per_face = 200;
    // A case whose timed work is shorter than this repeats it until this
    // much time has passed and reports the mean (0: the work once).
    double min_seconds = 0.2;
};

// "smoke", "small", "medium" or "large"; std::nullopt for another name.
[[nodiscard]] std::optional<Sizes> preset(const std::string& name);

// Sizes for a target number of nodes and faces (0 keeps the preset's).
void scale_to(Sizes& sizes, int nodes, int faces);

// One timed run of a case.
struct Measurement {
    double seconds = 0.0;  // of one execution of the timed work
    double result = 0.0;   // checksum of the work, named by Case::result_name
    double size = 0.0;     // actual problem size (nodes, faces, positions)
    int iterations = 1;    // executions averaged into `seconds`
};

// Mean wall time [s] of `work` and the number of calls: called at least
// once, then again until `min_seconds` have passed in total (a timer's
// resolution and the scheduler's noise matter less on a longer interval).
template <typename Work>
[[nodiscard]] std::pair<double, int> time_repeated(const Work& work,
                                                   double min_seconds) {
    using Clock = std::chrono::steady_clock;
    constexpr int max_iterations = 100'000;
    int iterations = 0;
    double elapsed = 0.0;
    const auto start = Clock::now();
    while (iterations == 0 ||
           (elapsed < min_seconds && iterations < max_iterations)) {
        work();
        ++iterations;
        elapsed = std::chrono::duration<double>(Clock::now() - start).count();
    }
    return {elapsed / static_cast<double>(iterations), iterations};
}

// A failed consistency check of a case (the smoke test turns it into a
// non-zero exit code).
class CheckFailure : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

using CaseFunction = std::function<Measurement(const Sizes&)>;

struct Case {
    std::string name;         // "family.case", e.g. "network.transient"
    std::string description;  // one line
    std::string size_unit;    // "nodes", "faces", "positions"
    std::string result_name;  // what Measurement::result is
    bool needs_gpu = false;   // skipped without a ray-tracing device
    CaseFunction run;
};

// Outcome of every repetition of one case.
struct CaseReport {
    const Case* bench = nullptr;
    std::string status = "ok";  // "ok", "skipped" or "failed"
    std::string note;
    std::vector<Measurement> runs;
};

// Machine and build the report was made on.
struct RunInfo {
    std::string label;
    std::string device = "none";
    int repeat = 0;
};

// Shortest and median of the runs' times [s]; 0 without runs.
[[nodiscard]] double min_seconds(const CaseReport& report);
[[nodiscard]] double median_seconds(const CaseReport& report);

// The report as JSON (schema "pycanha-benchmarks/1", read by compare.py).
void write_json(std::ostream& out, const RunInfo& info, const Sizes& sizes,
                const std::vector<CaseReport>& reports);

// A plain-text table of the reports for the console.
void write_table(std::ostream& out, const std::vector<CaseReport>& reports);

// The cases of each family (network.cpp, scene.cpp).
[[nodiscard]] std::vector<Case> network_cases();
[[nodiscard]] std::vector<Case> scene_cases();

}  // namespace pycanha::benchmark
