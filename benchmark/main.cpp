// Synthetic benchmarks of pycanha-core: a thermal network of N nodes, a
// spacecraft scene of N faces and an orbit. See benchmark/README.md.
//
//   benchmarks [--size smoke|small|medium|large] [--nodes N] [--faces N]
//              [--case TEXT]... [--repeat R] [--json FILE] [--label TEXT]
//              [--list] [--smoke]

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "harness.hpp"
#include "pycanha-core/radiative/device.hpp"

namespace {

using pycanha::benchmark::Case;
using pycanha::benchmark::CaseReport;
using pycanha::benchmark::CheckFailure;
using pycanha::benchmark::Measurement;
using pycanha::benchmark::Sizes;

struct Options {
    Sizes sizes;
    int nodes = 0;
    int faces = 0;
    int repeat = 3;
    bool repeat_given = false;
    std::optional<double> min_seconds;
    bool list = false;
    std::vector<std::string> filters;
    std::string json;
    std::string label;
};

class UsageError : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

constexpr std::string_view usage =
    "usage: benchmarks [--size smoke|small|medium|large] [--nodes N]\n"
    "                  [--faces N] [--case TEXT]... [--repeat R]\n"
    "                  [--json FILE] [--label TEXT] [--min-seconds S]\n"
    "                  [--list] [--smoke]\n"
    "  --case TEXT  run only the cases whose name contains TEXT (several\n"
    "               --case options, or TEXT,TEXT, select the union)\n"
    "  --min-seconds S  a case whose work is shorter repeats it for S\n"
    "               seconds and reports the mean (0.2; 0 in smoke)\n"
    "  --smoke      --size smoke --repeat 1: every case once, at a tiny size,\n"
    "               with its consistency checks (the ctest entry)\n";

[[nodiscard]] int to_int(const std::string& option, const std::string& text) {
    std::istringstream in(text);
    int value = 0;
    if (!(in >> value) || !in.eof() || value < 0) {
        throw UsageError(option + " needs a whole number, not '" + text + "'");
    }
    return value;
}

[[nodiscard]] double to_seconds(const std::string& option,
                                const std::string& text) {
    std::istringstream in(text);
    double value = 0.0;
    if (!(in >> value) || !in.eof() || !(value >= 0.0)) {
        throw UsageError(option + " needs a time in seconds, not '" + text +
                         "'");
    }
    return value;
}

void set_size(Options& options, const std::string& name) {
    const std::optional<Sizes> sizes = pycanha::benchmark::preset(name);
    if (!sizes.has_value()) {
        throw UsageError("unknown size '" + name + "'");
    }
    options.sizes = *sizes;
}

void add_filters(Options& options, const std::string& text) {
    std::istringstream in(text);
    std::string part;
    while (std::getline(in, part, ',')) {
        if (!part.empty()) {
            options.filters.push_back(part);
        }
    }
}

// Applies one option that takes a value.
void apply(Options& options, const std::string& option,
           const std::string& value) {
    if (option == "--size") {
        set_size(options, value);
    } else if (option == "--nodes") {
        options.nodes = to_int(option, value);
    } else if (option == "--faces") {
        options.faces = to_int(option, value);
    } else if (option == "--case") {
        add_filters(options, value);
    } else if (option == "--repeat") {
        options.repeat = to_int(option, value);
        options.repeat_given = true;
    } else if (option == "--json") {
        options.json = value;
    } else if (option == "--label") {
        options.label = value;
    } else if (option == "--min-seconds") {
        options.min_seconds = to_seconds(option, value);
    } else {
        throw UsageError("unknown option " + option);
    }
}

[[nodiscard]] Options parse(std::span<char*> arguments) {
    Options options;
    for (std::size_t i = 1; i < arguments.size(); ++i) {
        const std::string option = arguments[i];
        if (option == "--list") {
            options.list = true;
        } else if (option == "--smoke") {
            set_size(options, "smoke");
            options.repeat = 1;
            options.repeat_given = true;
        } else if (option == "--help" || option == "-h") {
            throw UsageError("");
        } else if (i + 1 < arguments.size()) {
            apply(options, option, arguments[++i]);
        } else {
            throw UsageError(option + " needs a value");
        }
    }
    if (!options.repeat_given && options.sizes.name == "smoke") {
        options.repeat = 1;
    }
    if (options.repeat < 1) {
        throw UsageError("--repeat must be at least 1");
    }
    pycanha::benchmark::scale_to(options.sizes, options.nodes, options.faces);
    if (options.min_seconds.has_value()) {
        options.sizes.min_seconds = *options.min_seconds;
    }
    return options;
}

[[nodiscard]] std::vector<Case> selected_cases(const Options& options) {
    std::vector<Case> all = pycanha::benchmark::network_cases();
    std::ranges::move(pycanha::benchmark::scene_cases(),
                      std::back_inserter(all));
    if (options.filters.empty()) {
        return all;
    }
    const auto wanted = [&options](const Case& bench) {
        return std::ranges::any_of(options.filters,
                                   [&bench](const std::string& filter) {
                                       return bench.name.contains(filter);
                                   });
    };
    std::vector<Case> selected;
    std::ranges::copy_if(all, std::back_inserter(selected), wanted);
    return selected;
}

// The name of the ray-tracing device, or "none".
[[nodiscard]] std::string device_name() {
    if (!pycanha::radiative::is_available()) {
        return "none";
    }
    return pycanha::radiative::Device::create().info().name;
}

[[nodiscard]] CaseReport run_case(const Case& bench, const Options& options,
                                  bool gpu) {
    CaseReport report;
    report.bench = &bench;
    if (bench.needs_gpu && !gpu) {
        report.status = "skipped";
        report.note = "no ray-tracing device";
        return report;
    }
    for (int run = 0; run < options.repeat; ++run) {
        try {
            const Measurement measurement = bench.run(options.sizes);
            report.runs.push_back(measurement);
            std::cerr << bench.name << " run " << (run + 1) << ": "
                      << measurement.seconds << " s\n";
        } catch (const CheckFailure& failure) {
            report.status = "failed";
            report.note = failure.what();
            break;
        } catch (const std::exception& error) {
            report.status = "failed";
            report.note = std::string("error: ") + error.what();
            break;
        }
    }
    return report;
}

void list_cases(const std::vector<Case>& cases) {
    for (const Case& bench : cases) {
        std::cout << bench.name << (bench.needs_gpu ? "  [gpu]  " : "  ")
                  << bench.description << '\n';
    }
}

[[nodiscard]] int run(std::span<char*> arguments) {
    const Options options = parse(arguments);
    const std::vector<Case> cases = selected_cases(options);
    if (options.list) {
        list_cases(cases);
        return EXIT_SUCCESS;
    }
    pycanha::benchmark::RunInfo info;
    info.label = options.label;
    info.device = device_name();
    info.repeat = options.repeat;
    std::vector<CaseReport> reports;
    reports.reserve(cases.size());
    bool failed = false;
    for (const Case& bench : cases) {
        reports.push_back(run_case(bench, options, info.device != "none"));
        failed = failed || reports.back().status == "failed";
    }
    pycanha::benchmark::write_table(std::cout, reports);
    if (!options.json.empty()) {
        std::ofstream out(options.json);
        pycanha::benchmark::write_json(out, info, options.sizes, reports);
        if (!out) {
            std::cerr << "could not write " << options.json << '\n';
            return EXIT_FAILURE;
        }
    }
    return failed ? EXIT_FAILURE : EXIT_SUCCESS;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(std::span<char*>(argv, static_cast<std::size_t>(argc)));
    } catch (const UsageError& error) {
        const std::string_view message = error.what();
        if (!message.empty()) {
            std::cerr << message << '\n';
        }
        std::cerr << usage;
        return message.empty() ? EXIT_SUCCESS : 2;
    } catch (const std::exception& error) {
        std::cerr << "benchmarks: " << error.what() << '\n';
        return EXIT_FAILURE;
    } catch (...) {
        std::cerr << "benchmarks: unknown error\n";
        return EXIT_FAILURE;
    }
}
