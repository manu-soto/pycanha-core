#include "harness.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <optional>
#include <ostream>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "pycanha-core/config.hpp"

namespace pycanha::benchmark {

namespace {

[[nodiscard]] std::string json_string(std::string_view text) {
    std::ostringstream out;
    out << '"';
    for (const char c : text) {
        switch (c) {
            case '"':
                out << "\\\"";
                break;
            case '\\':
                out << "\\\\";
                break;
            case '\n':
                out << "\\n";
                break;
            case '\t':
                out << "\\t";
                break;
            default:
                if (static_cast<unsigned char>(c) < 0x20U) {
                    out << ' ';
                } else {
                    out << c;
                }
        }
    }
    out << '"';
    return out.str();
}

[[nodiscard]] std::string json_number(double value) {
    if (!std::isfinite(value)) {
        return "null";
    }
    std::ostringstream out;
    out << std::setprecision(17) << value;
    return out.str();
}

[[nodiscard]] std::vector<double> sorted_seconds(const CaseReport& report) {
    std::vector<double> seconds;
    seconds.reserve(report.runs.size());
    for (const Measurement& run : report.runs) {
        seconds.push_back(run.seconds);
    }
    std::ranges::sort(seconds);
    return seconds;
}

[[nodiscard]] std::string_view os_name() {
#if defined(_WIN32)
    return "windows";
#elif defined(__APPLE__)
    return "macos";
#elif defined(__linux__)
    return "linux";
#else
    return "unknown";
#endif
}

void write_sizes(std::ostream& out, const Sizes& sizes) {
    out << "  \"sizes\": {\"name\": " << json_string(sizes.name)
        << ", \"lattice_side\": " << sizes.lattice_side
        << ", \"transient_steps\": " << sizes.transient_steps
        << ", \"fins\": " << sizes.fins
        << ", \"mesh_divisions\": " << sizes.mesh_divisions
        << ", \"rays_per_face\": " << sizes.rays_per_face
        << ", \"orbit_positions\": " << sizes.orbit_positions
        << ", \"orbit_rays_per_face\": " << sizes.orbit_rays_per_face
        << ", \"min_seconds\": " << json_number(sizes.min_seconds) << "},\n";
}

void write_case(std::ostream& out, const CaseReport& report) {
    const Case& bench = *report.bench;
    const double size = report.runs.empty() ? 0.0 : report.runs.front().size;
    const double result = report.runs.empty() ? 0.0 : report.runs.back().result;
    out << "    {\"name\": " << json_string(bench.name)
        << ", \"status\": " << json_string(report.status)
        << ", \"size\": " << json_number(size)
        << ", \"size_unit\": " << json_string(bench.size_unit)
        << ", \"min\": " << json_number(min_seconds(report))
        << ", \"median\": " << json_number(median_seconds(report))
        << ", \"times\": [";
    for (std::size_t i = 0; i < report.runs.size(); ++i) {
        out << (i == 0 ? "" : ", ") << json_number(report.runs[i].seconds);
    }
    out << "], \"iterations\": [";
    for (std::size_t i = 0; i < report.runs.size(); ++i) {
        out << (i == 0 ? "" : ", ") << report.runs[i].iterations;
    }
    out << "], \"result\": " << json_number(result)
        << ", \"result_name\": " << json_string(bench.result_name)
        << ", \"note\": " << json_string(report.note) << "}";
}

}  // namespace

std::optional<Sizes> preset(const std::string& name) {
    Sizes sizes;
    sizes.name = name;
    if (name == "smoke") {
        sizes.lattice_side = 4;
        sizes.transient_steps = 5;
        sizes.fins = 1;
        sizes.mesh_divisions = 2;
        sizes.rays_per_face = 200;
        sizes.orbit_positions = 2;
        sizes.orbit_rays_per_face = 200;
        sizes.min_seconds = 0.0;
    } else if (name == "small") {
        sizes.lattice_side = 10;
        sizes.transient_steps = 50;
        sizes.mesh_divisions = 8;
        sizes.rays_per_face = 500;
        sizes.orbit_positions = 4;
    } else if (name == "large") {
        sizes.lattice_side = 40;
        sizes.mesh_divisions = 56;
        sizes.orbit_positions = 24;
    } else if (name != "medium") {
        return std::nullopt;
    }
    return sizes;
}

void scale_to(Sizes& sizes, int nodes, int faces) {
    if (nodes > 0) {
        sizes.lattice_side = std::max(2, static_cast<int>(std::lround(std::cbrt(
                                             static_cast<double>(nodes)))));
    }
    if (faces > 0) {
        // Faces = 2 sides x divisions^2 x (5 walls + fins).
        const double plates = 2.0 * (5.0 + static_cast<double>(sizes.fins));
        sizes.mesh_divisions =
            std::max(1, static_cast<int>(std::lround(
                            std::sqrt(static_cast<double>(faces) / plates))));
    }
}

double min_seconds(const CaseReport& report) {
    const std::vector<double> seconds = sorted_seconds(report);
    return seconds.empty() ? 0.0 : seconds.front();
}

double median_seconds(const CaseReport& report) {
    const std::vector<double> seconds = sorted_seconds(report);
    if (seconds.empty()) {
        return 0.0;
    }
    const std::size_t half = seconds.size() / 2;
    if (seconds.size() % 2 == 1) {
        return seconds[half];
    }
    return 0.5 * (seconds[half - 1] + seconds[half]);
}

void write_json(std::ostream& out, const RunInfo& info, const Sizes& sizes,
                const std::vector<CaseReport>& reports) {
    out << "{\n  \"schema\": \"pycanha-benchmarks/1\",\n"
        << "  \"suite\": \"pycanha-core\",\n"
        << "  \"version\": " << json_string(LIB_VERSION) << ",\n"
        << "  \"build_type\": " << json_string(LIB_BUILD_TYPE) << ",\n"
        << "  \"label\": " << json_string(info.label) << ",\n"
        << "  \"machine\": {\"os\": " << json_string(os_name())
        << ", \"cpu_threads\": " << std::thread::hardware_concurrency()
        << ", \"device\": " << json_string(info.device) << "},\n"
        << "  \"repeat\": " << info.repeat << ",\n";
    write_sizes(out, sizes);
    out << "  \"cases\": [\n";
    for (std::size_t i = 0; i < reports.size(); ++i) {
        write_case(out, reports[i]);
        out << (i + 1 < reports.size() ? ",\n" : "\n");
    }
    out << "  ]\n}\n";
}

void write_table(std::ostream& out, const std::vector<CaseReport>& reports) {
    out << std::left << std::setw(22) << "case" << std::right << std::setw(10)
        << "size" << std::setw(12) << "min [s]" << std::setw(12) << "median [s]"
        << "  result\n";
    for (const CaseReport& report : reports) {
        out << std::left << std::setw(22) << report.bench->name;
        if (report.status != "ok") {
            out << "  " << report.status << ": " << report.note << '\n';
            continue;
        }
        const double size =
            report.runs.empty() ? 0.0 : report.runs.front().size;
        const double result =
            report.runs.empty() ? 0.0 : report.runs.back().result;
        out << std::right << std::setw(10) << size << std::fixed
            << std::setprecision(4) << std::setw(12) << min_seconds(report)
            << std::setw(12) << median_seconds(report) << std::defaultfloat
            << std::setprecision(6) << "  " << result << " ("
            << report.bench->result_name << ")\n";
    }
}

}  // namespace pycanha::benchmark
