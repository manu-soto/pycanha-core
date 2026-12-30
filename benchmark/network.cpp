// Network family: a synthetic thermal network of side^3 diffusive nodes on a
// cubic lattice plus one boundary node for deep space.
//
// - Conduction between lattice neighbours (3 couplings per node).
// - Radiation inside the block: each node to the nodes two cells away along
//   each axis and to its three face-diagonal neighbours (6 per node), so the
//   matrix is wider than the conduction stencil, as in a real model.
// - The nodes on the outer faces radiate to space, with a total area that
//   grows with the volume, so the temperatures stay near 250 K at any size.
// - One node in ten has no capacity (an arithmetic node) and one in five
//   dissipates power.
// Every value comes from a fixed pseudo-random sequence: the same size gives
// the same network on every machine.

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "harness.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/steady_state.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"

namespace pycanha::benchmark {

namespace {

using Clock = std::chrono::steady_clock;
using Model = pycanha::ThermalMathematicalModel;

constexpr double space_temperature = 3.0;  // [K]
constexpr double time_step = 10.0;         // [s]
constexpr int steps_per_output = 10;
constexpr double load_fraction_check = 1e-3;  // steady energy balance

[[nodiscard]] double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// SplitMix64: a small generator with a fixed stream (no platform-dependent
// distribution), so every machine builds the same network.
class Sequence {
  public:
    explicit Sequence(std::uint64_t seed) : _state(seed) {}

    // Uniform in [0, 1).
    [[nodiscard]] double next() {
        _state += 0x9E3779B97F4A7C15ULL;
        std::uint64_t z = _state;
        z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
        z ^= z >> 31U;
        return static_cast<double>(z >> 11U) * 0x1.0p-53;
    }

  private:
    std::uint64_t _state;
};

struct Coupling {
    NodeNum first = 0;
    NodeNum second = 0;
    double value = 0.0;
};

// The network as plain arrays, before it goes into a model.
struct NetworkData {
    int side = 0;
    NodeNum space = 0;
    std::vector<NodeNum> numbers;
    std::vector<double> temperature;
    std::vector<double> capacity;
    std::vector<double> load;
    std::vector<Coupling> conductive;
    std::vector<Coupling> radiative;
    double total_load = 0.0;
};

[[nodiscard]] NodeNum lattice_node(int side, int x, int y, int z) {
    return static_cast<NodeNum>(1 + x + (side * (y + (side * z))));
}

[[nodiscard]] bool on_surface(int side, int x, int y, int z) {
    const int last = side - 1;
    return x == 0 || y == 0 || z == 0 || x == last || y == last || z == last;
}

void add_nodes(NetworkData& data, Sequence& random) {
    const int count = data.side * data.side * data.side;
    for (int k = 0; k < count; ++k) {
        data.numbers.push_back(static_cast<NodeNum>(k + 1));
        data.temperature.push_back(270.0 + (20.0 * random.next()));
        const double capacity = 50.0 * std::exp(2.0 * random.next());
        data.capacity.push_back(k % 10 == 0 ? 0.0 : capacity);
        const double load = 0.25 + (0.5 * random.next());
        data.load.push_back(k % 5 == 1 ? load : 0.0);
        data.total_load += data.load.back();
    }
    data.space = static_cast<NodeNum>(count + 1);
}

// The couplings that leave node (x, y, z) towards larger coordinates.
void add_node_couplings(NetworkData& data, Sequence& random, int x, int y,
                        int z) {
    const int side = data.side;
    const NodeNum node = lattice_node(side, x, y, z);
    const auto inside = [side](int a, int b, int c) {
        return a < side && b < side && c < side;
    };
    struct Offset {
        int dx;
        int dy;
        int dz;
        bool conductive;
    };
    static constexpr std::array<Offset, 9> offsets{
        {{.dx = 1, .dy = 0, .dz = 0, .conductive = true},
         {.dx = 0, .dy = 1, .dz = 0, .conductive = true},
         {.dx = 0, .dy = 0, .dz = 1, .conductive = true},
         {.dx = 2, .dy = 0, .dz = 0, .conductive = false},
         {.dx = 0, .dy = 2, .dz = 0, .conductive = false},
         {.dx = 0, .dy = 0, .dz = 2, .conductive = false},
         {.dx = 1, .dy = 1, .dz = 0, .conductive = false},
         {.dx = 1, .dy = 0, .dz = 1, .conductive = false},
         {.dx = 0, .dy = 1, .dz = 1, .conductive = false}}};
    for (const Offset& offset : offsets) {
        if (!inside(x + offset.dx, y + offset.dy, z + offset.dz)) {
            continue;
        }
        const NodeNum other =
            lattice_node(side, x + offset.dx, y + offset.dy, z + offset.dz);
        if (offset.conductive) {
            data.conductive.push_back({.first = node,
                                       .second = other,
                                       .value = 0.05 + (0.5 * random.next())});
        } else {
            data.radiative.push_back({.first = node,
                                      .second = other,
                                      .value = 2e-3 * (0.5 + random.next())});
        }
    }
    if (on_surface(side, x, y, z)) {
        data.radiative.push_back({.first = node,
                                  .second = data.space,
                                  .value = 7.5e-5 * static_cast<double>(side) *
                                           (0.5 + random.next())});
    }
}

[[nodiscard]] NetworkData make_network(int side) {
    NetworkData data;
    data.side = side;
    Sequence random(0x5EEDULL + static_cast<std::uint64_t>(side));
    add_nodes(data, random);
    for (int z = 0; z < side; ++z) {
        for (int y = 0; y < side; ++y) {
            for (int x = 0; x < side; ++x) {
                add_node_couplings(data, random, x, y, z);
            }
        }
    }
    return data;
}

// The network into a model one call per node and per coupling, the way a
// reader or a script builds it.
[[nodiscard]] std::shared_ptr<Model> build_by_item(const NetworkData& data) {
    auto model = std::make_shared<Model>("benchmark_network");
    for (std::size_t i = 0; i < data.numbers.size(); ++i) {
        pycanha::Node node(data.numbers[i]);
        node.set_T(data.temperature[i]);
        node.set_C(data.capacity[i]);
        node.set_qi(data.load[i]);
        model->add_node(node);
    }
    pycanha::Node space(data.space);
    space.set_type(static_cast<char>(pycanha::BOUNDARY_NODE));
    space.set_T(space_temperature);
    model->add_node(space);
    for (const Coupling& coupling : data.conductive) {
        model->add_conductive_coupling(coupling.first, coupling.second,
                                       coupling.value);
    }
    for (const Coupling& coupling : data.radiative) {
        model->add_radiative_coupling(coupling.first, coupling.second,
                                      coupling.value);
    }
    return model;
}

void split(const std::vector<Coupling>& couplings, std::vector<NodeNum>& first,
           std::vector<NodeNum>& second, std::vector<double>& values) {
    first.reserve(couplings.size());
    second.reserve(couplings.size());
    values.reserve(couplings.size());
    for (const Coupling& coupling : couplings) {
        first.push_back(coupling.first);
        second.push_back(coupling.second);
        values.push_back(coupling.value);
    }
}

// The same network through the bulk calls.
[[nodiscard]] std::shared_ptr<Model> build_in_bulk(const NetworkData& data) {
    auto model = std::make_shared<Model>("benchmark_network");
    pycanha::NodeBatch diffusive;
    diffusive.numbers = data.numbers;
    diffusive.temperature = data.temperature;
    diffusive.capacity = data.capacity;
    diffusive.qi = data.load;
    static_cast<void>(model->add_nodes(diffusive));
    const std::vector<NodeNum> space_number{data.space};
    const std::vector<double> space_temperatures{space_temperature};
    pycanha::NodeBatch boundary;
    boundary.type = 'B';
    boundary.numbers = space_number;
    boundary.temperature = space_temperatures;
    static_cast<void>(model->add_nodes(boundary));
    std::vector<NodeNum> first;
    std::vector<NodeNum> second;
    std::vector<double> values;
    split(data.conductive, first, second, values);
    static_cast<void>(model->add_conductive_couplings(first, second, values));
    first.clear();
    second.clear();
    values.clear();
    split(data.radiative, first, second, values);
    static_cast<void>(model->add_radiative_couplings(first, second, values));
    return model;
}

[[nodiscard]] double mean_temperature(Model& model, const NetworkData& data) {
    const double sum =
        std::accumulate(data.numbers.begin(), data.numbers.end(), 0.0,
                        [&model](double total, NodeNum number) {
                            return total + model.nodes().get_T(number);
                        });
    return sum / static_cast<double>(data.numbers.size());
}

void check_temperatures(Model& model, const NetworkData& data) {
    for (const NodeNum number : data.numbers) {
        const double temperature = model.nodes().get_T(number);
        if (!std::isfinite(temperature) || temperature < space_temperature ||
            temperature > 2000.0) {
            throw CheckFailure("node " + std::to_string(number) + " ends at " +
                               std::to_string(temperature) + " K");
        }
    }
}

// Power radiated to space against the dissipated power, at steady state.
void check_balance(Model& model, const NetworkData& data) {
    double radiated = 0.0;
    const double space4 = std::pow(space_temperature, 4);
    for (const Coupling& coupling : data.radiative) {
        if (coupling.second == data.space) {
            const double temperature = model.nodes().get_T(coupling.first);
            radiated += coupling.value * pycanha::STF_BOLTZ *
                        (std::pow(temperature, 4) - space4);
        }
    }
    const double imbalance = std::abs(radiated - data.total_load);
    if (imbalance > load_fraction_check * data.total_load) {
        throw CheckFailure("steady state radiates " + std::to_string(radiated) +
                           " W for " + std::to_string(data.total_load) +
                           " W dissipated");
    }
}

[[nodiscard]] double node_count(const NetworkData& data) {
    return static_cast<double>(data.numbers.size() + 1);
}

using Builder = std::shared_ptr<Model> (*)(const NetworkData&);

[[nodiscard]] Measurement measure_build(const Sizes& sizes, Builder build) {
    const NetworkData data = make_network(sizes.lattice_side);
    std::shared_ptr<Model> model;
    const auto [seconds, iterations] =
        time_repeated([&] { model = build(data); }, sizes.min_seconds);
    const auto nodes = static_cast<double>(model->nodes().num_nodes());
    if (nodes != node_count(data)) {
        throw CheckFailure("the model holds " + std::to_string(nodes) +
                           " nodes");
    }
    return {.seconds = seconds,
            .result = static_cast<double>(data.conductive.size() +
                                          data.radiative.size()),
            .size = node_count(data),
            .iterations = iterations};
}

[[nodiscard]] Measurement run_build(const Sizes& sizes) {
    return measure_build(sizes, build_by_item);
}

[[nodiscard]] Measurement run_build_bulk(const Sizes& sizes) {
    return measure_build(sizes, build_in_bulk);
}

[[nodiscard]] Measurement run_steady(const Sizes& sizes) {
    const NetworkData data = make_network(sizes.lattice_side);
    const auto model = build_in_bulk(data);
    pycanha::solvers::steady::SteadyState solver(model);
    const auto start = Clock::now();
    solver.initialize();
    solver.solve();
    const double seconds = seconds_since(start);
    check_temperatures(*model, data);
    check_balance(*model, data);
    return {.seconds = seconds,
            .result = mean_temperature(*model, data),
            .size = node_count(data),
            .iterations = 1};
}

[[nodiscard]] Measurement run_transient(const Sizes& sizes) {
    const NetworkData data = make_network(sizes.lattice_side);
    const auto model = build_in_bulk(data);
    pycanha::solvers::transient::CrankNicolson solver(model);
    const double end_time = time_step * sizes.transient_steps;
    solver.set_simulation_time(0.0, end_time, time_step,
                               time_step * steps_per_output);
    const auto start = Clock::now();
    solver.initialize();
    solver.solve();
    const double seconds = seconds_since(start);
    check_temperatures(*model, data);
    return {.seconds = seconds,
            .result = mean_temperature(*model, data),
            .size = node_count(data),
            .iterations = 1};
}

// From temperatures far from the steady state towards it: the steps grow
// from seconds to hours. With capacities that follow the temperatures through
// a callback, every step is also taken whole.
[[nodiscard]] Measurement measure_adaptive(const Sizes& sizes,
                                           bool capacities_follow) {
    const NetworkData data = make_network(sizes.lattice_side);
    const auto model = build_in_bulk(data);
    if (capacities_follow) {
        Model& network = *model;
        model->python_extern_callback_solver_loop = [&network, &data] {
            for (std::size_t k = 0; k < data.numbers.size(); ++k) {
                if (data.capacity[k] > 0.0) {
                    const double temperature =
                        network.nodes().get_T(data.numbers[k]);
                    network.nodes().set_C(
                        data.numbers[k],
                        data.capacity[k] *
                            (1.0 + (0.002 * (temperature - 270.0))));
                }
            }
        };
        model->python_callbacks_active = true;
    }
    pycanha::solvers::transient::CrankNicolson solver(model);
    pycanha::solvers::Settings settings;
    settings.time_step_mode = pycanha::solvers::TimeStepMode::ADAPTIVE;
    settings.start_time = 0.0;
    settings.end_time = 50.0 * time_step * sizes.transient_steps;
    settings.time_step = time_step;
    settings.output_interval = settings.end_time;
    solver.set_settings(settings);
    const auto start = Clock::now();
    solver.initialize();
    solver.solve();
    const double seconds = seconds_since(start);
    check_temperatures(*model, data);
    return {.seconds = seconds,
            .result = mean_temperature(*model, data),
            .size = node_count(data),
            .iterations = 1};
}

[[nodiscard]] Measurement run_adaptive(const Sizes& sizes) {
    return measure_adaptive(sizes, /*capacities_follow=*/false);
}

[[nodiscard]] Measurement run_adaptive_callback(const Sizes& sizes) {
    return measure_adaptive(sizes, /*capacities_follow=*/true);
}

}  // namespace

std::vector<Case> network_cases() {
    return {
        {.name = "network.build",
         .description = "add the nodes and couplings one call at a time",
         .size_unit = "nodes",
         .result_name = "couplings",
         .needs_gpu = false,
         .run = run_build},
        {.name = "network.build_bulk",
         .description = "add the nodes and couplings with the bulk calls",
         .size_unit = "nodes",
         .result_name = "couplings",
         .needs_gpu = false,
         .run = run_build_bulk},
        {.name = "network.steady",
         .description = "steady state with radiation, default settings",
         .size_unit = "nodes",
         .result_name = "mean T [K]",
         .needs_gpu = false,
         .run = run_steady},
        {.name = "network.transient",
         .description = "Crank-Nicolson transient, default settings",
         .size_unit = "nodes",
         .result_name = "mean T [K]",
         .needs_gpu = false,
         .run = run_transient},
        {.name = "network.adaptive",
         .description = "Crank-Nicolson transient with adaptive steps",
         .size_unit = "nodes",
         .result_name = "mean T [K]",
         .needs_gpu = false,
         .run = run_adaptive},
        {.name = "network.adaptive_callback",
         .description = "the same with capacities that a callback changes",
         .size_unit = "nodes",
         .result_name = "mean T [K]",
         .needs_gpu = false,
         .run = run_adaptive_callback},
    };
}

}  // namespace pycanha::benchmark
