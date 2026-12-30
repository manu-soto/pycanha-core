#include "pycanha-core/tmm/heaters.hpp"

#include <Eigen/Sparse>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/entity.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/parameters/table.hpp"
#include "pycanha-core/thermaldata/timed_table.hpp"
#include "pycanha-core/tmm/couplingmatrices.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/onewaycouplings.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"

namespace pycanha {

namespace {

constexpr double nan_value = std::numeric_limits<double>::quiet_NaN();
constexpr std::uint64_t unresolved = std::numeric_limits<std::uint64_t>::max();

using RowMatrix = Eigen::SparseMatrix<double, Eigen::RowMajor>;

// One coupling of a node held at a set point: where its value is stored and
// the internal index of the node at its other end.
struct Neighbour {
    const RowMatrix* matrix{nullptr};
    Index row{0};
    Index col{0};
    Index other{0};
    bool radiative{false};
};

double measure(const std::vector<double>& temperatures,
               const std::vector<Index>& sensors, MeasureMethod method) {
    const auto temperature = [&temperatures](Index index) {
        return temperatures[to_sizet(index)];
    };
    const auto reduce = [&](double start, auto combine) {
        return std::accumulate(sensors.begin(), sensors.end(), start,
                               [&](double value, Index index) {
                                   return combine(value, temperature(index));
                               });
    };
    switch (method) {
        case MeasureMethod::MINIMUM:
            return reduce(std::numeric_limits<double>::infinity(),
                          [](double a, double b) { return std::min(a, b); });
        case MeasureMethod::MAXIMUM:
            return reduce(-std::numeric_limits<double>::infinity(),
                          [](double a, double b) { return std::max(a, b); });
        case MeasureMethod::AVERAGE:
            break;
    }
    return reduce(0.0, std::plus<>()) / static_cast<double>(sensors.size());
}

// The fraction of the power of the proportional law: one at or below `on`,
// zero at or above `off`, linear between.
double proportional_fraction(double measured, double on, double off) {
    if (measured <= on) {
        return 1.0;
    }
    if (measured >= off) {
        return 0.0;
    }
    return (off - measured) / (off - on);
}

// d(measure)/dT of the sensor nodes: of the first extreme one alone for a
// minimum or a maximum.
std::vector<HeaterSlope::Term> measure_slopes(
    const std::vector<double>& temperatures, const std::vector<Index>& sensors,
    MeasureMethod method) {
    std::vector<HeaterSlope::Term> slopes;
    if (method == MeasureMethod::AVERAGE) {
        const double share = 1.0 / static_cast<double>(sensors.size());
        slopes.reserve(sensors.size());
        std::ranges::transform(
            sensors, std::back_inserter(slopes), [share](Index sensor) {
                return HeaterSlope::Term{.node = sensor, .value = share};
            });
        return slopes;
    }
    const auto temperature = [&temperatures](Index index) {
        return temperatures[to_sizet(index)];
    };
    const auto extreme =
        method == MeasureMethod::MINIMUM
            ? std::ranges::min_element(sensors, {}, temperature)
            : std::ranges::max_element(sensors, {}, temperature);
    slopes.push_back({.node = *extreme, .value = 1.0});
    return slopes;
}

// The keys of the nodes of ROOT with these numbers.
std::vector<NodeKey> root_keys(const std::vector<NodeNum>& numbers) {
    std::vector<NodeKey> keys(numbers.size());
    std::ranges::transform(numbers, keys.begin(), [](NodeNum number) {
        return node_key::make(number, ROOT_SUBMODEL);
    });
    return keys;
}

// Gives the nodes their new keys, and to those in ROOT their new numbers.
void follow_nodes(std::vector<NodeKey>& keys, std::vector<NodeNum>& numbers,
                  const detail::NodeRenumbering& renumbering) {
    for (std::size_t i = 0; i < keys.size(); ++i) {
        const auto moved = renumbering.find(keys[i]);
        if (!moved.has_value()) {
            continue;
        }
        keys[i] = *moved;
        if (!node_key::in_submodel(*moved)) {
            numbers[i] = node_key::number(*moved);
        }
    }
}

void check_nodes(const std::string& name, const HeaterNodes& nodes) {
    if (nodes.sensors.empty()) {
        throw std::invalid_argument(
            std::format("heater '{}': no sensor nodes", name));
    }
    if (nodes.loads.empty()) {
        throw std::invalid_argument(
            std::format("heater '{}': no load nodes", name));
    }
    if (!nodes.factors.empty() && nodes.factors.size() != nodes.loads.size()) {
        throw std::invalid_argument(
            std::format("heater '{}': {} factors for {} load nodes", name,
                        nodes.factors.size(), nodes.loads.size()));
    }
    for (const auto* list : {&nodes.sensors, &nodes.loads}) {
        std::unordered_set<NodeNum> seen;
        const auto twice = std::ranges::find_if(
            *list, [&seen](NodeNum node) { return !seen.insert(node).second; });
        if (twice != list->end()) {
            throw std::invalid_argument(
                std::format("heater '{}': node {} listed twice", name, *twice));
        }
    }
}

// In (0, 1]; false for a NaN.
bool in_unit_interval(double value) { return value > 0.0 && value <= 1.0; }

bool negative_or_nan(double value) { return std::isnan(value) || value < 0.0; }

void check_thermostat(const std::string& name, const ThermostatHeater& h) {
    check_nodes(name, h.nodes);
    if (!(h.off_temperature >= h.on_temperature)) {
        throw std::invalid_argument(std::format(
            "heater '{}': off temperature {} below on temperature {}", name,
            h.off_temperature, h.on_temperature));
    }
    if (h.power_dependence != PowerDependence::CONSTANT &&
        h.power_table.empty()) {
        throw std::invalid_argument(std::format(
            "heater '{}': the power follows a table but none is named", name));
    }
    if (h.steady_mode == SteadyMode::PROPORTIONAL &&
        !in_unit_interval(h.steady_damping)) {
        throw std::invalid_argument(
            std::format("heater '{}': steady damping {} outside (0, 1]", name,
                        h.steady_damping));
    }
}

void check_pid(const std::string& name, const PidHeater& h) {
    check_nodes(name, h.nodes);
    if (negative_or_nan(h.min_power) || negative_or_nan(h.max_power) ||
        negative_or_nan(h.dead_band)) {
        throw std::invalid_argument(
            std::format("heater '{}': min_power, max_power and dead_band "
                        "must not be negative",
                        name));
    }
}

// The PID power within its limits: saturated at max_power, not below zero
// unless cooling is allowed, zero when its magnitude is below min_power.
double limit_power(const PidHeater& pid, double power) {
    const double lower = pid.allow_cooling ? -pid.max_power : 0.0;
    const double limited = std::clamp(power, lower, pid.max_power);
    return (std::abs(limited) < pid.min_power) ? 0.0 : limited;
}

// Whether limit_power() gives back a power around `power` as it is.
bool within_limits(const PidHeater& pid, double power) {
    const double lower = pid.allow_cooling ? -pid.max_power : 0.0;
    return power >= lower && power <= pid.max_power &&
           std::abs(power) >= pid.min_power;
}

// The integral after a step that takes it from `before` to `after`: with
// `rest`, the power of the other two terms, it goes as far as the limit of the
// power and no further, so that it does not wind up. Where the power is past
// the limit already with the integral as it was, it stays at `before`.
double without_windup(const PidHeater& pid, double before, double after,
                      double rest) {
    const double lower = pid.allow_cooling ? -pid.max_power : 0.0;
    const double gain = pid.integral_gain;
    const double power = rest + (gain * after);
    const double change = gain * (after - before);
    if (change > 0.0 && power > pid.max_power) {
        return rest + (gain * before) >= pid.max_power
                   ? before
                   : (pid.max_power - rest) / gain;
    }
    if (change < 0.0 && power < lower) {
        return rest + (gain * before) <= lower ? before : (lower - rest) / gain;
    }
    return after;
}

// The nominal power [W] of a load node, before the multiplier, the fraction
// and the share.
double nominal_power(const ThermostatHeater& heater, const Table* table,
                     double time, double node_temperature) {
    switch (heater.power_dependence) {
        case PowerDependence::CONSTANT:
            return heater.power;
        case PowerDependence::TIME: {
            double argument = time;
            if (heater.power_period > 0.0) {
                argument -= heater.power_period *
                            std::floor(time / heater.power_period);
            }
            return table->evaluate(argument);
        }
        case PowerDependence::LOAD_TEMPERATURE:
            return table->evaluate(node_temperature);
    }
    return 0.0;
}

// What a held node loses to the network at the current temperatures [W].
double heat_lost(const std::vector<Neighbour>& neighbours,
                 const std::vector<double>& temperatures, Index node,
                 double stefan_boltzmann) {
    const double own = temperatures[to_sizet(node)];
    const double own_4 = own * own * own * own;
    double lost = 0.0;
    for (const Neighbour& n : neighbours) {
        const double value = n.matrix->coeff(n.row, n.col);
        const double other = temperatures[to_sizet(n.other)];
        lost += n.radiative ? stefan_boltzmann * value *
                                  (own_4 - (other * other * other * other))
                            : value * (own - other);
    }
    return lost;
}

// The loads of a node other than the one a heater writes [W].
double other_loads(const Nodes& nodes, Index node, HeaterLoad written) {
    const auto value = [node](const std::vector<double>& load) {
        return load.empty() ? 0.0 : load[to_sizet(node)];
    };
    const double sum = value(nodes.qs_vector) + value(nodes.qa_vector) +
                       value(nodes.qe_vector);
    return sum + ((written == HeaterLoad::QI) ? value(nodes.qr_vector)
                                              : value(nodes.qi_vector));
}

// The couplings of the nodes `held` (internal index -> slot) in one
// matrix, appended to `neighbours` per slot. The blocks store each pair
// once, in the upper triangle.
void collect_neighbours(const CouplingMatrices& matrices, Index num_diffusive,
                        bool radiative,
                        const std::unordered_map<Index, std::size_t>& held,
                        std::vector<std::vector<Neighbour>>& neighbours) {
    const RowMatrix& dd = matrices.sparse_dd();
    for (Index row = 0; row < dd.outerSize(); ++row) {
        const auto row_slot = held.find(row);
        for (RowMatrix::InnerIterator it(dd, row); it; ++it) {
            const Index col = it.col();
            if (row_slot != held.end()) {
                neighbours[row_slot->second].push_back(
                    {.matrix = &dd,
                     .row = row,
                     .col = col,
                     .other = col,
                     .radiative = radiative});
            }
            const auto col_slot = held.find(col);
            if (col_slot != held.end()) {
                neighbours[col_slot->second].push_back(
                    {.matrix = &dd,
                     .row = row,
                     .col = col,
                     .other = row,
                     .radiative = radiative});
            }
        }
    }
    const RowMatrix& db = matrices.sparse_db();
    for (const auto& [row, slot] : held) {
        if (row >= db.outerSize()) {
            continue;
        }
        for (RowMatrix::InnerIterator it(db, row); it; ++it) {
            neighbours[slot].push_back({.matrix = &db,
                                        .row = row,
                                        .col = it.col(),
                                        .other = num_diffusive + it.col(),
                                        .radiative = radiative});
        }
    }
}

Index index_of(const Nodes& nodes, const std::string& heater, NodeNum node) {
    const auto index = nodes.get_idx_from_node_num(node);
    if (!index.has_value()) {
        throw std::invalid_argument(
            std::format("heater '{}': node {} does not exist", heater, node));
    }
    return *index;
}

void check_no_formula(const Formulas& formulas, const Entity& entity,
                      const std::string& heater, std::string_view what) {
    if (formulas.contains(entity)) {
        throw std::invalid_argument(std::format(
            "heater '{}' writes {}, which a formula also gives", heater, what));
    }
}

// The nodes of one heater exist, no formula gives a load it writes, and a
// node it holds at a set point is diffusive with no formula on its T.
void check_heater_nodes(ThermalMathematicalModel& tmm, const std::string& name,
                        const HeaterNodes& heater_nodes, bool holds) {
    auto& network = tmm.network();
    auto& nodes = tmm.nodes();
    const auto& formulas = tmm.formulas();
    const bool qi = heater_nodes.load == HeaterLoad::QI;
    for (const NodeNum node : heater_nodes.sensors) {
        static_cast<void>(index_of(nodes, name, node));
    }
    for (const NodeNum node : heater_nodes.loads) {
        static_cast<void>(index_of(nodes, name, node));
        check_no_formula(
            formulas,
            qi ? Entity::qi(network, node) : Entity::qr(network, node), name,
            std::format("{}{}", qi ? "QI" : "QR", node));
        if (!holds) {
            continue;
        }
        check_no_formula(formulas, Entity::t(network, node), name,
                         std::format("T{}", node));
        if (nodes.get_type(node) != DIFFUSIVE_NODE) {
            throw std::invalid_argument(
                std::format("heater '{}': node {} is held at a set point "
                            "but is not diffusive",
                            name, node));
        }
    }
}

}  // namespace

struct Heaters::Entry {
    std::string name;
    bool is_pid{false};
    ThermostatHeater thermostat;
    PidHeater pid;
    HeaterStatus status;

    // The nodes of the definition by key, see renumber_nodes().
    std::vector<NodeKey> sensor_keys;
    std::vector<NodeKey> load_keys;

    // Resolved for the model's structure.
    std::vector<Index> sensor_index;
    std::vector<Index> load_index;
    std::vector<double> shares;
    std::vector<std::vector<Neighbour>> neighbours;
    const Table* table{nullptr};

    // The load written to each load node at the last evaluation [W].
    std::vector<double> loads;

    // The state between evaluations.
    bool evaluated{false};
    // The switch, and whether a transient has moved it: a steady state does
    // not, and leaves it as it was.
    bool switch_on{false};
    bool switch_started{false};
    bool damping_started{false};
    bool on_at_step_end{false};
    // Whether it is on where the step starts, for steps counted by both ends.
    bool on_at_step_start{false};
    double last_step_end{nan_value};
    // The length of the steps the totals count.
    double counted_time{0.0};

    // PID: the values kept at the last step end (in a steady state, at the
    // last evaluation), and those the current step would keep.
    bool pid_started{false};
    // The first evaluation of a transient that goes on from the last one.
    bool pid_continues{false};
    double pid_time{0.0};
    double pid_error{0.0};
    double pid_integral{0.0};
    double pid_derivative{0.0};
    double trial_time{0.0};
    double trial_error{0.0};
    double trial_integral{0.0};
    double trial_derivative{0.0};
    // Over the current step the integral took the whole of the error; if not,
    // the power is at its limit, and the integral went as far as that or did
    // not move (without_windup).
    bool trial_integrates{false};
    bool trial_reaches_limit{false};

    // What a step changes, at the start of one that may be taken again.
    struct StepStart {
        bool evaluated{false};
        bool switch_on{false};
        bool switch_started{false};
        bool on_at_step_end{false};
        bool on_at_step_start{false};
        double last_step_end{nan_value};
        double counted_time{0.0};
        int switch_ons{0};
        double time_on{0.0};
        double duty_cycle{0.0};
        double pid_time{0.0};
        double pid_error{0.0};
        double pid_integral{0.0};
        double pid_derivative{0.0};
    };
    StepStart step_start;

    void keep_step_start() noexcept {
        step_start = {.evaluated = evaluated,
                      .switch_on = switch_on,
                      .switch_started = switch_started,
                      .on_at_step_end = on_at_step_end,
                      .on_at_step_start = on_at_step_start,
                      .last_step_end = last_step_end,
                      .counted_time = counted_time,
                      .switch_ons = status.switch_ons,
                      .time_on = status.time_on,
                      .duty_cycle = status.duty_cycle,
                      .pid_time = pid_time,
                      .pid_error = pid_error,
                      .pid_integral = pid_integral,
                      .pid_derivative = pid_derivative};
    }
    void restore_step_start() noexcept {
        evaluated = step_start.evaluated;
        switch_on = step_start.switch_on;
        switch_started = step_start.switch_started;
        on_at_step_end = step_start.on_at_step_end;
        on_at_step_start = step_start.on_at_step_start;
        last_step_end = step_start.last_step_end;
        counted_time = step_start.counted_time;
        status.switch_ons = step_start.switch_ons;
        status.time_on = step_start.time_on;
        status.duty_cycle = step_start.duty_cycle;
        pid_time = step_start.pid_time;
        pid_error = step_start.pid_error;
        pid_integral = step_start.pid_integral;
        pid_derivative = step_start.pid_derivative;
    }

    [[nodiscard]] const HeaterNodes& nodes() const noexcept {
        return is_pid ? pid.nodes : thermostat.nodes;
    }
    [[nodiscard]] HeaterNodes& nodes() noexcept {
        return is_pid ? pid.nodes : thermostat.nodes;
    }
    // Throws std::invalid_argument when a node is in a submodel.
    void check_in_root(const Nodes& model_nodes) const {
        for (const auto* keys : {&sensor_keys, &load_keys}) {
            const auto found =
                std::ranges::find_if(*keys, &node_key::in_submodel);
            if (found == keys->end()) {
                continue;
            }
            const NodeNum number =
                (keys == &sensor_keys ? nodes().sensors
                                      : nodes().loads)[static_cast<std::size_t>(
                    found - keys->begin())];
            throw std::invalid_argument(std::format(
                "heater '{}': its node {} is now {}, and a heater takes nodes "
                "of ROOT only: flatten the model again to solve it",
                name, number, detail::node_key_label(&model_nodes, *found)));
        }
    }
    [[nodiscard]] bool holds_set_point() const noexcept {
        return !is_pid && thermostat.steady_mode == SteadyMode::SET_POINT;
    }

    // The values the step that ends now keeps for the next one.
    void keep_pid_step() noexcept {
        pid_time = trial_time;
        pid_error = trial_error;
        pid_integral = trial_integral;
        pid_derivative = trial_derivative;
    }

    // The internal indexes of the nodes, the shares, the table; the loads it
    // writes are made dense and added to `written`.
    void resolve(ThermalMathematicalModel& tmm, std::unordered_set<Index>& qi,
                 std::unordered_set<Index>& qr);
};

void Heaters::Entry::resolve(ThermalMathematicalModel& tmm,
                             std::unordered_set<Index>& qi,
                             std::unordered_set<Index>& qr) {
    auto& model_nodes = tmm.nodes();
    check_in_root(model_nodes);
    const auto& heater_nodes = nodes();
    sensor_index.resize(heater_nodes.sensors.size());
    std::ranges::transform(
        heater_nodes.sensors, sensor_index.begin(),
        [&](NodeNum node) { return index_of(model_nodes, name, node); });
    load_index.clear();
    const bool writes_qi = heater_nodes.load == HeaterLoad::QI;
    for (const NodeNum node : heater_nodes.loads) {
        const Index index = index_of(model_nodes, name, node);
        // Makes the load dense: its values are then written in place.
        static_cast<void>(writes_qi ? model_nodes.get_qi_value_ref(node)
                                    : model_nodes.get_qr_value_ref(node));
        load_index.push_back(index);
        (writes_qi ? qi : qr).insert(index);
    }
    const std::size_t count = heater_nodes.loads.size();
    shares = heater_nodes.factors.empty()
                 ? std::vector<double>(count, 1.0 / static_cast<double>(count))
                 : heater_nodes.factors;
    loads.resize(count, 0.0);
    neighbours.assign(count, {});
    table = nullptr;
    if (is_pid || thermostat.power_dependence == PowerDependence::CONSTANT) {
        return;
    }
    table = tmm.parameters().find_table(thermostat.power_table);
    if (table == nullptr) {
        throw std::invalid_argument(std::format("heater '{}': no table '{}'",
                                                name, thermostat.power_table));
    }
}

// The evaluation of the heaters at the model's temperatures and time.
class Heaters::Evaluation {
  public:
    Evaluation(ThermalMathematicalModel& tmm, bool steady)
        : _tmm(&tmm), _steady(steady), _time(tmm.time) {}

    void thermostat(Entry& entry) const {
        const ThermostatHeater& heater = entry.thermostat;
        const auto& temperatures = _tmm->nodes().T_vector;
        const double measured =
            measure(temperatures, entry.sensor_index, heater.nodes.measure);
        entry.status.measured_temperature = measured;
        if (_steady && heater.steady_mode == SteadyMode::SET_POINT) {
            hold(entry);
            return;
        }
        const double fraction = thermostat_fraction(entry, measured);
        const bool damped =
            _steady && heater.steady_mode == SteadyMode::PROPORTIONAL;
        double power = 0.0;
        double available = 0.0;
        for (std::size_t i = 0; i < entry.loads.size(); ++i) {
            const double nominal =
                nominal_power(heater, entry.table, _time,
                              temperatures[to_sizet(entry.load_index[i])]) *
                heater.multiplier * entry.shares[i];
            double load = nominal * fraction;
            if (damped) {
                const double previous =
                    entry.damping_started ? entry.loads[i] : 0.0;
                load = previous + (heater.steady_damping * (load - previous));
            }
            entry.loads[i] = load;
            power += load;
            available += nominal;
        }
        entry.damping_started = true;
        entry.evaluated = true;
        entry.status.power = power;
        entry.status.on =
            (!_steady && heater.transient_mode == TransientMode::ON_OFF)
                ? entry.switch_on
                : power > 0.0;
        if (_steady) {
            entry.status.duty_cycle =
                (available != 0.0) ? power / available : 0.0;
        }
    }

    void pid(Entry& entry) const {
        const PidHeater& controller = entry.pid;
        const double measured =
            measure(_tmm->nodes().T_vector, entry.sensor_index,
                    controller.nodes.measure);
        entry.status.measured_temperature = measured;
        double error = controller.set_point - measured;
        if (std::abs(error) < controller.dead_band) {
            error = 0.0;
        }
        bool first = false;
        if (!entry.pid_started) {
            entry.pid_started = true;
            entry.pid_time = _steady ? 0.0 : _time;
            entry.pid_error = error;
            entry.pid_integral = 0.0;
            entry.pid_derivative = 0.0;
            first = true;
        } else if (entry.pid_continues) {
            // The same integral, from the temperatures this solve starts at.
            entry.pid_time = _time;
            entry.pid_error = error;
        }
        entry.pid_continues = false;
        // A steady state takes one unit of pseudo-time per evaluation after
        // the first.
        const double time =
            _steady ? entry.pid_time + (first ? 0.0 : 1.0) : _time;
        const double step = time - entry.pid_time;
        double integral = entry.pid_integral;
        double derivative = entry.pid_derivative;
        if (step > 0.0) {
            integral += 0.5 * (entry.pid_error + error) * step;
            derivative = (error - entry.pid_error) / step;
        }
        const double proportional = controller.proportional_gain * error;
        const double taken = without_windup(
            controller, entry.pid_integral, integral,
            proportional + (controller.derivative_gain * derivative));
        entry.trial_integrates = taken == integral;
        entry.trial_reaches_limit =
            !entry.trial_integrates && taken != entry.pid_integral;
        integral = taken;
        const double power = limit_power(
            controller, proportional + (controller.integral_gain * integral) +
                            (controller.derivative_gain * derivative));
        entry.trial_time = time;
        entry.trial_error = error;
        entry.trial_integral = integral;
        entry.trial_derivative = derivative;
        if (_steady) {
            entry.keep_pid_step();
        }
        for (std::size_t i = 0; i < entry.loads.size(); ++i) {
            entry.loads[i] = power * entry.shares[i];
        }
        entry.evaluated = true;
        set_pid_status(entry, power, proportional, integral, derivative);
    }

    // Appends the slopes of a thermostat (see Heaters::slopes()).
    static void thermostat_slopes(const Entry& entry,
                                  const ThermalMathematicalModel& tmm,
                                  bool steady, std::vector<HeaterSlope>& out) {
        const ThermostatHeater& heater = entry.thermostat;
        if (steady && heater.steady_mode == SteadyMode::SET_POINT) {
            for (const Index index : entry.load_index) {
                const HeaterSlope::Term node{.node = index, .value = 1.0};
                out.push_back({.sensors = {node},
                               .loads = {node},
                               .own = {},
                               .holds = true});
            }
            return;
        }
        const auto& temperatures = tmm.nodes().T_vector;
        const double measured =
            measure(temperatures, entry.sensor_index, heater.nodes.measure);
        const double on = heater.on_temperature;
        const double off = heater.off_temperature;
        const bool proportional =
            steady ? heater.steady_mode == SteadyMode::PROPORTIONAL
                   : heater.transient_mode == TransientMode::PROPORTIONAL;
        double fraction = heater.steady_fraction;
        HeaterSlope slope;
        if (proportional) {
            fraction = proportional_fraction(measured, on, off);
            if (measured > on && measured < off) {
                slope.proportional = 1.0 / (off - on);
            }
        } else if (!steady) {
            fraction = entry.switch_on ? 1.0 : 0.0;
        }
        const bool own =
            heater.power_dependence == PowerDependence::LOAD_TEMPERATURE &&
            fraction != 0.0;
        if (slope.proportional == 0.0 && !own) {
            return;
        }
        slope.sensors = measure_slopes(temperatures, entry.sensor_index,
                                       heater.nodes.measure);
        for (std::size_t i = 0; i < entry.load_index.size(); ++i) {
            const Index index = entry.load_index[i];
            const double temperature = temperatures[to_sizet(index)];
            const double share = heater.multiplier * entry.shares[i];
            slope.loads.push_back(
                {.node = index,
                 .value = share * nominal_power(heater, entry.table, tmm.time,
                                                temperature)});
            if (own) {
                slope.own.push_back({.node = index,
                                     .value = fraction * share *
                                              entry.table->slope(temperature)});
            }
        }
        out.push_back(std::move(slope));
    }

    // Appends the slope of a PID (see Heaters::slopes()).
    static void pid_slope(const Entry& entry,
                          const ThermalMathematicalModel& tmm, bool steady,
                          std::vector<HeaterSlope>& out) {
        const PidHeater& controller = entry.pid;
        const HeaterStatus& last = entry.status;
        // At a limit the power is constant.
        const double free =
            entry.trial_integrates &&
                    within_limits(
                        controller,
                        last.proportional + last.integral + last.derivative)
                ? 1.0
                : 0.0;
        const bool dead =
            std::abs(controller.set_point - last.measured_temperature) <
            controller.dead_band;
        HeaterSlope slope;
        slope.proportional = free * controller.proportional_gain;
        slope.error = dead ? 0.0 : -1.0;
        if (steady) {
            if (free == 0.0 || dead) {
                return;
            }
            slope.holds = controller.integral_gain != 0.0;
            slope.integral = controller.integral_gain;
        } else {
            slope.remembers = true;
            slope.integral = free * controller.integral_gain;
            slope.derivative = free * controller.derivative_gain;
            slope.step = entry.trial_time - entry.pid_time;
            slope.integrates = entry.trial_integrates;
            if (entry.trial_reaches_limit) {
                slope.reaches_limit = true;
                slope.integral_per_error =
                    -controller.proportional_gain / controller.integral_gain;
                slope.integral_per_derivative =
                    -controller.derivative_gain / controller.integral_gain;
            }
        }
        slope.sensors = measure_slopes(tmm.nodes().T_vector, entry.sensor_index,
                                       controller.nodes.measure);
        for (std::size_t i = 0; i < entry.load_index.size(); ++i) {
            slope.loads.push_back(
                {.node = entry.load_index[i], .value = entry.shares[i]});
        }
        out.push_back(std::move(slope));
    }

  private:
    ThermalMathematicalModel* _tmm;
    bool _steady;
    double _time;

    [[nodiscard]] double thermostat_fraction(Entry& entry,
                                             double measured) const {
        const ThermostatHeater& heater = entry.thermostat;
        if (_steady) {
            return (heater.steady_mode == SteadyMode::FIXED)
                       ? heater.steady_fraction
                       : proportional_fraction(measured, heater.on_temperature,
                                               heater.off_temperature);
        }
        if (heater.transient_mode == TransientMode::PROPORTIONAL) {
            return proportional_fraction(measured, heater.on_temperature,
                                         heater.off_temperature);
        }
        if (!entry.switch_started) {
            entry.switch_on = heater.initially_on;
            entry.switch_started = true;
        }
        if (measured <= heater.on_temperature) {
            entry.switch_on = true;
        } else if (measured >= heater.off_temperature) {
            entry.switch_on = false;
        }
        return entry.switch_on ? 1.0 : 0.0;
    }

    // SET_POINT: the load nodes go to the set point and each takes what it
    // loses there, less its other loads.
    void hold(Entry& entry) const {
        const ThermostatHeater& heater = entry.thermostat;
        auto& nodes = _tmm->nodes();
        for (const Index index : entry.load_index) {
            nodes.T_vector[to_sizet(index)] = heater.steady_set_point;
        }
        const double stefan_boltzmann = _tmm->stefan_boltzmann();
        double power = 0.0;
        for (std::size_t i = 0; i < entry.loads.size(); ++i) {
            const Index index = entry.load_index[i];
            const double load = heat_lost(entry.neighbours[i], nodes.T_vector,
                                          index, stefan_boltzmann) -
                                other_loads(nodes, index, heater.nodes.load);
            entry.loads[i] = load;
            power += load;
        }
        entry.evaluated = true;
        entry.status.power = power;
        entry.status.on = power > 0.0;
        entry.status.duty_cycle = entry.status.on ? 1.0 : 0.0;
    }

    void set_pid_status(Entry& entry, double power, double proportional,
                        double integral, double derivative) const {
        const PidHeater& controller = entry.pid;
        HeaterStatus& out = entry.status;
        out.power = power;
        out.on = power != 0.0;
        out.proportional = proportional;
        out.integral = controller.integral_gain * integral;
        out.derivative = controller.derivative_gain * derivative;
        if (!_steady) {
            return;
        }
        if (std::isfinite(controller.max_power) && controller.max_power > 0.0) {
            out.duty_cycle = std::abs(power) / controller.max_power;
        } else {
            out.duty_cycle = out.on ? 1.0 : 0.0;
        }
    }
};

Heaters::Heaters() = default;
Heaters::~Heaters() = default;
Heaters::Heaters(Heaters&&) noexcept = default;
Heaters& Heaters::operator=(Heaters&&) noexcept = default;

Heaters::Entry* Heaters::find(std::string_view name) const noexcept {
    const auto found = std::ranges::find_if(
        _entries, [name](const auto& entry) { return entry->name == name; });
    return (found == _entries.end()) ? nullptr : found->get();
}

void Heaters::add(const std::string& name, std::unique_ptr<Entry> entry) {
    entry->name = name;
    _resolved_nodes = unresolved;
    Entry* existing = find(name);
    if (existing == nullptr) {
        _entries.push_back(std::move(entry));
        return;
    }
    // A redefinition keeps the state and the totals.
    existing->is_pid = entry->is_pid;
    existing->thermostat = std::move(entry->thermostat);
    existing->pid = std::move(entry->pid);
    existing->sensor_keys = std::move(entry->sensor_keys);
    existing->load_keys = std::move(entry->load_keys);
}

void Heaters::copy_definitions(const Heaters& other) {
    for (const auto& held : other._entries) {
        auto entry = std::make_unique<Entry>();
        entry->is_pid = held->is_pid;
        entry->thermostat = held->thermostat;
        entry->pid = held->pid;
        entry->sensor_keys = held->sensor_keys;
        entry->load_keys = held->load_keys;
        add(held->name, std::move(entry));
    }
}

void Heaters::renumber_nodes(const detail::NodeRenumbering& renumbering) {
    for (const auto& entry : _entries) {
        HeaterNodes& nodes = entry->nodes();
        follow_nodes(entry->sensor_keys, nodes.sensors, renumbering);
        follow_nodes(entry->load_keys, nodes.loads, renumbering);
    }
    _resolved_nodes = unresolved;
}

void Heaters::define(const std::string& name, ThermostatHeater heater) {
    check_thermostat(name, heater);
    auto entry = std::make_unique<Entry>();
    entry->sensor_keys = root_keys(heater.nodes.sensors);
    entry->load_keys = root_keys(heater.nodes.loads);
    entry->thermostat = std::move(heater);
    add(name, std::move(entry));
}

void Heaters::define(const std::string& name, PidHeater heater) {
    check_pid(name, heater);
    auto entry = std::make_unique<Entry>();
    entry->is_pid = true;
    entry->sensor_keys = root_keys(heater.nodes.sensors);
    entry->load_keys = root_keys(heater.nodes.loads);
    entry->pid = std::move(heater);
    add(name, std::move(entry));
}

bool Heaters::remove(std::string_view name) noexcept {
    const auto erased = std::erase_if(
        _entries, [name](const auto& entry) { return entry->name == name; });
    _resolved_nodes = unresolved;
    return erased > 0U;
}

bool Heaters::contains(std::string_view name) const noexcept {
    return find(name) != nullptr;
}

std::size_t Heaters::size() const noexcept { return _entries.size(); }

std::vector<std::string> Heaters::names() const {
    std::vector<std::string> names(_entries.size());
    std::ranges::transform(_entries, names.begin(),
                           [](const auto& entry) { return entry->name; });
    return names;
}

HeaterStatus Heaters::status(std::string_view name) const {
    const Entry* entry = find(name);
    if (entry == nullptr) {
        throw std::out_of_range(std::format("no heater '{}'", name));
    }
    return entry->status;
}

const ThermostatHeater* Heaters::find_thermostat(
    std::string_view name) const noexcept {
    const Entry* entry = find(name);
    return (entry == nullptr || entry->is_pid) ? nullptr : &entry->thermostat;
}

const PidHeater* Heaters::find_pid(std::string_view name) const noexcept {
    const Entry* entry = find(name);
    return (entry == nullptr || !entry->is_pid) ? nullptr : &entry->pid;
}

void Heaters::reset(std::string_view name, double time) {
    Entry* entry = find(name);
    if (entry == nullptr) {
        throw std::out_of_range(std::format("no heater '{}'", name));
    }
    entry->status.switch_ons = 0;
    entry->status.time_on = 0.0;
    entry->status.duty_cycle = 0.0;
    entry->counted_time = 0.0;
    entry->last_step_end = time;
}

void Heaters::reset_all(double time) {
    for (const auto& entry : _entries) {
        reset(entry->name, time);
    }
}

void Heaters::check(ThermalMathematicalModel& tmm) const {
    std::unordered_map<NodeNum, const Entry*> held;
    for (const auto& entry : _entries) {
        entry->check_in_root(tmm.nodes());
        const bool holds = _steady && entry->holds_set_point();
        check_heater_nodes(tmm, entry->name, entry->nodes(), holds);
        if (holds) {
            for (const NodeNum node : entry->nodes().loads) {
                held.emplace(node, entry.get());
            }
        }
    }
    // A node held at a set point takes the load it needs: no other heater
    // may write a load to it.
    for (const auto& entry : _entries) {
        for (const NodeNum node : entry->nodes().loads) {
            const auto found = held.find(node);
            if (found != held.end() && found->second != entry.get()) {
                throw std::invalid_argument(std::format(
                    "heaters '{}' and '{}': node {} is held at a set point "
                    "by the first and heated by the second",
                    found->second->name, entry->name, node));
            }
        }
    }
    if (!held.empty()) {
        check_one_way_inflow(tmm, held);
    }
}

// What a held node takes counts its conductive and radiative couplings; the
// heat one-way couplings bring it is not counted yet, so such a node is
// refused.
void Heaters::check_one_way_inflow(
    ThermalMathematicalModel& tmm,
    const std::unordered_map<NodeNum, const Entry*>& held) {
    auto& one_way = tmm.one_way_couplings();
    if (one_way.get_num_couplings() == 0) {
        return;
    }
    const auto arrays = one_way.to_arrays();
    for (const NodeNum node : arrays.downstream) {
        const auto found = held.find(node);
        if (found != held.end()) {
            throw std::invalid_argument(std::format(
                "heater '{}': node {} is held at a set point and is downstream "
                "of a one-way coupling, which a set point does not count",
                found->second->name, node));
        }
    }
}

void Heaters::resolve(ThermalMathematicalModel& tmm) {
    const auto& nodes = tmm.nodes();
    std::unordered_set<Index> written_qi;
    std::unordered_set<Index> written_qr;
    std::unordered_map<Index, std::size_t> held;
    std::vector<std::pair<Entry*, std::size_t>> held_slots;
    for (const auto& entry : _entries) {
        entry->resolve(tmm, written_qi, written_qr);
        if (entry->holds_set_point()) {
            for (std::size_t i = 0; i < entry->load_index.size(); ++i) {
                held.emplace(entry->load_index[i], held_slots.size());
                held_slots.emplace_back(entry.get(), i);
            }
        }
    }
    if (!held.empty()) {
        std::vector<std::vector<Neighbour>> neighbours(held_slots.size());
        const Index num_diffusive = nodes.get_num_diff_nodes();
        collect_neighbours(tmm.network().conductive_matrices(), num_diffusive,
                           /*radiative=*/false, held, neighbours);
        collect_neighbours(tmm.network().radiative_matrices(), num_diffusive,
                           /*radiative=*/true, held, neighbours);
        for (std::size_t slot = 0; slot < held_slots.size(); ++slot) {
            auto& [entry, i] = held_slots[slot];
            entry->neighbours[i] = std::move(neighbours[slot]);
        }
    }
    _written_qi.assign(written_qi.begin(), written_qi.end());
    _written_qr.assign(written_qr.begin(), written_qr.end());
    const auto versions = tmm.structure_versions();
    _resolved_nodes = versions.nodes;
    _resolved_conductive = versions.conductive;
    _resolved_radiative = versions.radiative;
}

void Heaters::write_loads(ThermalMathematicalModel& tmm) const {
    auto& nodes = tmm.nodes();
    for (const Index index : _written_qi) {
        nodes.qi_vector[to_sizet(index)] = 0.0;
    }
    for (const Index index : _written_qr) {
        nodes.qr_vector[to_sizet(index)] = 0.0;
    }
    for (const auto& entry : _entries) {
        auto& load = (entry->nodes().load == HeaterLoad::QI) ? nodes.qi_vector
                                                             : nodes.qr_vector;
        for (std::size_t i = 0; i < entry->loads.size(); ++i) {
            load[to_sizet(entry->load_index[i])] += entry->loads[i];
        }
    }
}

void Heaters::begin_solve(ThermalMathematicalModel& tmm, bool steady) {
    const bool continues = std::exchange(_continue, false) && !steady;
    _uneven_steps = false;
    if (_entries.empty()) {
        return;
    }
    _steady = steady;
    check(tmm);
    resolve(tmm);
    for (const auto& entry : _entries) {
        entry->damping_started = false;
        entry->pid_started = continues && entry->pid_started;
        entry->pid_continues = entry->pid_started;
        if (!steady) {
            entry->last_step_end = tmm.time;
        }
    }
}

void Heaters::begin_uneven_steps() noexcept {
    _uneven_steps = true;
    for (const auto& entry : _entries) {
        entry->on_at_step_start = entry->status.on;
    }
}

void Heaters::update(ThermalMathematicalModel& tmm) {
    if (_entries.empty() || !active) {
        return;
    }
    const auto versions = tmm.structure_versions();
    if (versions.nodes != _resolved_nodes ||
        versions.conductive != _resolved_conductive ||
        versions.radiative != _resolved_radiative) {
        resolve(tmm);
    }
    const Evaluation evaluation(tmm, _steady);
    for (const auto& entry : _entries) {
        if (entry->is_pid) {
            evaluation.pid(*entry);
        } else {
            evaluation.thermostat(*entry);
        }
        entry->status.evaluated = true;
    }
    write_loads(tmm);
}

void Heaters::slopes(const ThermalMathematicalModel& tmm,
                     std::vector<HeaterSlope>& out) const {
    out.clear();
    if (!active) {
        return;
    }
    for (std::size_t position = 0; position < _entries.size(); ++position) {
        const Entry& entry = *_entries[position];
        if (!entry.evaluated) {
            continue;
        }
        const std::size_t before = out.size();
        if (entry.is_pid) {
            Evaluation::pid_slope(entry, tmm, _steady, out);
        } else {
            Evaluation::thermostat_slopes(entry, tmm, _steady, out);
        }
        for (std::size_t i = before; i < out.size(); ++i) {
            out[i].heater = position;
        }
    }
}

bool Heaters::follow_temperatures() const noexcept {
    return active && std::ranges::any_of(_entries, [](const auto& entry) {
               const ThermostatHeater& heater = entry->thermostat;
               return entry->is_pid ||
                      heater.transient_mode == TransientMode::PROPORTIONAL ||
                      heater.power_dependence ==
                          PowerDependence::LOAD_TEMPERATURE;
           });
}

void Heaters::append_timed_tables(double start, double end,
                                  std::vector<TimedTable>& tables) const {
    if (!active) {
        return;
    }
    for (const auto& entry : _entries) {
        if (entry->is_pid || entry->table == nullptr ||
            entry->thermostat.power_dependence != PowerDependence::TIME) {
            continue;
        }
        TimedTable timed(entry->table->lookup_table(),
                         {.period = entry->thermostat.power_period}, start,
                         end);
        if (!timed.constant()) {
            tables.push_back(std::move(timed));
        }
    }
}

void Heaters::keep_step_start() noexcept {
    for (const auto& entry : _entries) {
        entry->keep_step_start();
    }
}

void Heaters::restore_step_start() noexcept {
    for (const auto& entry : _entries) {
        entry->restore_step_start();
    }
}

class Heaters::State {
  public:
    std::vector<Entry> entries;
};

std::shared_ptr<const Heaters::State> Heaters::state() const {
    auto kept = std::make_shared<State>();
    kept->entries.reserve(_entries.size());
    for (const auto& entry : _entries) {
        kept->entries.push_back(*entry);
    }
    return kept;
}

void Heaters::restore(const State& state) {
    for (const Entry& kept : state.entries) {
        Entry* entry = find(kept.name);
        if (entry == nullptr || entry->is_pid != kept.is_pid) {
            continue;
        }
        // The state alone: a definition may have changed since.
        Entry restored = kept;
        restored.thermostat = std::move(entry->thermostat);
        restored.pid = std::move(entry->pid);
        restored.sensor_keys = std::move(entry->sensor_keys);
        restored.load_keys = std::move(entry->load_keys);
        *entry = std::move(restored);
    }
    // The indexes copied with the state may be older than the model.
    _resolved_nodes = unresolved;
}

void Heaters::end_step(const ThermalMathematicalModel& tmm) {
    const double time = tmm.time;
    for (const auto& entry : _entries) {
        if (entry->is_pid && entry->pid_started) {
            entry->keep_pid_step();
        }
        HeaterStatus& totals = entry->status;
        // A heater defined during the step does not count it.
        const double step = std::isnan(entry->last_step_end)
                                ? 0.0
                                : time - entry->last_step_end;
        entry->counted_time += step;
        if (totals.on && !entry->on_at_step_end) {
            ++totals.switch_ons;
        }
        if (_uneven_steps) {
            const int ends_on =
                (totals.on ? 1 : 0) + (entry->on_at_step_start ? 1 : 0);
            totals.time_on += 0.5 * ends_on * step;
        } else if (totals.on) {
            totals.time_on += step;
        }
        entry->on_at_step_end = totals.on;
        entry->on_at_step_start = totals.on;
        entry->last_step_end = time;
        totals.duty_cycle = (entry->counted_time > 0.0)
                                ? totals.time_on / entry->counted_time
                                : 0.0;
    }
}

}  // namespace pycanha
