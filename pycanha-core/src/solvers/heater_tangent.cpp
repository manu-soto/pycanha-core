#include "heater_tangent.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <cstddef>

#include "formula_tangent.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/tmm/heaters.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"

namespace pycanha::solvers::detail {

namespace {

// The change of the temperature a heater measures for the changes of the
// diffusive temperatures in the columns of `change`; `with_parameters` as in
// HeaterTangent::held_change().
Eigen::RowVectorXd measured_change(const HeaterSlope& slope,
                                   const FormulaTangent& formulas,
                                   const Eigen::MatrixXd& change,
                                   bool with_parameters) {
    const Index nd = change.rows();
    Eigen::RowVectorXd measured = Eigen::RowVectorXd::Zero(change.cols());
    for (const auto& sensor : slope.sensors) {
        if (sensor.node < nd) {
            measured += sensor.value * change.row(sensor.node);
            continue;
        }
        const Index boundary = sensor.node - nd;
        const SparseRows& follow = formulas.boundary_temperatures();
        for (SparseRows::InnerIterator it(follow, boundary); it; ++it) {
            measured += (sensor.value * it.value()) * change.row(it.col());
        }
        if (with_parameters) {
            measured +=
                sensor.value * formulas.boundary_parameters().row(boundary);
        }
    }
    return measured;
}

}  // namespace

void HeaterTangent::begin_solve() { _memory.clear(); }

void HeaterTangent::evaluate(const ThermalMathematicalModel& model,
                             const FormulaTangent& formulas,
                             const Eigen::MatrixXd& change) {
    model.heaters().slopes(model, _slopes);
    const Index nd = formulas.heat_parameters().rows();
    if (_slopes.empty()) {
        _held_loads.resize(nd, 0);
        return;
    }
    const Index parameters = formulas.heat_parameters().cols();
    _heat_parameters.setZero(nd, parameters);
    _entries.clear();
    if (_memory.size() != _slopes.size()) {
        const Eigen::RowVectorXd none = Eigen::RowVectorXd::Zero(parameters);
        _memory.assign(_slopes.size(),
                       {.error = none, .integral = none, .derivative = none});
    }
    for (std::size_t i = 0; i < _slopes.size(); ++i) {
        const HeaterSlope& slope = _slopes[i];
        if (slope.remembers) {
            add_memory(slope, i, formulas, change);
        }
        if (!slope.holds) {
            add_slope(slope, formulas);
        }
    }
    _heat_temperatures.resize(nd, nd);
    _heat_temperatures.setFromTriplets(_entries.begin(), _entries.end());
    add_held(formulas);
}

// The load of each node moves by its value times d(drive)/d(measured) times
// the weight of each sensor.
void HeaterTangent::add_slope(const HeaterSlope& slope,
                              const FormulaTangent& formulas) {
    const Index nd = _heat_parameters.rows();
    for (const auto& own : slope.own) {
        if (own.node < nd) {
            _entries.emplace_back(own.node, own.node, own.value);
        }
    }
    const double drive = slope.drive();
    if (drive == 0.0) {
        return;
    }
    for (const auto& load : slope.loads) {
        if (load.node >= nd) {
            continue;
        }
        for (const auto& sensor : slope.sensors) {
            const double value = load.value * drive * sensor.value;
            if (sensor.node < nd) {
                _entries.emplace_back(load.node, sensor.node, value);
                continue;
            }
            const Index boundary = sensor.node - nd;
            _heat_parameters.row(load.node) +=
                value * formulas.boundary_parameters().row(boundary);
            const SparseRows& follow = formulas.boundary_temperatures();
            for (SparseRows::InnerIterator it(follow, boundary); it; ++it) {
                _entries.emplace_back(load.node, it.col(), value * it.value());
            }
        }
    }
}

// A PID's power moves with what it remembers from the steps before. At the
// start of a step (no time since the last one) that is all of it: the slopes
// of its drive belong to the step's end.
void HeaterTangent::add_memory(const HeaterSlope& slope, std::size_t position,
                               const FormulaTangent& formulas,
                               const Eigen::MatrixXd& change) {
    Memory& memory = _memory[position];
    Eigen::RowVectorXd power;
    if (slope.step == 0.0) {
        memory.error = slope.error * measured_change(slope, formulas, change,
                                                     /*with_parameters=*/true);
        power = (slope.proportional * memory.error) +
                (slope.integral * memory.integral) +
                (slope.derivative * memory.derivative);
    } else {
        power = (slope.integral *
                 (memory.integral + (slope.half_step() * memory.error))) -
                ((slope.derivative / slope.step) * memory.error);
    }
    for (const auto& load : slope.loads) {
        if (load.node < _heat_parameters.rows()) {
            _heat_parameters.row(load.node) += load.value * power;
        }
    }
}

void HeaterTangent::add_held(const FormulaTangent& formulas) {
    const Index nd = formulas.heat_parameters().rows();
    const auto held = std::ranges::count_if(_slopes, &HeaterSlope::holds);
    _held_loads.setZero(nd, static_cast<Index>(held));
    Index column = 0;
    for (const HeaterSlope& slope : _slopes) {
        if (!slope.holds) {
            continue;
        }
        for (const auto& load : slope.loads) {
            if (load.node < nd) {
                _held_loads(load.node, column) = load.value;
            }
        }
        ++column;
    }
}

Eigen::MatrixXd HeaterTangent::held_change(const FormulaTangent& formulas,
                                           const Eigen::MatrixXd& change,
                                           bool with_parameters) const {
    Eigen::MatrixXd measured(_held_loads.cols(), change.cols());
    Index row = 0;
    for (const HeaterSlope& slope : _slopes) {
        if (slope.holds) {
            measured.row(row) =
                measured_change(slope, formulas, change, with_parameters);
            ++row;
        }
    }
    return measured;
}

void HeaterTangent::end_step(const FormulaTangent& formulas,
                             const Eigen::MatrixXd& change) {
    for (std::size_t i = 0; i < _slopes.size(); ++i) {
        const HeaterSlope& slope = _slopes[i];
        if (!slope.remembers || slope.step == 0.0) {
            continue;
        }
        Memory& memory = _memory[i];
        const Eigen::RowVectorXd error =
            slope.error * measured_change(slope, formulas, change,
                                          /*with_parameters=*/true);
        memory.integral += slope.half_step() * (memory.error + error);
        memory.derivative = (error - memory.error) / slope.step;
        memory.error = error;
    }
}

}  // namespace pycanha::solvers::detail
