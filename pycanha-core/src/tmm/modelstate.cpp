#include "pycanha-core/tmm/modelstate.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <iterator>
#include <span>
#include <stdexcept>
#include <vector>

#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/tmm/couplingmatrices.hpp"
#include "pycanha-core/tmm/heaters.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/onewaycouplings.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"

namespace pycanha {

namespace {

// The value vectors of the nodes, in the order of ModelState.
std::array<std::vector<double>*, 7> node_values(Nodes& nodes) {
    return {&nodes.T_vector,  &nodes.C_vector,  &nodes.qs_vector,
            &nodes.qa_vector, &nodes.qe_vector, &nodes.qi_vector,
            &nodes.qr_vector};
}

// The stored values of every coupling block, in the order of ModelState.
std::vector<std::span<double>> coupling_values(
    ThermalMathematicalModel& model) {
    auto& network = model.network();
    const auto one_way = model.one_way_couplings().stored_matrices();
    std::vector<std::span<double>> values;
    for (CouplingMatrices* matrices :
         {&network.conductive_matrices(), &network.radiative_matrices(),
          one_way[0], one_way[1]}) {
        for (const auto block :
             {CouplingBlock::dd, CouplingBlock::db, CouplingBlock::bb}) {
            values.push_back(matrices->value_storage(block).values);
        }
    }
    return values;
}

}  // namespace

ModelState::ModelState(ThermalMathematicalModel& model)
    : _parameters(model.parameters().values()),
      _time(model.time),
      _heaters(model.heaters().state()),
      _network(&model.network()) {
    std::ranges::transform(node_values(model.nodes()), _nodes.begin(),
                           [](const auto* values) { return *values; });
    std::ranges::transform(coupling_values(model),
                           std::back_inserter(_couplings), [](auto values) {
                               return std::vector<double>(values.begin(),
                                                          values.end());
                           });
    _versions = model.structure_versions();
}

void ModelState::restore(ThermalMathematicalModel& model) const {
    if (&model.network() != _network) {
        throw std::invalid_argument("the state is that of another model");
    }
    if (model.structure_versions() != _versions) {
        throw std::invalid_argument(
            "a node or a coupling was added, removed or moved since the state "
            "was copied");
    }
    const auto nodes = node_values(model.nodes());
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        const std::vector<double>& kept = _nodes.at(i);
        std::vector<double>& now = *nodes.at(i);
        // In place: a formula or a solver may hold the address of a value.
        if (kept.empty()) {
            std::ranges::fill(now, 0.0);
        } else {
            now.resize(kept.size());
            std::ranges::copy(kept, now.begin());
        }
    }
    const auto couplings = coupling_values(model);
    for (std::size_t i = 0; i < couplings.size(); ++i) {
        std::ranges::copy(_couplings.at(i), couplings.at(i).begin());
    }
    model.parameters().restore_values(_parameters);
    model.time = _time;
    model.heaters().restore(*_heaters);
}

}  // namespace pycanha
