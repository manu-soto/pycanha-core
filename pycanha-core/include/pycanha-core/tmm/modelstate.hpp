#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <vector>

#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/tmm/heaters.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"

namespace pycanha {

class ThermalMathematicalModel;

/// A copy of what solving a model changes in it: the temperatures, the
/// capacities and the loads of the nodes, the values of the couplings, the
/// model time, the values of the parameters, which a callback may set, and
/// what the heaters remember.
/**
 * For an analysis that solves a model many times: restored before each solve,
 * it makes every solve start from the same place, and at the end it leaves
 * the model as it was found. Restoring puts back the stored values
 * themselves: unlike a value set by hand it removes no formula and does not
 * change who made the value.
 *
 * Not in it: the tables and the formulas, and what a callback keeps outside
 * the model.
 */
class ModelState {
  public:
    /// Copies the state of `model`. Stores its pending couplings first (see
    /// CouplingMatrices::compress()).
    explicit ModelState(ThermalMathematicalModel& model);

    /// Puts the values back in the model they were copied from. A heater or
    /// a parameter defined since keeps its own. Throws std::invalid_argument,
    /// and changes nothing, for another model or after a node or a coupling was
    /// added, removed or moved.
    void restore(ThermalMathematicalModel& model) const;

  private:
    // T, C, QS, QA, QE, QI, QR; a load no node has is empty.
    std::array<std::vector<double>, 7> _nodes;
    // The blocks of the conductive, radiative and one-way couplings.
    std::vector<std::vector<double>> _couplings;
    std::vector<Parameters::ThermalValue> _parameters;
    double _time = 0.0;
    std::shared_ptr<const Heaters::State> _heaters;
    const ThermalNetwork* _network = nullptr;
    StructureVersions _versions;
};

}  // namespace pycanha
