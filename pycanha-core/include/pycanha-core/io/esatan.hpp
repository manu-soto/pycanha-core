#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "pycanha-core/thermaldata/data_model.hpp"

namespace pycanha {

class ThermalData;
class ThermalMathematicalModel;

// The data model takes the Stefan-Boltzmann constant of the file, when the
// file has one. Its columns are in ROOT, by node number, unless submodels of
// the file use a number twice: then each is in its submodel, named by the
// names down to it in lower case ("panel__edge").
std::vector<Index> read_tmd_transient(
    const std::string& filepath, ThermalData& thermal_data,
    const std::string& model_name, bool overwrite = false,
    const std::vector<DataModelAttribute>& attributes = {
        DataModelAttribute::T, DataModelAttribute::C, DataModelAttribute::QA,
        DataModelAttribute::QE, DataModelAttribute::QI, DataModelAttribute::QR,
        DataModelAttribute::QS});

class ESATANReader {
  public:
    explicit ESATANReader(ThermalMathematicalModel& model);

    // The model takes the Stefan-Boltzmann constant of the file, when the
    // file has one, and the submodels of a file that uses a node number
    // twice, as read_tmd_transient(). Several conductors of one kind between
    // the same two nodes become one coupling with the sum of their values.
    void read_tmd(const std::string& filepath);

    bool verbose{false};

  private:
    ThermalMathematicalModel& _model;
};

}  // namespace pycanha
