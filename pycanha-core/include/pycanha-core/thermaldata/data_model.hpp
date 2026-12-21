#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/thermaldata/dense_matrix_time_series.hpp"
#include "pycanha-core/thermaldata/dense_time_series.hpp"
#include "pycanha-core/thermaldata/named_constants.hpp"
#include "pycanha-core/thermaldata/sparse_time_series.hpp"
#include "pycanha-core/tmm/submodels.hpp"

namespace pycanha {

enum class DataModelAttribute : std::uint8_t {
    T = 0,
    C = 1,
    QS = 2,
    QA = 3,
    QE = 4,
    QI = 5,
    QR = 6,
    A = 7,
    APH = 8,
    EPS = 9,
    FX = 10,
    FY = 11,
    FZ = 12,
    KL = 13,
    KR = 14,
    JAC = 15,
};

/**
 * @brief Time series of a model's attributes, one column per node.
 *
 * A column is labelled by its node number and the submodel of that node.
 * Submodels are the ids of the model the data came from, and the names of
 * those ids are stored as they were then, so the data keep their labels
 * after the model renames or removes a submodel. Without a submodel
 * argument, every function means ROOT.
 */
class DataModel {
  public:
    DataModel();
    /// Every column in ROOT.
    explicit DataModel(std::vector<Index> node_numbers);
    /// One submodel per column, and the name of each submodel id
    /// (@c submodel_names[id]; "root" at 0, empty for an id no column
    /// uses). Throws std::invalid_argument when the sizes differ or a
    /// column's id has no name.
    DataModel(std::vector<Index> node_numbers,
              std::vector<SubmodelId> node_submodels,
              std::vector<std::string> submodel_names);

    [[nodiscard]] DenseTimeSeries& T() noexcept;
    [[nodiscard]] const DenseTimeSeries& T() const noexcept;
    [[nodiscard]] DenseTimeSeries& C() noexcept;
    [[nodiscard]] const DenseTimeSeries& C() const noexcept;
    [[nodiscard]] DenseTimeSeries& QS() noexcept;
    [[nodiscard]] const DenseTimeSeries& QS() const noexcept;
    [[nodiscard]] DenseTimeSeries& QA() noexcept;
    [[nodiscard]] const DenseTimeSeries& QA() const noexcept;
    [[nodiscard]] DenseTimeSeries& QE() noexcept;
    [[nodiscard]] const DenseTimeSeries& QE() const noexcept;
    [[nodiscard]] DenseTimeSeries& QI() noexcept;
    [[nodiscard]] const DenseTimeSeries& QI() const noexcept;
    [[nodiscard]] DenseTimeSeries& QR() noexcept;
    [[nodiscard]] const DenseTimeSeries& QR() const noexcept;
    [[nodiscard]] DenseTimeSeries& A() noexcept;
    [[nodiscard]] const DenseTimeSeries& A() const noexcept;
    [[nodiscard]] DenseTimeSeries& APH() noexcept;
    [[nodiscard]] const DenseTimeSeries& APH() const noexcept;
    [[nodiscard]] DenseTimeSeries& EPS() noexcept;
    [[nodiscard]] const DenseTimeSeries& EPS() const noexcept;
    [[nodiscard]] DenseTimeSeries& FX() noexcept;
    [[nodiscard]] const DenseTimeSeries& FX() const noexcept;
    [[nodiscard]] DenseTimeSeries& FY() noexcept;
    [[nodiscard]] const DenseTimeSeries& FY() const noexcept;
    [[nodiscard]] DenseTimeSeries& FZ() noexcept;
    [[nodiscard]] const DenseTimeSeries& FZ() const noexcept;

    [[nodiscard]] SparseTimeSeries& conductive_couplings() noexcept;
    [[nodiscard]] const SparseTimeSeries& conductive_couplings() const noexcept;
    [[nodiscard]] SparseTimeSeries& radiative_couplings() noexcept;
    [[nodiscard]] const SparseTimeSeries& radiative_couplings() const noexcept;
    [[nodiscard]] DenseMatrixTimeSeries& jacobian() noexcept;
    [[nodiscard]] const DenseMatrixTimeSeries& jacobian() const noexcept;

    [[nodiscard]] DenseTimeSeries& get_dense_attribute(DataModelAttribute attr);
    [[nodiscard]] const DenseTimeSeries& get_dense_attribute(
        DataModelAttribute attr) const;

    [[nodiscard]] SparseTimeSeries& get_sparse_attribute(
        DataModelAttribute attr);
    [[nodiscard]] const SparseTimeSeries& get_sparse_attribute(
        DataModelAttribute attr) const;

    [[nodiscard]] DenseMatrixTimeSeries& get_matrix_attribute(
        DataModelAttribute attr);
    [[nodiscard]] const DenseMatrixTimeSeries& get_matrix_attribute(
        DataModelAttribute attr) const;

    /// Labels every column with a ROOT node number.
    void set_node_numbers(std::vector<Index> node_numbers);
    /// Labels the columns with node numbers and submodels; see the
    /// constructor for the arguments and their checks.
    void set_node_numbers(std::vector<Index> node_numbers,
                          std::vector<SubmodelId> node_submodels,
                          std::vector<std::string> submodel_names);
    /// The node number of each column.
    [[nodiscard]] const std::vector<Index>& node_numbers() const noexcept;
    /// The submodel of each column.
    [[nodiscard]] const std::vector<SubmodelId>& node_submodels()
        const noexcept;
    /// The name of each submodel id, as it was when the data were stored:
    /// "root" at 0, empty for an id no column uses.
    [[nodiscard]] const std::vector<std::string>& submodel_names()
        const noexcept;

    [[nodiscard]] NamedConstants& constants() noexcept;
    [[nodiscard]] const NamedConstants& constants() const noexcept;

    /// The Stefan-Boltzmann constant [W m^-2 K^-4] that flow_radiative()
    /// applies to the stored radiative couplings: the one of the model the
    /// data comes from (a transient solver stores its network's with every
    /// output). STF_BOLTZ unless set.
    [[nodiscard]] double stefan_boltzmann() const noexcept;
    /// Throws std::invalid_argument unless the value is finite and positive.
    void set_stefan_boltzmann(double value);

    [[nodiscard]] std::vector<DataModelAttribute> populated_attributes() const;

    [[nodiscard]] Eigen::MatrixXd flow_conductive(Index node_num_1,
                                                  Index node_num_2) const;
    [[nodiscard]] Eigen::MatrixXd flow_conductive(
        const std::vector<Index>& node_nums_1,
        const std::vector<Index>& node_nums_2) const;
    [[nodiscard]] Eigen::MatrixXd flow_conductive(Index node_num_1,
                                                  Index node_num_2,
                                                  double time) const;
    [[nodiscard]] Eigen::MatrixXd flow_conductive(
        const std::vector<Index>& node_nums_1,
        const std::vector<Index>& node_nums_2, double time) const;
    [[nodiscard]] Eigen::MatrixXd flow_conductive(Index node_num_1,
                                                  Index node_num_2,
                                                  double start_time,
                                                  double end_time) const;
    [[nodiscard]] Eigen::MatrixXd flow_conductive(
        const std::vector<Index>& node_nums_1,
        const std::vector<Index>& node_nums_2, double start_time,
        double end_time) const;

    /// Flows between nodes of submodels: one submodel for each end.
    [[nodiscard]] Eigen::MatrixXd flow_conductive(Index node_num_1,
                                                  Index node_num_2,
                                                  SubmodelId submodel_1,
                                                  SubmodelId submodel_2) const;
    [[nodiscard]] Eigen::MatrixXd flow_conductive(
        const std::vector<Index>& node_nums_1,
        const std::vector<Index>& node_nums_2, SubmodelId submodel_1,
        SubmodelId submodel_2) const;
    [[nodiscard]] Eigen::MatrixXd flow_conductive(Index node_num_1,
                                                  Index node_num_2, double time,
                                                  SubmodelId submodel_1,
                                                  SubmodelId submodel_2) const;
    [[nodiscard]] Eigen::MatrixXd flow_conductive(
        const std::vector<Index>& node_nums_1,
        const std::vector<Index>& node_nums_2, double time,
        SubmodelId submodel_1, SubmodelId submodel_2) const;
    [[nodiscard]] Eigen::MatrixXd flow_conductive(
        Index node_num_1, Index node_num_2, double start_time, double end_time,
        SubmodelId submodel_1, SubmodelId submodel_2) const;
    [[nodiscard]] Eigen::MatrixXd flow_conductive(
        const std::vector<Index>& node_nums_1,
        const std::vector<Index>& node_nums_2, double start_time,
        double end_time, SubmodelId submodel_1, SubmodelId submodel_2) const;

    [[nodiscard]] Eigen::MatrixXd flow_radiative(Index node_num_1,
                                                 Index node_num_2) const;
    [[nodiscard]] Eigen::MatrixXd flow_radiative(
        const std::vector<Index>& node_nums_1,
        const std::vector<Index>& node_nums_2) const;
    [[nodiscard]] Eigen::MatrixXd flow_radiative(Index node_num_1,
                                                 Index node_num_2,
                                                 double time) const;
    [[nodiscard]] Eigen::MatrixXd flow_radiative(
        const std::vector<Index>& node_nums_1,
        const std::vector<Index>& node_nums_2, double time) const;
    [[nodiscard]] Eigen::MatrixXd flow_radiative(Index node_num_1,
                                                 Index node_num_2,
                                                 double start_time,
                                                 double end_time) const;
    [[nodiscard]] Eigen::MatrixXd flow_radiative(
        const std::vector<Index>& node_nums_1,
        const std::vector<Index>& node_nums_2, double start_time,
        double end_time) const;

    /// Flows between nodes of submodels: one submodel for each end.
    [[nodiscard]] Eigen::MatrixXd flow_radiative(Index node_num_1,
                                                 Index node_num_2,
                                                 SubmodelId submodel_1,
                                                 SubmodelId submodel_2) const;
    [[nodiscard]] Eigen::MatrixXd flow_radiative(
        const std::vector<Index>& node_nums_1,
        const std::vector<Index>& node_nums_2, SubmodelId submodel_1,
        SubmodelId submodel_2) const;
    [[nodiscard]] Eigen::MatrixXd flow_radiative(Index node_num_1,
                                                 Index node_num_2, double time,
                                                 SubmodelId submodel_1,
                                                 SubmodelId submodel_2) const;
    [[nodiscard]] Eigen::MatrixXd flow_radiative(
        const std::vector<Index>& node_nums_1,
        const std::vector<Index>& node_nums_2, double time,
        SubmodelId submodel_1, SubmodelId submodel_2) const;
    [[nodiscard]] Eigen::MatrixXd flow_radiative(
        Index node_num_1, Index node_num_2, double start_time, double end_time,
        SubmodelId submodel_1, SubmodelId submodel_2) const;
    [[nodiscard]] Eigen::MatrixXd flow_radiative(
        const std::vector<Index>& node_nums_1,
        const std::vector<Index>& node_nums_2, double start_time,
        double end_time, SubmodelId submodel_1, SubmodelId submodel_2) const;

  private:
    DenseTimeSeries _T;
    DenseTimeSeries _C;
    DenseTimeSeries _QS;
    DenseTimeSeries _QA;
    DenseTimeSeries _QE;
    DenseTimeSeries _QI;
    DenseTimeSeries _QR;
    DenseTimeSeries _A;
    DenseTimeSeries _APH;
    DenseTimeSeries _EPS;
    DenseTimeSeries _FX;
    DenseTimeSeries _FY;
    DenseTimeSeries _FZ;

    SparseTimeSeries _conductive_couplings;
    SparseTimeSeries _radiative_couplings;
    DenseMatrixTimeSeries _jacobian;

    std::vector<Index> _node_numbers;
    std::vector<SubmodelId> _node_submodels;
    std::vector<std::string> _submodel_names;
    NamedConstants _constants;
    double _stefan_boltzmann = STF_BOLTZ;
};

}  // namespace pycanha
