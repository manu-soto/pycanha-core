#pragma once

// A plate model and exact comparisons, shared by the tests of a build into a
// thermal model that is not empty.

#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "pycanha-core/conduction/options.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/materials/bulk_material.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/rectangle.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/couplingmatrices.hpp"
#include "pycanha-core/tmm/couplingsources.hpp"
#include "pycanha-core/tmm/networkmerge.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/nodesources.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalmodel.hpp"

namespace pycanha::test_rebuild {

inline constexpr double third = 1.0 / 3.0;

// A unit plate of unit bulk (conductivity, density, heat capacity and
// thickness 1) cut along its first direction at `dir1` and its second at
// `dir2`; nodes 1, 2, ... direction 1 fastest. A conductance reads as the
// shape factor and a capacity as the area.
[[nodiscard]] inline gmm::ThermalMesh plate_mesh(std::vector<double> dir1,
                                                 std::vector<double> dir2 = {
                                                     0.0, 1.0}) {
    gmm::ThermalMesh mesh(std::move(dir1), std::move(dir2));
    mesh.set_side1_material(
        std::make_shared<gmm::BulkMaterial>("unit", 1.0, 1.0, 1.0));
    mesh.set_side1_thick(1.0);
    mesh.set_node1_start(1);
    mesh.set_node1_step(1);
    mesh.set_conductive_active_side(gmm::ActiveSide::Side1);
    return mesh;
}

// A plate `length` long in its first direction and 1 in its second.
[[nodiscard]] inline gmm::Rectangle rectangle(double length) {
    return {{0.0, 0.0, 0.0}, {length, 0.0, 0.0}, {0.0, 1.0, 0.0}};
}

// A model whose geometry is one plate, meshed as given.
struct PlateModel {
    std::shared_ptr<ThermalMathematicalModel> tmm;
    std::unique_ptr<ThermalModel> model;
    std::shared_ptr<gmm::GeometryItem> plate;

    explicit PlateModel(gmm::ThermalMesh mesh)
        : tmm(std::make_shared<ThermalMathematicalModel>("plate")),
          model(std::make_unique<ThermalModel>(
              "plate", tmm, std::make_shared<gmm::GeometryModel>("plate"))),
          plate(std::make_shared<gmm::GeometryItem>("plate", rectangle(1.0),
                                                    std::move(mesh))) {
        model->gmm().add(plate);
    }

    [[nodiscard]] conduction::TmmBuildReport build(
        const conduction::TmmBuildOptions& options = {}) const {
        return model->build_tmm_from_gmm(options);
    }
    conduction::TmmBuildReport remesh(
        gmm::ThermalMesh mesh,
        const conduction::TmmBuildOptions& options = {}) {
        plate->set_thermal_mesh(std::move(mesh));
        return build(options);
    }
    // The same mesh on a plate of another length.
    conduction::TmmBuildReport reshape(
        double length, const conduction::TmmBuildOptions& options = {}) const {
        plate->set_primitive(rectangle(length));
        return build(options);
    }
    ConductiveCouplings& gl() { return tmm->conductive_couplings(); }
    Nodes& nodes() { return tmm->nodes(); }
    Formulas& formulas() { return tmm->formulas(); }
};

// The counts of a merge, in one comparable value.
struct Counts {
    std::size_t nodes_added = 0;
    std::size_t nodes_removed = 0;
    std::size_t nodes_released = 0;
    std::size_t nodes_shared = 0;
    std::size_t couplings_added = 0;
    std::size_t couplings_removed = 0;
    std::size_t user_values_kept = 0;
    std::size_t file_values_kept = 0;
    std::size_t values_replaced = 0;
    std::size_t formulas_removed = 0;
    std::size_t formulas_deleted = 0;
    std::size_t lost_items_dropped = 0;

    [[nodiscard]] bool operator==(const Counts&) const = default;
};

[[nodiscard]] inline Counts counts(const ExistingDataReport& report) {
    return {.nodes_added = report.nodes_added,
            .nodes_removed = report.nodes_removed,
            .nodes_released = report.nodes_released,
            .nodes_shared = report.nodes_shared,
            .couplings_added = report.couplings_added,
            .couplings_removed = report.couplings_removed,
            .user_values_kept = report.user_values_kept,
            .file_values_kept = report.file_values_kept,
            .values_replaced = report.values_replaced,
            .formulas_removed = report.formulas_removed,
            .formulas_deleted = report.formulas_deleted,
            .lost_items_dropped = report.lost_items_dropped};
}

// Adds nodes of one type, as `source`, at temperature `temperature`.
inline BulkReport add_nodes(Nodes& nodes, char type,
                            const std::vector<NodeNum>& numbers,
                            double temperature, Origin source = Origin::user) {
    const std::vector<double> temperatures(numbers.size(), temperature);
    return nodes.add_nodes(NodeBatch{.type = type,
                                     .numbers = numbers,
                                     .temperature = temperatures,
                                     .source = source});
}

// One conductive coupling written as `source`.
inline BulkReport add_coupling(ConductiveCouplings& couplings, NodeNum first,
                               NodeNum second, double value, Origin source) {
    const std::array<NodeNum, 1> firsts{first};
    const std::array<NodeNum, 1> seconds{second};
    const std::array<double, 1> values{value};
    return couplings.add_couplings(firsts, seconds, values,
                                   CouplingMerge::OVERWRITE, source);
}

// Every stored value, source and node of two models, compared exactly.
[[nodiscard]] inline bool same_blocks(ThermalMathematicalModel& first,
                                      ThermalMathematicalModel& second) {
    for (const auto block :
         {CouplingBlock::dd, CouplingBlock::db, CouplingBlock::bb}) {
        auto& a = first.conductive_couplings().matrices();
        auto& b = second.conductive_couplings().matrices();
        a.compress();
        b.compress();
        const auto& left = a.sparse(block);
        const auto& right = b.sparse(block);
        const auto stored = static_cast<std::size_t>(left.nonZeros());
        if (left.rows() != right.rows() || left.cols() != right.cols() ||
            left.nonZeros() != right.nonZeros()) {
            return false;
        }
        const std::span<const int> outer_a(
            left.outerIndexPtr(), static_cast<std::size_t>(left.rows()) + 1U);
        const std::span<const int> outer_b(
            right.outerIndexPtr(), static_cast<std::size_t>(right.rows()) + 1U);
        const std::span<const int> inner_a(left.innerIndexPtr(), stored);
        const std::span<const int> inner_b(right.innerIndexPtr(), stored);
        const std::span<const double> values_a(left.valuePtr(), stored);
        const std::span<const double> values_b(right.valuePtr(), stored);
        const auto sources_a = a.sources(block).laid_out();
        const auto sources_b = b.sources(block).laid_out();
        if (!std::ranges::equal(outer_a, outer_b) ||
            !std::ranges::equal(inner_a, inner_b) ||
            !std::ranges::equal(values_a, values_b) ||
            !std::ranges::equal(sources_a, sources_b)) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] inline bool same_nodes(ThermalMathematicalModel& first,
                                     ThermalMathematicalModel& second) {
    const Nodes& a = first.nodes();
    const Nodes& b = second.nodes();
    if (a.node_numbers() != b.node_numbers() ||
        a.get_num_diff_nodes() != b.get_num_diff_nodes()) {
        return false;
    }
    const std::array<NodeAttribute, 7> values{
        NodeAttribute::T, NodeAttribute::C,  NodeAttribute::QI,
        NodeAttribute::A, NodeAttribute::FX, NodeAttribute::FY,
        NodeAttribute::FZ};
    const std::array<NodeAttribute, 5> makers{
        NodeAttribute::T, NodeAttribute::C, NodeAttribute::A, NodeAttribute::FX,
        NodeAttribute::QI};
    const auto same_values = [&a, &b](NodeAttribute attribute) {
        return a.get_values(attribute) == b.get_values(attribute);
    };
    const auto same_makers = [&a, &b, &makers](NodeNum number) {
        return a.owners(number) == b.owners(number) &&
               std::ranges::all_of(makers, [&](NodeAttribute attribute) {
                   return a.source(number, attribute) ==
                          b.source(number, attribute);
               });
    };
    return std::ranges::all_of(values, same_values) &&
           std::ranges::all_of(a.node_numbers(), same_makers);
}

[[nodiscard]] inline solvers::Settings steady_settings() {
    solvers::Settings settings;
    settings.max_iterations = 100;
    settings.tolerance = 1e-9;
    return settings;
}

}  // namespace pycanha::test_rebuild
