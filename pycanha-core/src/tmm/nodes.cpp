#include "pycanha-core/tmm/nodes.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/entity.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/couplings.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodesources.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/utils/logger.hpp"

using namespace pycanha;  // NOLINT(build/namespaces)

// Default constructor
Nodes::Nodes() {
    SPDLOG_LOGGER_TRACE(pycanha::get_logger(),
                        "Default constructor of TNs called");

    // Create the shared pointer with a dummy destructor, otherwise TNs
    // destructor would be called twice
    _self_pointer = std::shared_ptr<Nodes>(this, [](Nodes* /*p*/) {});
}

// Copy Constructor
Nodes::Nodes(const Nodes& other)
    : estimated_number_of_nodes(other.estimated_number_of_nodes),
      _diff_node_keys(other._diff_node_keys),
      _bound_node_keys(other._bound_node_keys),
      _submodels(other._submodels),
      T_vector(other.T_vector),
      C_vector(other.C_vector),
      qs_vector(other.qs_vector),
      qa_vector(other.qa_vector),
      qe_vector(other.qe_vector),
      qi_vector(other.qi_vector),
      qr_vector(other.qr_vector),
      a_vector(other.a_vector),
      fx_vector(other.fx_vector),
      fy_vector(other.fy_vector),
      fz_vector(other.fz_vector),
      eps_vector(other.eps_vector),
      aph_vector(other.aph_vector),
      _root_table(other._root_table),
      _submodel_tables(other._submodel_tables),
      _structure_version(other._structure_version),
      _mapped_version(other._mapped_version),
      _sources(other._sources) {
    SPDLOG_LOGGER_TRACE(pycanha::get_logger(),
                        "Copy constructor of TNs called");

    // Create the shared pointer with a dummy destructor, otherwise TNs
    // destructor would be called twice
    _self_pointer = std::shared_ptr<Nodes>(this, [](Nodes* /*p*/) {});
}

// Copy Assignment Operator
Nodes& Nodes::operator=(const Nodes& other) {
    if (this != &other) {
        SPDLOG_LOGGER_TRACE(pycanha::get_logger(),
                            "Copy assignment operator of TNs called");

        // Copy data members
        estimated_number_of_nodes = other.estimated_number_of_nodes;
        _diff_node_keys = other._diff_node_keys;
        _bound_node_keys = other._bound_node_keys;
        _submodels = other._submodels;
        T_vector = other.T_vector;
        C_vector = other.C_vector;
        qs_vector = other.qs_vector;
        qa_vector = other.qa_vector;
        qe_vector = other.qe_vector;
        qi_vector = other.qi_vector;
        qr_vector = other.qr_vector;
        a_vector = other.a_vector;
        fx_vector = other.fx_vector;
        fy_vector = other.fy_vector;
        fz_vector = other.fz_vector;
        eps_vector = other.eps_vector;
        aph_vector = other.aph_vector;
        _root_table = other._root_table;
        _submodel_tables = other._submodel_tables;
        _sources = other._sources;
        // A whole new structure under whatever observes this instance: a
        // version neither side has used yet.
        _structure_version =
            std::max(_structure_version, other._structure_version) + 1U;
        _mapped_version = other.is_mapped() ? _structure_version : 0U;

        // Recreate self_pointer
        _self_pointer = std::shared_ptr<Nodes>(this, [](Nodes* /*p*/) {});
    }
    return *this;
}

// Move Constructor
Nodes::Nodes(Nodes&& other) noexcept
    : estimated_number_of_nodes(other.estimated_number_of_nodes),
      _self_pointer(std::move(other._self_pointer)),
      _diff_node_keys(std::move(other._diff_node_keys)),
      _bound_node_keys(std::move(other._bound_node_keys)),
      _submodels(std::move(other._submodels)),
      T_vector(std::move(other.T_vector)),
      C_vector(std::move(other.C_vector)),
      qs_vector(std::move(other.qs_vector)),
      qa_vector(std::move(other.qa_vector)),
      qe_vector(std::move(other.qe_vector)),
      qi_vector(std::move(other.qi_vector)),
      qr_vector(std::move(other.qr_vector)),
      a_vector(std::move(other.a_vector)),
      fx_vector(std::move(other.fx_vector)),
      fy_vector(std::move(other.fy_vector)),
      fz_vector(std::move(other.fz_vector)),
      eps_vector(std::move(other.eps_vector)),
      aph_vector(std::move(other.aph_vector)),
      _root_table(std::move(other._root_table)),
      _submodel_tables(std::move(other._submodel_tables)),
      _structure_version(other._structure_version),
      _mapped_version(other._mapped_version),
      _sources(std::move(other._sources)),
      _formula_marks_at(other._formula_marks_at) {
    SPDLOG_LOGGER_TRACE(pycanha::get_logger(),
                        "Move constructor of TNs called");

    // Reset the other object's self_pointer
    other._self_pointer.reset();
}

// Move Assignment Operator
Nodes& Nodes::operator=(Nodes&& other) noexcept {
    if (this != &other) {
        SPDLOG_LOGGER_TRACE(pycanha::get_logger(),
                            "Move assignment operator of TNs called");

        // Move data members
        estimated_number_of_nodes = other.estimated_number_of_nodes;
        _diff_node_keys = std::move(other._diff_node_keys);
        _bound_node_keys = std::move(other._bound_node_keys);
        _submodels = std::move(other._submodels);
        T_vector = std::move(other.T_vector);
        C_vector = std::move(other.C_vector);
        qs_vector = std::move(other.qs_vector);
        qa_vector = std::move(other.qa_vector);
        qe_vector = std::move(other.qe_vector);
        qi_vector = std::move(other.qi_vector);
        qr_vector = std::move(other.qr_vector);
        a_vector = std::move(other.a_vector);
        fx_vector = std::move(other.fx_vector);
        fy_vector = std::move(other.fy_vector);
        fz_vector = std::move(other.fz_vector);
        eps_vector = std::move(other.eps_vector);
        aph_vector = std::move(other.aph_vector);
        const bool other_mapped = other.is_mapped();
        _root_table = std::move(other._root_table);
        _submodel_tables = std::move(other._submodel_tables);
        _sources = std::move(other._sources);
        _structure_version =
            std::max(_structure_version, other._structure_version) + 1U;
        _mapped_version = other_mapped ? _structure_version : 0U;

        // Transfer the self_pointer
        _self_pointer = std::move(other._self_pointer);

        // Reset the other object's self_pointer
        other._self_pointer.reset();
    }
    return *this;
}

// Destructor
Nodes::~Nodes() {
    SPDLOG_LOGGER_TRACE(pycanha::get_logger(), "Destructor of TNs called");
    // A coupling container still registered here cannot own this instance
    // (it would have unregistered before releasing it), so it holds a
    // non-owning handle that is about to dangle: cut it.
    while (_first_observer != nullptr) {
        Couplings* observer = _first_observer;
        remove_observer(observer);
        observer->_nodes.reset();
    }
}

void Nodes::ensure_node_map() const {
    if (!is_mapped()) {
        create_node_num_map();
    }
}

bool Nodes::NumberTable::store(NodeNum node_num, Index index, Index limit) {
    if (!dense_mapped) {
        sparse[node_num] = index;
        return true;
    }
    const Index offset =
        static_cast<Index>(node_num) - static_cast<Index>(base);
    if (offset < 0) {
        return false;
    }
    if (offset >= std::ssize(dense)) {
        if (offset >= limit) {
            return false;
        }
        dense.resize(to_sizet(offset + 1), -1);
    }
    dense[to_sizet(offset)] = static_cast<std::int32_t>(index);
    return true;
}

void Nodes::NumberTable::reset(NodeNum lowest, NodeNum highest, Index count,
                               Index limit) {
    dense.clear();
    sparse.clear();
    base = 0;
    dense_mapped = true;
    if (count == 0) {
        return;
    }
    const Index span =
        static_cast<Index>(highest) - static_cast<Index>(lowest) + 1;
    dense_mapped = span <= limit;
    if (dense_mapped) {
        base = lowest;
        dense.assign(to_sizet(span), -1);
    } else {
        sparse.reserve(to_sizet(count));
    }
}

void Nodes::NumberTable::fill(std::span<const NodeKey> keys, NodeKey offset,
                              Index first_index) {
    if (dense_mapped) {
        // reset() sized the table for every number, so no check is needed.
        const NodeKey shift = offset + base;
        for (std::size_t position = 0; position < keys.size(); ++position) {
            const Index slot = keys[position] - shift;
            dense[to_sizet(slot)] =
                static_cast<std::int32_t>(first_index + to_idx(position));
        }
        return;
    }
    for (std::size_t position = 0; position < keys.size(); ++position) {
        sparse.emplace(keys[position] - offset, first_index + to_idx(position));
    }
}

std::optional<Index> Nodes::lookup_node_index(NodeNum node_num,
                                              SubmodelId submodel) const {
    if (submodel == ROOT_SUBMODEL) {
        return _root_table.find(node_num);
    }
    const auto slot = std::size_t{std::to_underlying(submodel)};
    if (slot >= _submodel_tables.size()) {
        return std::nullopt;
    }
    return _submodel_tables[slot].find(node_num);
}

std::optional<Index> Nodes::lookup_key(NodeKey key) const {
    return lookup_node_index(node_key::number(key), node_key::submodel(key));
}

// Kept out of the lookups, which are on the path of every getter and setter:
// building the text there slows them down even when no node is missing.
void Nodes::warn_missing_node(const char* prefix, NodeNum node_num,
                              SubmodelId submodel) const {
    SPDLOG_LOGGER_WARN(pycanha::get_logger(),
                       "{} error: node {} does not exist", prefix,
                       node_label(node_num, submodel));
}

bool Nodes::find_node_index(NodeNum node_num, Index& index,
                            const char* error_prefix) const {
    ensure_node_map();
    const std::optional<Index> found = lookup_node_index(node_num);
    if (!found.has_value()) {
        if (error_prefix != nullptr) {
            warn_missing_node(error_prefix, node_num, ROOT_SUBMODEL);
        }
        return false;
    }
    index = *found;
    return true;
}

bool Nodes::find_node_index(NodeNum node_num, SubmodelId submodel, Index& index,
                            const char* error_prefix) const {
    ensure_node_map();
    const std::optional<Index> found = lookup_node_index(node_num, submodel);
    if (!found.has_value()) {
        if (error_prefix != nullptr) {
            warn_missing_node(error_prefix, node_num, submodel);
        }
        return false;
    }
    index = *found;
    return true;
}

// The helpers below take the node as `where...`: a number (ROOT) or a number
// and a submodel, forwarded to the matching find_node_index. Each accessor is
// one find and one branch, with no intermediate result to test again.

template <typename... Where>
double Nodes::resolve_get_dense_attr(const std::vector<double>& storage,
                                     const char* prefix, Where... where) const {
    Index index = 0;
    if (!find_node_index(where..., index, prefix)) {
        return std::nan("");
    }
    return storage[to_sizet(index)];
}

std::shared_ptr<Formulas> Nodes::formulas_to_release(NodeQuantity quantity,
                                                     OriginRank writer) const {
    if (_formula_counts == nullptr || _solve_depth.solving() ||
        !_formula_counts->may_hold_below(quantity, writer)) {
        return nullptr;
    }
    return _formulas.lock();
}

void Nodes::release_user_formula(NodeQuantity quantity, Index index) {
    if (const auto formulas = _formulas.lock(); formulas != nullptr) {
        release_formula(*formulas, quantity, index, OriginRank::user);
    }
}

template <typename... Where>
bool Nodes::resolve_set_dense_attr(std::vector<double>& storage,
                                   NodeQuantity quantity, double value,
                                   const char* prefix, Where... where) {
    Index index = 0;
    if (!find_node_index(where..., index, prefix)) {
        return false;
    }
    storage[to_sizet(index)] = value;
    after_user_write(quantity, index);
    return true;
}

template <typename... Where>
double* Nodes::resolve_get_dense_attr_ref(std::vector<double>& storage,
                                          const char* prefix,
                                          Where... where) const {
    Index index = 0;
    if (!find_node_index(where..., index, prefix)) {
        return nullptr;
    }
    return &storage[to_sizet(index)];
}

template <typename... Where>
double Nodes::resolve_get_sparse_attr(
    const Eigen::SparseVector<double>& storage, const char* prefix,
    Where... where) const {
    Index index = 0;
    if (!find_node_index(where..., index, prefix)) {
        return std::nan("");
    }
    return storage.coeff(index);
}

template <typename... Where>
bool Nodes::resolve_set_sparse_attr(Eigen::SparseVector<double>& storage,
                                    NodeQuantity quantity, double value,
                                    const char* prefix, Where... where) {
    Index index = 0;
    if (!find_node_index(where..., index, prefix)) {
        return false;
    }
    storage.coeffRef(index) = value;
    after_user_write(quantity, index);
    return true;
}

template <typename... Where>
double* Nodes::resolve_get_sparse_attr_ref(Eigen::SparseVector<double>& storage,
                                           const char* prefix,
                                           Where... where) const {
    Index index = 0;
    if (!find_node_index(where..., index, prefix)) {
        return nullptr;
    }
    return &storage.coeffRef(index);
}

void Nodes::make_dense(std::vector<double>& load) const {
    if (load.empty()) {
        load.assign(T_vector.size(), 0.0);
    }
}

std::array<std::vector<double>*, 5> Nodes::loads() noexcept {
    return {&qs_vector, &qa_vector, &qe_vector, &qi_vector, &qr_vector};
}

template <typename... Where>
double Nodes::resolve_get_load_attr(const std::vector<double>& storage,
                                    const char* prefix, Where... where) const {
    Index index = 0;
    if (!find_node_index(where..., index, prefix)) {
        return std::nan("");
    }
    return storage.empty() ? 0.0 : storage[to_sizet(index)];
}

template <typename... Where>
bool Nodes::resolve_set_load_attr(std::vector<double>& storage,
                                  NodeQuantity quantity, double value,
                                  const char* prefix, Where... where) {
    Index index = 0;
    if (!find_node_index(where..., index, prefix)) {
        return false;
    }
    // An empty load already reads zero everywhere: it stays empty, and the
    // zero is the user's all the same.
    if (!storage.empty() || value != 0.0) {
        make_dense(storage);
        storage[to_sizet(index)] = value;
    }
    after_user_write(quantity, index);
    return true;
}

template <typename... Where>
double* Nodes::resolve_get_load_attr_ref(std::vector<double>& storage,
                                         const char* prefix,
                                         Where... where) const {
    Index index = 0;
    if (!find_node_index(where..., index, prefix)) {
        return nullptr;
    }
    make_dense(storage);
    return &storage[to_sizet(index)];
}

void Nodes::add_node(Node& node) { add_node(node, ROOT_SUBMODEL); }

void Nodes::add_node(Node& node, SubmodelId submodel) {
    // Info obtained from "node"
    const char type = node.get_type();
    const NodeNum node_num = node.get_node_num();

    Index insert_idx = 0;

    if (!_submodels.contains(submodel)) {
        SPDLOG_LOGGER_ERROR(pycanha::get_logger(),
                            "Node {} not inserted: there is no submodel with "
                            "id {}.",
                            node_num, std::to_underlying(submodel));
        return;
    }
    if (!is_valid_node_num(node_num)) {
        SPDLOG_LOGGER_ERROR(pycanha::get_logger(),
                            "Node {} not inserted: node numbers must lie "
                            "strictly between -2^47 and 2^47.",
                            node_num);
        return;
    }
    if (num_nodes() >= MAX_NUM_NODES) {
        SPDLOG_LOGGER_ERROR(pycanha::get_logger(),
                            "Node {} not inserted: the model already holds "
                            "the maximum of {} nodes.",
                            node_num, MAX_NUM_NODES);
        return;
    }

    // Searched in the sorted key vectors rather than in the map, so an
    // insertion never forces a rebuild of the map.
    const NodeKey key = node_key::make(node_num, submodel);
    if (has_node_key(key)) {
        SPDLOG_LOGGER_ERROR(pycanha::get_logger(), "Node {} already inserted.",
                            key_label(key));
        return;
    }

    if (type == 'D') {
        auto it = std::ranges::upper_bound(_diff_node_keys, key);
        insert_idx = to_idx(std::distance(_diff_node_keys.begin(), it));
    } else if (type == 'B') {
        auto it = std::ranges::upper_bound(_bound_node_keys, key);
        insert_idx = to_idx(std::distance(_bound_node_keys.begin(), it));
        insert_idx += to_idx(_diff_node_keys.size());
    } else {
        SPDLOG_LOGGER_ERROR(pycanha::get_logger(), "Wrong node type.");
        return;
    }

    add_node_insert_idx(node, insert_idx, key);
}

void Nodes::add_nodes(std::vector<Node>& node_vector) {
    for (auto& node : node_vector) {
        add_node(node);
    }
}

Index Nodes::num_nodes() const { return to_idx(T_vector.size()); }

Index Nodes::get_num_nodes() const { return to_idx(T_vector.size()); }

Index Nodes::get_num_diff_nodes() const {
    return to_idx(_diff_node_keys.size());
}

Index Nodes::get_num_bound_nodes() const {
    return to_idx(_bound_node_keys.size());
}

double Nodes::get_T(NodeNum node_num) {
    return resolve_get_dense_attr(T_vector, "Get", node_num);
}

double Nodes::get_T(NodeNum node_num, SubmodelId submodel) {
    return resolve_get_dense_attr(T_vector, "Get", node_num, submodel);
}

bool Nodes::set_T(NodeNum node_num, double T) {
    return resolve_set_dense_attr(T_vector, NodeQuantity::T, T, "Set",
                                  node_num);
}

bool Nodes::set_T(NodeNum node_num, double value, SubmodelId submodel) {
    return resolve_set_dense_attr(T_vector, NodeQuantity::T, value, "Set",
                                  node_num, submodel);
}

double* Nodes::get_T_value_ref(NodeNum node_num) {
    return resolve_get_dense_attr_ref(T_vector, "Get", node_num);
}

double* Nodes::get_T_value_ref(NodeNum node_num, SubmodelId submodel) {
    return resolve_get_dense_attr_ref(T_vector, "Get", node_num, submodel);
}

double Nodes::get_C(NodeNum node_num) {
    return resolve_get_dense_attr(C_vector, "Get", node_num);
}

double Nodes::get_C(NodeNum node_num, SubmodelId submodel) {
    return resolve_get_dense_attr(C_vector, "Get", node_num, submodel);
}

bool Nodes::set_C(NodeNum node_num, double C) {
    return resolve_set_dense_attr(C_vector, NodeQuantity::C, C, "Set",
                                  node_num);
}

bool Nodes::set_C(NodeNum node_num, double value, SubmodelId submodel) {
    return resolve_set_dense_attr(C_vector, NodeQuantity::C, value, "Set",
                                  node_num, submodel);
}

double* Nodes::get_C_value_ref(NodeNum node_num) {
    return resolve_get_dense_attr_ref(C_vector, "Get", node_num);
}

double* Nodes::get_C_value_ref(NodeNum node_num, SubmodelId submodel) {
    return resolve_get_dense_attr_ref(C_vector, "Get", node_num, submodel);
}

double Nodes::get_qs(NodeNum node_num) {
    return resolve_get_load_attr(qs_vector, "Get", node_num);
}

double Nodes::get_qs(NodeNum node_num, SubmodelId submodel) {
    return resolve_get_load_attr(qs_vector, "Get", node_num, submodel);
}

bool Nodes::set_qs(NodeNum node_num, double value) {
    return resolve_set_load_attr(qs_vector, NodeQuantity::QS, value, "Set",
                                 node_num);
}

bool Nodes::set_qs(NodeNum node_num, double value, SubmodelId submodel) {
    return resolve_set_load_attr(qs_vector, NodeQuantity::QS, value, "Set",
                                 node_num, submodel);
}

double* Nodes::get_qs_value_ref(NodeNum node_num) {
    return resolve_get_load_attr_ref(qs_vector, "Get", node_num);
}

double* Nodes::get_qs_value_ref(NodeNum node_num, SubmodelId submodel) {
    return resolve_get_load_attr_ref(qs_vector, "Get", node_num, submodel);
}

double Nodes::get_qa(NodeNum node_num) {
    return resolve_get_load_attr(qa_vector, "Get", node_num);
}

double Nodes::get_qa(NodeNum node_num, SubmodelId submodel) {
    return resolve_get_load_attr(qa_vector, "Get", node_num, submodel);
}

bool Nodes::set_qa(NodeNum node_num, double value) {
    return resolve_set_load_attr(qa_vector, NodeQuantity::QA, value, "Set",
                                 node_num);
}

bool Nodes::set_qa(NodeNum node_num, double value, SubmodelId submodel) {
    return resolve_set_load_attr(qa_vector, NodeQuantity::QA, value, "Set",
                                 node_num, submodel);
}

double* Nodes::get_qa_value_ref(NodeNum node_num) {
    return resolve_get_load_attr_ref(qa_vector, "Get", node_num);
}

double* Nodes::get_qa_value_ref(NodeNum node_num, SubmodelId submodel) {
    return resolve_get_load_attr_ref(qa_vector, "Get", node_num, submodel);
}

double Nodes::get_qe(NodeNum node_num) {
    return resolve_get_load_attr(qe_vector, "Get", node_num);
}

double Nodes::get_qe(NodeNum node_num, SubmodelId submodel) {
    return resolve_get_load_attr(qe_vector, "Get", node_num, submodel);
}

bool Nodes::set_qe(NodeNum node_num, double value) {
    return resolve_set_load_attr(qe_vector, NodeQuantity::QE, value, "Set",
                                 node_num);
}

bool Nodes::set_qe(NodeNum node_num, double value, SubmodelId submodel) {
    return resolve_set_load_attr(qe_vector, NodeQuantity::QE, value, "Set",
                                 node_num, submodel);
}

double* Nodes::get_qe_value_ref(NodeNum node_num) {
    return resolve_get_load_attr_ref(qe_vector, "Get", node_num);
}

double* Nodes::get_qe_value_ref(NodeNum node_num, SubmodelId submodel) {
    return resolve_get_load_attr_ref(qe_vector, "Get", node_num, submodel);
}

double Nodes::get_qi(NodeNum node_num) {
    return resolve_get_load_attr(qi_vector, "Get", node_num);
}

double Nodes::get_qi(NodeNum node_num, SubmodelId submodel) {
    return resolve_get_load_attr(qi_vector, "Get", node_num, submodel);
}

bool Nodes::set_qi(NodeNum node_num, double value) {
    return resolve_set_load_attr(qi_vector, NodeQuantity::QI, value, "Set",
                                 node_num);
}

bool Nodes::set_qi(NodeNum node_num, double value, SubmodelId submodel) {
    return resolve_set_load_attr(qi_vector, NodeQuantity::QI, value, "Set",
                                 node_num, submodel);
}

double* Nodes::get_qi_value_ref(NodeNum node_num) {
    return resolve_get_load_attr_ref(qi_vector, "Get", node_num);
}

double* Nodes::get_qi_value_ref(NodeNum node_num, SubmodelId submodel) {
    return resolve_get_load_attr_ref(qi_vector, "Get", node_num, submodel);
}

double Nodes::get_qr(NodeNum node_num) {
    return resolve_get_load_attr(qr_vector, "Get", node_num);
}

double Nodes::get_qr(NodeNum node_num, SubmodelId submodel) {
    return resolve_get_load_attr(qr_vector, "Get", node_num, submodel);
}

bool Nodes::set_qr(NodeNum node_num, double value) {
    return resolve_set_load_attr(qr_vector, NodeQuantity::QR, value, "Set",
                                 node_num);
}

bool Nodes::set_qr(NodeNum node_num, double value, SubmodelId submodel) {
    return resolve_set_load_attr(qr_vector, NodeQuantity::QR, value, "Set",
                                 node_num, submodel);
}

double* Nodes::get_qr_value_ref(NodeNum node_num) {
    return resolve_get_load_attr_ref(qr_vector, "Get", node_num);
}

double* Nodes::get_qr_value_ref(NodeNum node_num, SubmodelId submodel) {
    return resolve_get_load_attr_ref(qr_vector, "Get", node_num, submodel);
}

double Nodes::get_a(NodeNum node_num) {
    return resolve_get_sparse_attr(a_vector, "Get", node_num);
}

double Nodes::get_a(NodeNum node_num, SubmodelId submodel) {
    return resolve_get_sparse_attr(a_vector, "Get", node_num, submodel);
}

bool Nodes::set_a(NodeNum node_num, double value) {
    return resolve_set_sparse_attr(a_vector, NodeQuantity::A, value, "Set",
                                   node_num);
}

bool Nodes::set_a(NodeNum node_num, double value, SubmodelId submodel) {
    return resolve_set_sparse_attr(a_vector, NodeQuantity::A, value, "Set",
                                   node_num, submodel);
}

double* Nodes::get_a_value_ref(NodeNum node_num) {
    return resolve_get_sparse_attr_ref(a_vector, "Get", node_num);
}

double* Nodes::get_a_value_ref(NodeNum node_num, SubmodelId submodel) {
    return resolve_get_sparse_attr_ref(a_vector, "Get", node_num, submodel);
}

double Nodes::get_fx(NodeNum node_num) {
    return resolve_get_sparse_attr(fx_vector, "Get", node_num);
}

double Nodes::get_fx(NodeNum node_num, SubmodelId submodel) {
    return resolve_get_sparse_attr(fx_vector, "Get", node_num, submodel);
}

bool Nodes::set_fx(NodeNum node_num, double value) {
    return resolve_set_sparse_attr(fx_vector, NodeQuantity::POSITION, value,
                                   "Set", node_num);
}

bool Nodes::set_fx(NodeNum node_num, double value, SubmodelId submodel) {
    return resolve_set_sparse_attr(fx_vector, NodeQuantity::POSITION, value,
                                   "Set", node_num, submodel);
}

double* Nodes::get_fx_value_ref(NodeNum node_num) {
    return resolve_get_sparse_attr_ref(fx_vector, "Get", node_num);
}

double* Nodes::get_fx_value_ref(NodeNum node_num, SubmodelId submodel) {
    return resolve_get_sparse_attr_ref(fx_vector, "Get", node_num, submodel);
}

double Nodes::get_fy(NodeNum node_num) {
    return resolve_get_sparse_attr(fy_vector, "Get", node_num);
}

double Nodes::get_fy(NodeNum node_num, SubmodelId submodel) {
    return resolve_get_sparse_attr(fy_vector, "Get", node_num, submodel);
}

bool Nodes::set_fy(NodeNum node_num, double value) {
    return resolve_set_sparse_attr(fy_vector, NodeQuantity::POSITION, value,
                                   "Set", node_num);
}

bool Nodes::set_fy(NodeNum node_num, double value, SubmodelId submodel) {
    return resolve_set_sparse_attr(fy_vector, NodeQuantity::POSITION, value,
                                   "Set", node_num, submodel);
}

double* Nodes::get_fy_value_ref(NodeNum node_num) {
    return resolve_get_sparse_attr_ref(fy_vector, "Get", node_num);
}

double* Nodes::get_fy_value_ref(NodeNum node_num, SubmodelId submodel) {
    return resolve_get_sparse_attr_ref(fy_vector, "Get", node_num, submodel);
}

double Nodes::get_fz(NodeNum node_num) {
    return resolve_get_sparse_attr(fz_vector, "Get", node_num);
}

double Nodes::get_fz(NodeNum node_num, SubmodelId submodel) {
    return resolve_get_sparse_attr(fz_vector, "Get", node_num, submodel);
}

bool Nodes::set_fz(NodeNum node_num, double value) {
    return resolve_set_sparse_attr(fz_vector, NodeQuantity::POSITION, value,
                                   "Set", node_num);
}

bool Nodes::set_fz(NodeNum node_num, double value, SubmodelId submodel) {
    return resolve_set_sparse_attr(fz_vector, NodeQuantity::POSITION, value,
                                   "Set", node_num, submodel);
}

double* Nodes::get_fz_value_ref(NodeNum node_num) {
    return resolve_get_sparse_attr_ref(fz_vector, "Get", node_num);
}

double* Nodes::get_fz_value_ref(NodeNum node_num, SubmodelId submodel) {
    return resolve_get_sparse_attr_ref(fz_vector, "Get", node_num, submodel);
}

double Nodes::get_eps(NodeNum node_num) {
    return resolve_get_sparse_attr(eps_vector, "Get", node_num);
}

double Nodes::get_eps(NodeNum node_num, SubmodelId submodel) {
    return resolve_get_sparse_attr(eps_vector, "Get", node_num, submodel);
}

bool Nodes::set_eps(NodeNum node_num, double value) {
    return resolve_set_sparse_attr(eps_vector, NodeQuantity::EPS, value, "Set",
                                   node_num);
}

bool Nodes::set_eps(NodeNum node_num, double value, SubmodelId submodel) {
    return resolve_set_sparse_attr(eps_vector, NodeQuantity::EPS, value, "Set",
                                   node_num, submodel);
}

double* Nodes::get_eps_value_ref(NodeNum node_num) {
    return resolve_get_sparse_attr_ref(eps_vector, "Get", node_num);
}

double* Nodes::get_eps_value_ref(NodeNum node_num, SubmodelId submodel) {
    return resolve_get_sparse_attr_ref(eps_vector, "Get", node_num, submodel);
}

double Nodes::get_aph(NodeNum node_num) {
    return resolve_get_sparse_attr(aph_vector, "Get", node_num);
}

double Nodes::get_aph(NodeNum node_num, SubmodelId submodel) {
    return resolve_get_sparse_attr(aph_vector, "Get", node_num, submodel);
}

bool Nodes::set_aph(NodeNum node_num, double value) {
    return resolve_set_sparse_attr(aph_vector, NodeQuantity::APH, value, "Set",
                                   node_num);
}

bool Nodes::set_aph(NodeNum node_num, double value, SubmodelId submodel) {
    return resolve_set_sparse_attr(aph_vector, NodeQuantity::APH, value, "Set",
                                   node_num, submodel);
}

double* Nodes::get_aph_value_ref(NodeNum node_num) {
    return resolve_get_sparse_attr_ref(aph_vector, "Get", node_num);
}

double* Nodes::get_aph_value_ref(NodeNum node_num, SubmodelId submodel) {
    return resolve_get_sparse_attr_ref(aph_vector, "Get", node_num, submodel);
}

/////////////////////////////////////////////////////////////////////////

bool Nodes::set_type(NodeNum node_num, char type) {
    if (type != 'D' && type != 'B') {
        SPDLOG_LOGGER_WARN(pycanha::get_logger(),
                           "Invalid node type. It should be 'D' or 'B'.");
        return false;
    }
    // Like the other setters, true whenever the node exists: a node that
    // already has the type is left as it is.
    const char current_type = get_type(node_num);
    if (current_type == 0) {
        return false;
    }
    if (current_type != type) {
        static_cast<void>(
            set_types(std::span<const NodeNum>(&node_num, 1), type));
    }
    return true;
}

bool Nodes::set_type(NodeNum node_num, char type, SubmodelId submodel) {
    if (type != 'D' && type != 'B') {
        SPDLOG_LOGGER_WARN(pycanha::get_logger(),
                           "Invalid node type. It should be 'D' or 'B'.");
        return false;
    }
    Index index = 0;
    if (!find_node_index(node_num, submodel, index, "Set")) {
        return false;
    }
    const bool is_diffusive = index < to_idx(_diff_node_keys.size());
    if (is_diffusive == (type == 'B')) {
        std::vector<std::uint8_t> moving(T_vector.size(), 0U);
        moving[to_sizet(index)] = 1U;
        static_cast<void>(apply_retype(moving, type));
    }
    return true;
}

char Nodes::get_type(NodeNum node_num) {
    return get_type(node_num, ROOT_SUBMODEL);
}

char Nodes::get_type(NodeNum node_num, SubmodelId submodel) {
    Index index = 0;
    if (!find_node_index(node_num, submodel, index, "Get")) {
        return static_cast<char>(0);
    }
    return index < to_idx(_diff_node_keys.size()) ? 'D' : 'B';
}

namespace {

// Largest node-number span the flat table is used for, as a function of the
// node count: beyond it the table would be mostly holes and the unordered_map
// is the smaller of the two.
[[nodiscard]] Index dense_map_limit(Index num_nodes) noexcept {
    return (4 * num_nodes) + 1024;
}

[[nodiscard]] std::size_t slot_of(SubmodelId submodel) noexcept {
    return std::size_t{std::to_underlying(submodel)};
}

// Calls visit(submodel, first, last) for each run [first, last) of the keys
// of one submodel in a sorted key block: ROOT first, then by id.
template <typename Visit>
void for_each_run(const std::vector<NodeKey>& keys, const Visit& visit) {
    if (!keys.empty() && !node_key::in_submodel(keys.back())) {
        visit(ROOT_SUBMODEL, std::size_t{0}, keys.size());
        return;
    }
    std::size_t first = 0;
    while (first < keys.size()) {
        const SubmodelId submodel = node_key::submodel(keys[first]);
        const auto end =
            std::lower_bound(keys.begin() + to_idx(first), keys.end(),
                             node_key::range(submodel).second);
        const auto last = to_sizet(std::distance(keys.begin(), end));
        visit(submodel, first, last);
        first = last;
    }
}

// The numbers of one submodel's nodes: their range and count.
struct NumberBounds {
    NodeNum lowest = std::numeric_limits<NodeNum>::max();
    NodeNum highest = std::numeric_limits<NodeNum>::min();
    Index count = 0;
};

// The rejection of a bulk call whose submodel array does not match its
// node array, logged once.
BulkReport submodel_length_mismatch(const char* function, std::size_t submodels,
                                    std::size_t node_nums) {
    BulkReport report = BulkReport::reject_all(
        node_nums, std::to_string(submodels) + " submodels for " +
                       std::to_string(node_nums) + " node numbers");
    SPDLOG_LOGGER_WARN(pycanha::get_logger(), "{}: {}", function,
                       report.first_rejections.front());
    return report;
}

}  // namespace

void Nodes::create_node_num_map() const {
    const Index node_count =
        to_idx(_diff_node_keys.size()) + to_idx(_bound_node_keys.size());
    const Index limit = dense_map_limit(node_count);
    _submodel_tables.resize(_submodels.id_bound());

    // Each run of one submodel is sorted, so its ends bound its numbers.
    std::vector<NumberBounds> bounds(_submodel_tables.size());
    for (const auto* keys : {&_diff_node_keys, &_bound_node_keys}) {
        for_each_run(*keys, [&](SubmodelId submodel, std::size_t first,
                                std::size_t last) {
            NumberBounds& entry = bounds[slot_of(submodel)];
            entry.lowest =
                std::min(entry.lowest, node_key::number((*keys)[first]));
            entry.highest =
                std::max(entry.highest, node_key::number((*keys)[last - 1]));
            entry.count += to_idx(last - first);
        });
    }
    _root_table.reset(bounds.front().lowest, bounds.front().highest,
                      bounds.front().count, limit);
    for (std::size_t slot = 1; slot < bounds.size(); ++slot) {
        _submodel_tables[slot].reset(bounds[slot].lowest, bounds[slot].highest,
                                     bounds[slot].count, limit);
    }

    Index block_start = 0;
    for (const auto* keys : {&_diff_node_keys, &_bound_node_keys}) {
        for_each_run(*keys, [&](SubmodelId submodel, std::size_t first,
                                std::size_t last) {
            const std::span<const NodeKey> run =
                std::span<const NodeKey>(*keys).subspan(first, last - first);
            const Index first_index = block_start + to_idx(first);
            if (submodel == ROOT_SUBMODEL) {
                _root_table.fill(run, 0, first_index);
                return;
            }
            // key - offset is the node number throughout the run.
            _submodel_tables[slot_of(submodel)].fill(
                run, node_key::range(submodel).first + node_key::number_bias,
                first_index);
        });
        block_start += to_idx(keys->size());
    }

    _mapped_version = _structure_version;
}

bool Nodes::store_key_index(NodeKey key, Index index) const {
    const Index limit = dense_map_limit(to_idx(_diff_node_keys.size()) +
                                        to_idx(_bound_node_keys.size()));
    if (!node_key::in_submodel(key)) {
        return _root_table.store(key, index, limit);
    }
    const std::size_t slot = slot_of(node_key::submodel(key));
    if (slot >= _submodel_tables.size()) {
        return false;
    }
    return _submodel_tables[slot].store(node_key::number(key), index, limit);
}

bool Nodes::shift_boundary_node_indices(Index shift) const {
    return std::ranges::all_of(_bound_node_keys, [this, shift](NodeKey key) {
        const std::optional<Index> index = lookup_key(key);
        return index.has_value() && store_key_index(key, *index + shift);
    });
}

void Nodes::update_map_after_append(char type, std::span<const NodeKey> keys,
                                    bool map_was_valid) {
    // The structure changed either way; the map follows in place only when
    // it was valid and the new numbers fit it, and is rebuilt on the next
    // lookup otherwise.
    ++_structure_version;
    if (!map_was_valid) {
        return;
    }

    const auto count = to_idx(keys.size());
    const Index diff_count = to_idx(_diff_node_keys.size());
    const Index first_index =
        type == 'D' ? diff_count - count
                    : diff_count + to_idx(_bound_node_keys.size()) - count;

    // A diffusive append moves the whole boundary block down by `count`.
    const bool updated =
        (type != 'D' || shift_boundary_node_indices(count)) &&
        std::ranges::all_of(std::views::iota(Index{0}, count),
                            [&](Index position) {
                                return store_key_index(keys[to_sizet(position)],
                                                       first_index + position);
                            });
    if (updated) {
        _mapped_version = _structure_version;
    }
}

bool Nodes::has_node_key(NodeKey key) const {
    return std::ranges::binary_search(_diff_node_keys, key) ||
           std::ranges::binary_search(_bound_node_keys, key);
}

NodeKey Nodes::key_at(Index idx) const {
    const auto diff_size = to_idx(_diff_node_keys.size());
    return idx < diff_size ? _diff_node_keys[to_sizet(idx)]
                           : _bound_node_keys[to_sizet(idx - diff_size)];
}

std::string Nodes::key_label(NodeKey key) const {
    if (!node_key::in_submodel(key)) {
        return std::to_string(key);
    }
    return _submodels.name(node_key::submodel(key)) + ":" +
           std::to_string(node_key::number(key));
}

std::uint64_t Nodes::structure_version() const noexcept {
    return _structure_version;
}

std::optional<Index> Nodes::get_idx_from_node_num(NodeNum node_num) const {
    Index index = 0;
    if (!find_node_index(node_num, index, "Index")) {
        return std::nullopt;
    }
    return index;
}

std::optional<Index> Nodes::get_idx_from_node_num(NodeNum node_num,
                                                  SubmodelId submodel) const {
    Index index = 0;
    if (!find_node_index(node_num, submodel, index, "Index")) {
        return std::nullopt;
    }
    return index;
}

std::optional<NodeNum> Nodes::get_node_num_from_idx(Index idx) const {
    if (idx < 0 || idx >= num_nodes()) {
        SPDLOG_LOGGER_WARN(pycanha::get_logger(),
                           "No node has the internal index {}", idx);
        return std::nullopt;
    }
    const NodeKey key = key_at(idx);
    if (node_key::in_submodel(key)) {
        throw std::logic_error("The node at internal index " +
                               std::to_string(idx) + " is " + key_label(key) +
                               ", in a submodel: use get_node_num_sm_from_idx");
    }
    return key;
}

std::optional<std::pair<NodeNum, SubmodelId>> Nodes::get_node_num_sm_from_idx(
    Index idx) const {
    if (idx < 0 || idx >= num_nodes()) {
        SPDLOG_LOGGER_WARN(pycanha::get_logger(),
                           "No node has the internal index {}", idx);
        return std::nullopt;
    }
    const NodeKey key = key_at(idx);
    return std::pair{node_key::number(key), node_key::submodel(key)};
}

std::string Nodes::node_label_from_idx(Index idx) const {
    if (idx < 0 || idx >= num_nodes()) {
        return {};
    }
    return key_label(key_at(idx));
}

std::string Nodes::node_label(NodeNum node_num, SubmodelId submodel) const {
    if (submodel == ROOT_SUBMODEL) {
        return std::to_string(node_num);
    }
    const std::string name =
        _submodels.contains(submodel)
            ? _submodels.name(submodel)
            : "#" + std::to_string(std::to_underlying(submodel));
    return name + ":" + std::to_string(node_num);
}

bool Nodes::is_node(NodeNum node_num) const {
    Index index = 0;
    return find_node_index(node_num, index, nullptr);
}

bool Nodes::is_node(NodeNum node_num, SubmodelId submodel) const {
    Index index = 0;
    return find_node_index(node_num, submodel, index, nullptr);
}

Node Nodes::get_node_from_node_num(NodeNum node_num) {
    if (is_node(node_num)) {
        return {node_num, _self_pointer};
    } else {
        return Node(NodeNum{-1});
    }
}

Node Nodes::get_node_from_node_num(NodeNum node_num, SubmodelId submodel) {
    if (is_node(node_num, submodel)) {
        return {node_num, _self_pointer, submodel};
    }
    return Node(NodeNum{-1});
}

Node Nodes::get_node_from_idx(Index idx) {
    const auto node = get_node_num_sm_from_idx(idx);
    if (!node.has_value()) {
        return Node(NodeNum{-1});
    }
    return {node->first, _self_pointer, node->second};
}

void Nodes::insert_displace(Eigen::SparseVector<double>& sparse, Index index,
                            double value) {
    // In place: only the entries at or after `index` move, so appending at
    // the end costs O(1) amortised (the storage grows geometrically).
    const Index stored = sparse.nonZeros();
    const bool store_value = std::abs(value) > ZERO_THR_ATTR;
    const Index gap = store_value ? 1 : 0;
    sparse.conservativeResize(sparse.size() + 1);
    sparse.data().resize(stored + gap, 1.0);

    const std::span<int> indices(sparse.innerIndexPtr(),
                                 to_sizet(stored + gap));
    const std::span<double> values(sparse.valuePtr(), to_sizet(stored + gap));
    Index position = stored;
    while (position > 0 && indices[to_sizet(position - 1)] >= index) {
        indices[to_sizet(position - 1 + gap)] =
            indices[to_sizet(position - 1)] + 1;
        values[to_sizet(position - 1 + gap)] = values[to_sizet(position - 1)];
        --position;
    }
    if (store_value) {
        indices[to_sizet(position)] = static_cast<int>(index);
        values[to_sizet(position)] = value;
    }
}

namespace {

// Inserts one node's value into a load that holds `old_size` values when
// dense. An empty load stays empty for a zero value.
void insert_load(std::vector<double>& load, std::size_t old_size, Index index,
                 double value) {
    if (load.empty()) {
        if (value == 0.0) {
            return;
        }
        load.assign(old_size, 0.0);
    }
    load.insert(load.begin() + index, value);
}

}  // namespace

namespace {

// Drops the entries of a sparse attribute whose index maps to -1 and moves
// the others to their new index, in place; the order is kept. `nodes_left` is
// the size afterwards.
template <typename NewIndex>
void drop_entries(Eigen::SparseVector<double>& sparse, NewIndex new_index,
                  Index nodes_left) {
    using StorageIndex = Eigen::SparseVector<double>::StorageIndex;
    auto& data = sparse.data();
    const Index stored = sparse.nonZeros();
    Index kept = 0;
    for (Index entry = 0; entry < stored; ++entry) {
        const Index target = new_index(Index{data.index(entry)});
        if (target < 0) {
            continue;
        }
        data.index(kept) = static_cast<StorageIndex>(target);
        if (kept != entry) {
            data.value(kept) = data.value(entry);
        }
        ++kept;
    }
    data.resize(kept);
    sparse.conservativeResize(nodes_left);
}

// Old -> new position in a block of `size` nodes after removing
// [first, last); -1 for a removed node.
[[nodiscard]] std::vector<Index> block_after_removal(Index size, Index first,
                                                     Index last) {
    std::vector<Index> old_to_new(to_sizet(size));
    for (Index old_index = 0; old_index < size; ++old_index) {
        Index new_index = old_index;
        if (old_index >= last) {
            new_index = old_index - (last - first);
        } else if (old_index >= first) {
            new_index = -1;
        }
        old_to_new[to_sizet(old_index)] = new_index;
    }
    return old_to_new;
}

}  // namespace

void Nodes::remove_ranges(Index diff_first, Index diff_last, Index bound_first,
                          Index bound_last) {
    const Index diff_count = to_idx(_diff_node_keys.size());
    const Index bound_count = to_idx(_bound_node_keys.size());
    const Index diff_removed = diff_last - diff_first;
    const Index bound_removed = bound_last - bound_first;
    if (diff_removed + bound_removed == 0) {
        return;
    }

    // The boundary range first, so the diffusive one stays where it is.
    const std::array<std::pair<Index, Index>, 2> ranges{
        {{diff_count + bound_first, diff_count + bound_last},
         {diff_first, diff_last}}};
    const auto erase_ranges = [&ranges](auto& values) {
        for (const auto& [first, last] : ranges) {
            values.erase(values.begin() + first, values.begin() + last);
        }
    };
    erase_ranges(T_vector);
    erase_ranges(C_vector);
    for (auto* load : loads()) {
        if (!load->empty()) {
            erase_ranges(*load);
        }
    }
    _sources.for_each(erase_ranges);

    const auto new_index = [&](Index old_index) -> Index {
        if (old_index < diff_first) {
            return old_index;
        }
        if (old_index < diff_last) {
            return -1;
        }
        if (old_index < diff_count + bound_first) {
            return old_index - diff_removed;
        }
        if (old_index < diff_count + bound_last) {
            return -1;
        }
        return old_index - diff_removed - bound_removed;
    };
    const Index nodes_left =
        diff_count + bound_count - diff_removed - bound_removed;
    for (auto* sparse : {&a_vector, &fx_vector, &fy_vector, &fz_vector,
                         &eps_vector, &aph_vector}) {
        drop_entries(*sparse, new_index, nodes_left);
    }

    _diff_node_keys.erase(_diff_node_keys.begin() + diff_first,
                          _diff_node_keys.begin() + diff_last);
    _bound_node_keys.erase(_bound_node_keys.begin() + bound_first,
                           _bound_node_keys.begin() + bound_last);
    ++_structure_version;

    // Every coupling container drops the rows and columns of the removed
    // nodes and moves the later nodes of the same block up, both blocks at
    // once: remapping one block after the other would size the second one
    // to its new count before its nodes are moved.
    if (_first_observer != nullptr) {
        const std::vector<Index> diff_map =
            diff_removed > 0
                ? block_after_removal(diff_count, diff_first, diff_last)
                : std::vector<Index>{};
        const std::vector<Index> bound_map =
            bound_removed > 0
                ? block_after_removal(bound_count, bound_first, bound_last)
                : std::vector<Index>{};
        for (Couplings* observer = _first_observer; observer != nullptr;
             observer = observer->_next_observer) {
            observer->remap_both_blocks(diff_map, bound_map);
        }
    }
}

namespace {

// Where every node goes when the marked ones are removed: its new internal
// index (-1 for a removed one), and how many nodes stay below each index.
struct MarkedRemoval {
    std::vector<Index> new_index;
    std::vector<Index> kept_before;

    [[nodiscard]] Index kept() const { return kept_before.back(); }
};

[[nodiscard]] MarkedRemoval marked_removal(
    std::span<const std::uint8_t> removing) {
    MarkedRemoval removal{
        .new_index = std::vector<Index>(removing.size()),
        .kept_before = std::vector<Index>(removing.size() + 1U)};
    Index kept = 0;
    for (std::size_t node = 0; node < removing.size(); ++node) {
        removal.kept_before[node] = kept;
        removal.new_index[node] = removing[node] != 0U ? Index{-1} : kept++;
    }
    removal.kept_before.back() = kept;
    return removal;
}

// Keeps the entries of `values` whose mark in `removing` is not set, in
// order.
template <typename Values>
void keep_unmarked(Values& values, std::span<const std::uint8_t> removing) {
    std::size_t write = 0;
    for (std::size_t node = 0; node < removing.size(); ++node) {
        if (removing[node] == 0U) {
            values[write] = values[node];
            ++write;
        }
    }
    values.resize(write);
}

// The new position in its block of each of the `count` nodes from internal
// index `first`, -1 for a removed one; empty when the block loses none.
[[nodiscard]] std::vector<Index> block_map(const MarkedRemoval& removal,
                                           std::size_t first,
                                           std::size_t count) {
    const Index new_first = removal.kept_before[first];
    if (std::cmp_equal(removal.kept_before[first + count] - new_first, count)) {
        return {};
    }
    std::vector<Index> map(count);
    std::ranges::transform(
        std::span<const Index>(removal.new_index).subspan(first, count),
        map.begin(), [new_first](Index index) {
            return index < 0 ? index : index - new_first;
        });
    return map;
}

}  // namespace

void Nodes::remove_marked(std::span<const std::uint8_t> removing) {
    const MarkedRemoval removal = marked_removal(removing);
    if (std::cmp_equal(removal.kept(), removing.size())) {
        return;
    }

    keep_unmarked(T_vector, removing);
    keep_unmarked(C_vector, removing);
    for (auto* load : loads()) {
        if (!load->empty()) {
            keep_unmarked(*load, removing);
        }
    }
    _sources.for_each(
        [removing](auto& made_by) { keep_unmarked(made_by, removing); });
    const auto new_index_of = [&removal](Index old_index) {
        return removal.new_index[to_sizet(old_index)];
    };
    for (auto* sparse : {&a_vector, &fx_vector, &fy_vector, &fz_vector,
                         &eps_vector, &aph_vector}) {
        drop_entries(*sparse, new_index_of, removal.kept());
    }

    const std::size_t diff_count = _diff_node_keys.size();
    const std::vector<Index> diff_map = block_map(removal, 0U, diff_count);
    const std::vector<Index> bound_map =
        block_map(removal, diff_count, removing.size() - diff_count);
    keep_unmarked(_diff_node_keys, removing.first(diff_count));
    keep_unmarked(_bound_node_keys, removing.subspan(diff_count));
    ++_structure_version;

    for (Couplings* observer = _first_observer; observer != nullptr;
         observer = observer->_next_observer) {
        observer->remap_both_blocks(diff_map, bound_map);
    }
}

void Nodes::remove_node(NodeNum node_num) {
    remove_node(node_num, ROOT_SUBMODEL);
}

void Nodes::remove_node(NodeNum node_num, SubmodelId submodel) {
    Index index = 0;
    if (!find_node_index(node_num, submodel, index, "Remove")) {
        return;
    }
    const Index diff_count = to_idx(_diff_node_keys.size());
    if (index < diff_count) {
        remove_ranges(index, index + 1, 0, 0);
    } else {
        remove_ranges(0, 0, index - diff_count, index - diff_count + 1);
    }
}

SubmodelId Nodes::add_submodel(std::string_view name) {
    const SubmodelId submodel = _submodels.add(name);
    _submodel_tables.resize(_submodels.id_bound());
    SPDLOG_LOGGER_DEBUG(pycanha::get_logger(), "Submodel '{}' added, id {}",
                        _submodels.name(submodel),
                        std::to_underlying(submodel));
    return submodel;
}

void Nodes::rename_submodel(SubmodelId submodel, std::string_view name) {
    _submodels.rename(submodel, name);
}

void Nodes::remove_submodel(SubmodelId submodel) {
    if (submodel == ROOT_SUBMODEL) {
        throw std::invalid_argument("The root submodel cannot be removed");
    }
    const std::string name = _submodels.name(submodel);  // throws if unknown
    const auto [first_key, last_key] = node_key::range(submodel);
    const auto run = [first_key, last_key](const std::vector<NodeKey>& keys) {
        const auto first = std::ranges::lower_bound(keys, first_key);
        const auto last = std::lower_bound(first, keys.end(), last_key);
        return std::pair{to_idx(std::distance(keys.begin(), first)),
                         to_idx(std::distance(keys.begin(), last))};
    };
    const auto [diff_first, diff_last] = run(_diff_node_keys);
    const auto [bound_first, bound_last] = run(_bound_node_keys);
    remove_ranges(diff_first, diff_last, bound_first, bound_last);
    _submodels.remove(submodel);
    _submodel_tables[slot_of(submodel)] = NumberTable{};
    SPDLOG_LOGGER_INFO(pycanha::get_logger(),
                       "Submodel '{}' removed with its {} nodes", name,
                       diff_last - diff_first + bound_last - bound_first);
}

std::optional<SubmodelId> Nodes::submodel_id(std::string_view name) const {
    return _submodels.find(name);
}

const std::string& Nodes::submodel_name(SubmodelId submodel) const {
    return _submodels.name(submodel);
}

std::vector<SubmodelId> Nodes::submodel_ids() const { return _submodels.ids(); }

const SubmodelRegistry& Nodes::submodels() const noexcept { return _submodels; }

bool Nodes::has_submodel_nodes() const noexcept {
    return (!_diff_node_keys.empty() &&
            node_key::in_submodel(_diff_node_keys.back())) ||
           (!_bound_node_keys.empty() &&
            node_key::in_submodel(_bound_node_keys.back()));
}

namespace {

// A node added on its own is the user's, and so is every value it gives. A
// Node holds every attribute, so a zero cannot be told from one left unset:
// a zero is nobody's.
[[nodiscard]] NodeMakers makers_of(Node& node) {
    const auto given = [](double value) {
        return value != 0.0 ? Origin::user : Origin::none;
    };
    const bool position =
        node.get_fx() != 0.0 || node.get_fy() != 0.0 || node.get_fz() != 0.0;
    return {.node = Origin::user,
            .values = {given(node.get_T()), given(node.get_C()),
                       given(node.get_qs()), given(node.get_qa()),
                       given(node.get_qe()), given(node.get_qi()),
                       given(node.get_qr()), given(node.get_a()),
                       position ? Origin::user : Origin::none,
                       given(node.get_eps()), given(node.get_aph())}};
}

// The nodes of a batch are its source's, and so is every value of a column
// the batch gives; the values of an empty column are nobody's.
[[nodiscard]] NodeMakers makers_of(const NodeBatch& batch) {
    const Origin source = batch.source;
    const auto given = [source](std::span<const double> column) {
        return column.empty() ? Origin::none : source;
    };
    const bool position =
        !batch.fx.empty() || !batch.fy.empty() || !batch.fz.empty();
    return {.node = source,
            .values = {given(batch.temperature), given(batch.capacity),
                       given(batch.qs), given(batch.qa), given(batch.qe),
                       given(batch.qi), given(batch.qr), given(batch.a),
                       position ? source : Origin::none, given(batch.eps),
                       given(batch.aph)}};
}

}  // namespace

void Nodes::add_node_insert_idx(Node& node, Index insert_idx, NodeKey key) {
    // Info obtained from "node"
    const char type = node.get_type();

    const bool map_was_valid = is_mapped();
    const Index diff_count = to_idx(_diff_node_keys.size());
    const Index local_index =
        type == 'D' ? insert_idx : insert_idx - diff_count;
    const Index old_block_size =
        type == 'D' ? diff_count : to_idx(_bound_node_keys.size());

    if (type == 'D') {
        _diff_node_keys.insert(_diff_node_keys.begin() + insert_idx, key);
    } else if (type == 'B') {
        _bound_node_keys.insert(
            _bound_node_keys.begin() + (insert_idx - diff_count), key);
    } else {
        SPDLOG_LOGGER_ERROR(pycanha::get_logger(), "Wrong node type.");
        return;
    }

    // Fill the containers with the node properties
    auto it_t = T_vector.begin() + insert_idx;
    T_vector.insert(it_t, node.get_T());
    auto it_c = C_vector.begin() + insert_idx;
    C_vector.insert(it_c, node.get_C());

    const std::size_t old_size = C_vector.size() - 1U;
    insert_load(qs_vector, old_size, insert_idx, node.get_qs());
    insert_load(qa_vector, old_size, insert_idx, node.get_qa());
    insert_load(qe_vector, old_size, insert_idx, node.get_qe());
    insert_load(qi_vector, old_size, insert_idx, node.get_qi());
    insert_load(qr_vector, old_size, insert_idx, node.get_qr());
    insert_displace(a_vector, insert_idx, node.get_a());
    insert_displace(fx_vector, insert_idx, node.get_fx());
    insert_displace(fy_vector, insert_idx, node.get_fy());
    insert_displace(fz_vector, insert_idx, node.get_fz());
    insert_displace(eps_vector, insert_idx, node.get_eps());
    insert_displace(aph_vector, insert_idx, node.get_aph());
    _sources.for_each_with(
        makers_of(node), [insert_idx](auto& made_by, auto maker) {
            made_by.insert(made_by.begin() + insert_idx, maker);
        });

    // The node instance now points to this TNs instance
    node.set_thermal_nodes_parent(_self_pointer);
    node._submodel = node_key::submodel(key);

    if (local_index == old_block_size) {
        // Appended at the end of its block: no stored index moves, so the
        // coupling containers only grow, lazily, and the map follows in place.
        update_map_after_append(type, std::span<const NodeKey>(&key, 1U),
                                map_was_valid);
    } else {
        ++_structure_version;
        notify_single_insertion(type, local_index, old_block_size);
    }
}

bool Nodes::is_mapped() const { return _mapped_version == _structure_version; }

std::vector<NodeNum> Nodes::node_numbers() const {
    if (has_submodel_nodes()) {
        throw std::logic_error(
            "The model has nodes in submodels, which their numbers alone do "
            "not identify: use node_numbers_sm");
    }
    std::vector<NodeNum> numbers;
    numbers.reserve(_diff_node_keys.size() + _bound_node_keys.size());
    numbers.insert(numbers.end(), _diff_node_keys.begin(),
                   _diff_node_keys.end());
    numbers.insert(numbers.end(), _bound_node_keys.begin(),
                   _bound_node_keys.end());
    return numbers;
}

std::vector<NodeKey> Nodes::node_keys() const {
    std::vector<NodeKey> keys;
    keys.reserve(_diff_node_keys.size() + _bound_node_keys.size());
    keys.insert(keys.end(), _diff_node_keys.begin(), _diff_node_keys.end());
    keys.insert(keys.end(), _bound_node_keys.begin(), _bound_node_keys.end());
    return keys;
}

std::pair<std::vector<NodeNum>, std::vector<SubmodelId>>
Nodes::node_numbers_sm() const {
    std::pair<std::vector<NodeNum>, std::vector<SubmodelId>> result;
    auto& [numbers, ids] = result;
    const std::size_t count = _diff_node_keys.size() + _bound_node_keys.size();
    numbers.reserve(count);
    ids.reserve(count);
    for (const auto* keys : {&_diff_node_keys, &_bound_node_keys}) {
        for (const NodeKey key : *keys) {
            numbers.push_back(node_key::number(key));
            ids.push_back(node_key::submodel(key));
        }
    }
    return result;
}

void Nodes::reserve(Index num_nodes) {
    const auto size = to_sizet(std::max(num_nodes, Index{0}));
    // Growing a vector moves its values, so value pointers taken before (by
    // compiled formulas, by an initialized solver) would dangle: count it as
    // a structure change.
    const auto grows = [size](const std::vector<double>& values) {
        return !values.empty() && size > values.capacity();
    };
    const bool moves =
        grows(T_vector) || grows(C_vector) ||
        std::ranges::any_of(loads(), [&grows](const std::vector<double>* load) {
            return grows(*load);
        });
    if (moves) {
        ++_structure_version;
    }
    T_vector.reserve(size);
    C_vector.reserve(size);
    for (auto* load : loads()) {
        if (!load->empty()) {
            load->reserve(size);
        }
    }
    _sources.for_each([size](auto& made_by) { made_by.reserve(size); });
    _diff_node_keys.reserve(size);
}

// ---------------------------------------------------------------------------
// Observers
// ---------------------------------------------------------------------------

void Nodes::add_observer(Couplings* couplings) noexcept {
    couplings->_previous_observer = nullptr;
    couplings->_next_observer = _first_observer;
    if (_first_observer != nullptr) {
        _first_observer->_previous_observer = couplings;
    }
    _first_observer = couplings;
}

void Nodes::remove_observer(Couplings* couplings) noexcept {
    if (couplings->_previous_observer != nullptr) {
        couplings->_previous_observer->_next_observer =
            couplings->_next_observer;
    } else if (_first_observer == couplings) {
        _first_observer = couplings->_next_observer;
    }
    if (couplings->_next_observer != nullptr) {
        couplings->_next_observer->_previous_observer =
            couplings->_previous_observer;
    }
    couplings->_previous_observer = nullptr;
    couplings->_next_observer = nullptr;
}

void Nodes::notify_block_remap(char type, std::span<const Index> old_to_new) {
    for (Couplings* observer = _first_observer; observer != nullptr;
         observer = observer->_next_observer) {
        observer->remap_nodes(type, old_to_new);
    }
}

void Nodes::notify_single_insertion(char type, Index local_index,
                                    Index old_block_size) {
    if (_first_observer == nullptr) {
        return;
    }
    std::vector<Index> old_to_new(to_sizet(old_block_size));
    for (Index old_index = 0; old_index < old_block_size; ++old_index) {
        old_to_new[to_sizet(old_index)] =
            old_index < local_index ? old_index : old_index + 1;
    }
    notify_block_remap(type, old_to_new);
}

// ---------------------------------------------------------------------------
// Type changes
// ---------------------------------------------------------------------------

namespace {

// The internal order after some nodes change type: each block is the nodes
// that stay in it merged, by increasing key, with the ones moving into it;
// the diffusive block first. `keys` is the old internal order and `moving`
// marks the nodes that change block. Returns the old internal index of every
// new position.
[[nodiscard]] std::vector<Index> retyped_order(
    std::span<const NodeKey> keys, Index diff_count,
    std::span<const std::uint8_t> moving) {
    const auto num_nodes = to_idx(keys.size());
    std::vector<Index> new_to_old;
    new_to_old.reserve(keys.size());
    // Moves a cursor to the next node of [cursor, end) whose mark is `wanted`.
    const auto advance = [&moving](Index& cursor, Index end,
                                   std::uint8_t wanted) {
        while (cursor < end && moving[to_sizet(cursor)] != wanted) {
            ++cursor;
        }
    };
    for (const bool diffusive : {true, false}) {
        Index stay = diffusive ? 0 : diff_count;
        const Index stay_end = diffusive ? diff_count : num_nodes;
        Index come = diffusive ? diff_count : 0;
        const Index come_end = diffusive ? num_nodes : diff_count;
        advance(stay, stay_end, 0U);
        advance(come, come_end, 1U);
        while (stay < stay_end || come < come_end) {
            const bool take_stay =
                come >= come_end ||
                (stay < stay_end &&
                 keys[to_sizet(stay)] < keys[to_sizet(come)]);
            if (take_stay) {
                new_to_old.push_back(stay++);
                advance(stay, stay_end, 0U);
            } else {
                new_to_old.push_back(come++);
                advance(come, come_end, 1U);
            }
        }
    }
    return new_to_old;
}

template <typename Value>
void reorder_dense(std::vector<Value>& values,
                   std::span<const Index> new_to_old) {
    std::vector<Value> reordered(new_to_old.size());
    // A span, not the vector: a byte store may alias the vector, and each
    // read would load its data again.
    const std::span<const Value> from(values);
    std::ranges::transform(
        new_to_old, reordered.begin(),
        [from](Index old_index) { return from[to_sizet(old_index)]; });
    values.swap(reordered);
}

// A piece of a new order where consecutive old positions stay together:
// new positions [to, to + count) take the old ones [from, from + count).
struct Run {
    std::size_t to;
    std::size_t from;
    std::size_t count;
};

// The pieces of `new_to_old`, in new order. The current piece stays in
// locals: growing it in the vector would make each step wait for the last.
[[nodiscard]] std::vector<Run> runs_of(std::span<const Index> new_to_old) {
    std::vector<Run> runs;
    if (new_to_old.empty()) {
        return runs;
    }
    Run current{.to = 0U, .from = to_sizet(new_to_old.front()), .count = 1U};
    for (std::size_t to = 1; to < new_to_old.size(); ++to) {
        const auto from = to_sizet(new_to_old[to]);
        if (from == current.from + current.count) {
            ++current.count;
        } else {
            runs.push_back(current);
            current = {.to = to, .from = from, .count = 1U};
        }
    }
    runs.push_back(current);
    return runs;
}

// reorder_dense by copying runs, into `scratch`, which then swaps with
// `values`: vectors of one size reuse one another's storage instead of
// allocating new storage each.
template <typename Value>
void reorder_runs(std::vector<Value>& values, std::vector<Value>& scratch,
                  std::span<const Run> runs) {
    scratch.resize(values.size());
    for (const Run& run : runs) {
        std::copy_n(values.begin() + to_idx(run.from), run.count,
                    scratch.begin() + to_idx(run.to));
    }
    values.swap(scratch);
}

// A sparse attribute in the new order: where every old index keeps its value,
// then one pass over the new positions, so the cost is linear.
void reorder_sparse(Eigen::SparseVector<double>& sparse,
                    std::span<const Index> new_to_old) {
    if (sparse.nonZeros() == 0) {
        return;
    }
    std::vector<Index> stored_at(new_to_old.size(), -1);
    for (Index entry = 0; entry < sparse.nonZeros(); ++entry) {
        stored_at[to_sizet(sparse.data().index(entry))] = entry;
    }
    Eigen::SparseVector<double> reordered(sparse.size());
    reordered.reserve(sparse.nonZeros());
    for (Index new_index = 0; new_index < to_idx(new_to_old.size());
         ++new_index) {
        const Index entry =
            stored_at[to_sizet(new_to_old[to_sizet(new_index)])];
        if (entry >= 0) {
            reordered.insertBack(new_index) = sparse.data().value(entry);
        }
    }
    sparse.swap(reordered);
}

}  // namespace

std::vector<std::uint8_t> Nodes::retype_marks(
    std::span<const NodeNum> node_nums, const SubmodelColumn& submodels,
    char type, BulkReport& report) const {
    const Index diff_count = to_idx(_diff_node_keys.size());
    std::vector<std::uint8_t> moving(
        _diff_node_keys.size() + _bound_node_keys.size(), 0U);
    for (std::size_t entry = 0; entry < node_nums.size(); ++entry) {
        const NodeNum node_num = node_nums[entry];
        const SubmodelId submodel = submodels[entry];
        Index index = 0;
        if (!find_node_index(node_num, submodel, index, nullptr)) {
            report.reject("node " + node_label(node_num, submodel) +
                          " does not exist");
            continue;
        }
        ++report.accepted;
        const bool is_diffusive = index < diff_count;
        if (is_diffusive == (type == 'B')) {
            moving[to_sizet(index)] = 1U;
        }
    }
    return moving;
}

void Nodes::reorder_sources(std::span<const Index> new_to_old) {
    // A retype keeps long runs of nodes together: copying the runs costs
    // little more than a copy. A renumbering may scatter every node.
    constexpr std::size_t min_mean_run = 16U;
    const std::vector<Run> runs = runs_of(new_to_old);
    if (runs.size() * min_mean_run > new_to_old.size()) {
        _sources.for_each([new_to_old](auto& made_by) {
            reorder_dense(made_by, new_to_old);
        });
        return;
    }
    std::vector<std::uint8_t> scratch;
    for (std::vector<std::uint8_t>* made_by : _sources.byte_vectors()) {
        reorder_runs(*made_by, scratch, runs);
    }
}

void Nodes::reorder_storage(std::span<const NodeKey> keys,
                            std::span<const Index> new_to_old,
                            Index diff_count) {
    _diff_node_keys.resize(to_sizet(diff_count));
    _bound_node_keys.resize(new_to_old.size() - to_sizet(diff_count));
    for (std::size_t new_index = 0; new_index < new_to_old.size();
         ++new_index) {
        const NodeKey key = keys[to_sizet(new_to_old[new_index])];
        if (std::cmp_less(new_index, diff_count)) {
            _diff_node_keys[new_index] = key;
        } else {
            _bound_node_keys[new_index - to_sizet(diff_count)] = key;
        }
    }

    reorder_dense(T_vector, new_to_old);
    reorder_dense(C_vector, new_to_old);
    for (auto* load : loads()) {
        if (!load->empty()) {
            reorder_dense(*load, new_to_old);
        }
    }
    reorder_sources(new_to_old);
    for (auto* sparse : {&a_vector, &fx_vector, &fy_vector, &fz_vector,
                         &eps_vector, &aph_vector}) {
        reorder_sparse(*sparse, new_to_old);
    }
}

BulkReport Nodes::set_types(std::span<const NodeNum> node_nums, char type) {
    return set_types_sm(node_nums, type, SubmodelColumn{});
}

BulkReport Nodes::set_types(std::span<const NodeNum> node_nums, char type,
                            SubmodelId submodel) {
    return set_types_sm(node_nums, type,
                        SubmodelColumn{.scalar = submodel, .array = {}});
}

BulkReport Nodes::set_types(std::span<const NodeNum> node_nums, char type,
                            std::span<const SubmodelId> submodels) {
    if (submodels.size() != node_nums.size()) {
        return submodel_length_mismatch("set_types", submodels.size(),
                                        node_nums.size());
    }
    return set_types_sm(
        node_nums, type,
        SubmodelColumn{.scalar = ROOT_SUBMODEL, .array = submodels});
}

BulkReport Nodes::set_types_sm(std::span<const NodeNum> node_nums, char type,
                               const SubmodelColumn& submodels) {
    BulkReport report;
    if (type != 'D' && type != 'B') {
        report.rejected = node_nums.size();
        report.first_rejections.emplace_back(std::string("wrong node type '") +
                                             type + "'");
        SPDLOG_LOGGER_WARN(pycanha::get_logger(),
                           "set_types: {} nodes rejected: {}", report.rejected,
                           report.first_rejections.front());
        return report;
    }
    const std::vector<std::uint8_t> moving =
        retype_marks(node_nums, submodels, type, report);
    if (report.rejected > 0) {
        SPDLOG_LOGGER_WARN(pycanha::get_logger(),
                           "set_types: {} of {} nodes rejected, e.g. {}",
                           report.rejected, node_nums.size(),
                           report.first_rejections.front());
    }
    const Index moved = apply_retype(moving, type);
    if (moved > 0) {
        SPDLOG_LOGGER_DEBUG(pycanha::get_logger(),
                            "set_types: {} nodes moved to type '{}'", moved,
                            type);
    }
    return report;
}

Index Nodes::apply_retype(std::span<const std::uint8_t> moving, char type) {
    const auto moved = to_idx(std::ranges::count(moving, std::uint8_t{1U}));
    if (moved == 0) {
        return 0;
    }

    const Index old_diff_count = to_idx(_diff_node_keys.size());
    const Index new_diff_count =
        type == 'D' ? old_diff_count + moved : old_diff_count - moved;
    std::vector<NodeKey> keys(_diff_node_keys);
    keys.insert(keys.end(), _bound_node_keys.begin(), _bound_node_keys.end());
    const std::vector<Index> new_to_old =
        retyped_order(keys, old_diff_count, moving);
    move_nodes(keys, new_to_old, new_diff_count);
    return moved;
}

void Nodes::move_nodes(std::span<const NodeKey> keys,
                       std::span<const Index> new_to_old, Index diff_count) {
    // Every coupling container is sized to the current nodes before they
    // move, so its matrices match the old order exactly.
    for (Couplings* observer = _first_observer; observer != nullptr;
         observer = observer->_next_observer) {
        observer->synchronize_structure();
    }
    const Index old_diff_count = to_idx(_diff_node_keys.size());
    reorder_storage(keys, new_to_old, diff_count);
    ++_structure_version;

    if (_first_observer != nullptr) {
        std::vector<Index> old_to_new(new_to_old.size());
        for (std::size_t new_index = 0; new_index < new_to_old.size();
             ++new_index) {
            old_to_new[to_sizet(new_to_old[new_index])] = to_idx(new_index);
        }
        for (Couplings* observer = _first_observer; observer != nullptr;
             observer = observer->_next_observer) {
            observer->reorder_nodes(old_to_new, old_diff_count);
        }
    }
}

void Nodes::assign_keys(std::span<const NodeKey> keys) {
    const auto diff_count = _diff_node_keys.size();
    const auto diffusive = keys.first(diff_count);
    const auto boundary = keys.subspan(diff_count);
    if (std::ranges::is_sorted(diffusive) && std::ranges::is_sorted(boundary)) {
        std::ranges::copy(diffusive, _diff_node_keys.begin());
        std::ranges::copy(boundary, _bound_node_keys.begin());
        ++_structure_version;
        return;
    }
    std::vector<Index> new_to_old(keys.size());
    std::ranges::iota(new_to_old, Index{0});
    const auto by_key = [keys](Index first, Index second) {
        return keys[to_sizet(first)] < keys[to_sizet(second)];
    };
    const std::span<Index> order(new_to_old);
    std::ranges::sort(order.first(diff_count), by_key);
    std::ranges::sort(order.subspan(diff_count), by_key);
    move_nodes(keys, new_to_old, to_idx(diff_count));
}

// ---------------------------------------------------------------------------
// Bulk insertion
// ---------------------------------------------------------------------------

namespace {

// Where the accepted entries of a batch go, in increasing number order.
// `batch_position(j)` is the batch index of the j-th accepted entry and
// `new_local(j)` its position in the node's block after the insertion;
// `old_to_new` maps every node already in the block to its new position, and
// is empty on an append, where nothing moves.
struct BatchPlacement {
    bool identity = true;  // accepted j is batch entry j
    std::vector<std::uint32_t> accepted;
    std::vector<Index> new_local_positions;  // empty on an append
    std::vector<Index> old_to_new;           // empty on an append
    Index count = 0;
    Index old_block_size = 0;
    Index block_start = 0;  // internal index of the block's first node
    Index num_nodes_before = 0;
    bool append = true;

    [[nodiscard]] std::size_t batch_position(Index j) const {
        return identity ? to_sizet(j) : accepted[to_sizet(j)];
    }
    [[nodiscard]] Index new_local(Index j) const {
        return append ? old_block_size + j : new_local_positions[to_sizet(j)];
    }
    [[nodiscard]] Index old_local_to_new(Index old_local) const {
        return append ? old_local : old_to_new[to_sizet(old_local)];
    }
    // Internal index, after the insertion, of a node at `old_index` before.
    [[nodiscard]] Index old_internal_to_new(Index old_index) const {
        if (old_index < block_start) {
            return old_index;
        }
        if (old_index < block_start + old_block_size) {
            return block_start + old_local_to_new(old_index - block_start);
        }
        return old_index + count;
    }
};

// Inserts the batch's values into a dense per-node vector; `value_of(j)` is
// the value of the j-th accepted entry.
template <typename Value, typename ValueOf>
void place_values(std::vector<Value>& storage, const BatchPlacement& placement,
                  const ValueOf& value_of) {
    const Index block_end = placement.block_start + placement.old_block_size;
    if (placement.append) {
        storage.insert(storage.begin() + block_end, to_sizet(placement.count),
                       Value{});
        for (Index j = 0; j < placement.count; ++j) {
            storage[to_sizet(block_end + j)] = value_of(j);
        }
        return;
    }
    const Index before = placement.num_nodes_before;
    storage.resize(to_sizet(before + placement.count));
    std::move_backward(storage.begin() + block_end, storage.begin() + before,
                       storage.end());
    // Locals rather than the vector and the placement: a byte store may
    // alias them, and the loops would read them again after every store.
    const std::span<Value> values(storage);
    const std::span<const Index> old_to_new(placement.old_to_new);
    const std::span<const Index> new_local(placement.new_local_positions);
    const auto start = to_sizet(placement.block_start);
    // Old entries only ever move towards the end, so walking them from the
    // last one down never overwrites one that has not moved yet.
    for (Index old_local = placement.old_block_size - 1; old_local >= 0;
         --old_local) {
        values[start + to_sizet(old_to_new[to_sizet(old_local)])] =
            values[start + to_sizet(old_local)];
    }
    for (Index j = 0; j < placement.count; ++j) {
        values[start + to_sizet(new_local[to_sizet(j)])] = value_of(j);
    }
}

// Inserts a batch's column into a dense per-node vector.
void place_dense(std::vector<double>& storage, const BatchPlacement& placement,
                 std::span<const double> column) {
    place_values(storage, placement, [&](Index j) {
        return column.empty() ? 0.0 : column[placement.batch_position(j)];
    });
}

// Gives every accepted entry of a batch the same value in a per-node vector.
template <typename Value>
void place_constant(std::vector<Value>& storage,
                    const BatchPlacement& placement, Value value) {
    if (placement.append) {
        const Index block_end =
            placement.block_start + placement.old_block_size;
        storage.insert(storage.begin() + block_end, to_sizet(placement.count),
                       value);
        return;
    }
    place_values(storage, placement, [value](Index /*j*/) { return value; });
}

// Same for a load, which stays empty when the batch has no non-zero value
// for it.
void place_load(std::vector<double>& load, const BatchPlacement& placement,
                std::span<const double> column) {
    if (load.empty()) {
        const bool has_value = std::ranges::any_of(
            column, [](double value) { return value != 0.0; });
        if (!has_value) {
            return;
        }
        load.assign(to_sizet(placement.num_nodes_before), 0.0);
    }
    place_dense(load, placement, column);
}

// Same for the keys of the block itself.
void place_numbers(std::vector<NodeKey>& block, const BatchPlacement& placement,
                   std::span<const NodeKey> numbers) {
    if (placement.append) {
        block.reserve(block.size() + to_sizet(placement.count));
        for (Index j = 0; j < placement.count; ++j) {
            block.push_back(numbers[placement.batch_position(j)]);
        }
        return;
    }
    const auto new_size = to_sizet(placement.old_block_size + placement.count);
    if (new_size > block.capacity()) {
        // Growing would copy the block before moving it again: merge it
        // straight into new storage instead, one pass. Before entry j come
        // new_local(j) - j old nodes.
        std::vector<NodeKey> merged;
        merged.reserve(new_size);
        auto old_next = block.begin();
        for (Index j = 0; j < placement.count; ++j) {
            const auto old_end = block.begin() + (placement.new_local(j) - j);
            merged.insert(merged.end(), old_next, old_end);
            old_next = old_end;
            merged.push_back(numbers[placement.batch_position(j)]);
        }
        merged.insert(merged.end(), old_next, block.end());
        block.swap(merged);
        return;
    }
    block.resize(new_size);
    for (Index old_local = placement.old_block_size - 1; old_local >= 0;
         --old_local) {
        block[to_sizet(placement.old_local_to_new(old_local))] =
            block[to_sizet(old_local)];
    }
    for (Index j = 0; j < placement.count; ++j) {
        block[to_sizet(placement.new_local(j))] =
            numbers[placement.batch_position(j)];
    }
}

// Grows a compressed storage to `size` entries, geometrically when it has to
// reallocate, so that many small batches cost amortised O(1) per entry while
// one big batch allocates exactly once.
template <typename Storage>
void grow_storage(Storage& storage, Index size) {
    if (size > storage.allocatedSize()) {
        const Index grown = std::max(
            size, storage.allocatedSize() + (storage.allocatedSize() / 2));
        storage.reserve(grown - storage.size());
    }
    storage.resize(size);
}

// Inserts the batch's values into a sparse per-node vector: one backward
// merge of the stored entries (moved to their new indices) with the batch's
// non-zero values, in place.
void place_sparse(Eigen::SparseVector<double>& storage,
                  const BatchPlacement& placement,
                  std::span<const double> column) {
    const auto stores = [&](Index j) {
        return !column.empty() &&
               std::abs(column[placement.batch_position(j)]) > ZERO_THR_ATTR;
    };
    Index new_entries = 0;
    for (Index j = 0; j < placement.count; ++j) {
        new_entries += stores(j) ? 1 : 0;
    }

    const Index stored = storage.nonZeros();
    storage.conservativeResize(placement.num_nodes_before + placement.count);
    grow_storage(storage.data(), stored + new_entries);
    const std::span<int> indices(storage.innerIndexPtr(),
                                 to_sizet(stored + new_entries));
    const std::span<double> values(storage.valuePtr(),
                                   to_sizet(stored + new_entries));

    Index write = stored + new_entries;
    Index old_read = stored;
    Index next_new = placement.count;
    while (write > 0) {
        while (next_new > 0 && !stores(next_new - 1)) {
            --next_new;
        }
        const Index old_index =
            old_read > 0
                ? placement.old_internal_to_new(indices[to_sizet(old_read - 1)])
                : Index{-1};
        if (next_new == 0 && old_read > 0 &&
            old_index == indices[to_sizet(old_read - 1)] && write == old_read) {
            break;  // everything below is already where it belongs
        }
        const Index new_index =
            next_new > 0
                ? placement.block_start + placement.new_local(next_new - 1)
                : Index{-1};
        --write;
        if (old_index > new_index) {
            indices[to_sizet(write)] = static_cast<int>(old_index);
            values[to_sizet(write)] = values[to_sizet(old_read - 1)];
            --old_read;
        } else {
            indices[to_sizet(write)] = static_cast<int>(new_index);
            values[to_sizet(write)] =
                column[placement.batch_position(next_new - 1)];
            --next_new;
        }
    }
}

}  // namespace

namespace {

// Why a batch cannot be taken at all, if it cannot.
[[nodiscard]] std::optional<std::string> batch_problem(const NodeBatch& batch,
                                                       Index num_nodes) {
    if (batch.type != 'D' && batch.type != 'B') {
        return std::string("wrong node type '") + batch.type + "'";
    }
    if (batch.source == Origin::none) {
        return "a batch needs a maker, and none is nobody";
    }
    if (to_idx(batch.numbers.size()) > MAX_NUM_NODES - num_nodes) {
        return "the model would exceed the maximum of " +
               std::to_string(MAX_NUM_NODES) + " nodes";
    }
    const std::array<std::span<const double>, 13> columns{
        batch.temperature, batch.capacity, batch.qs, batch.qa, batch.qe,
        batch.qi,          batch.qr,       batch.a,  batch.fx, batch.fy,
        batch.fz,          batch.eps,      batch.aph};
    // The iterator type is a pointer in some standard libraries and a class
    // in others, so the mismatch is tested first and only then read.
    const auto mismatched = [&batch](std::span<const double> column) {
        return !column.empty() && column.size() != batch.numbers.size();
    };
    if (std::ranges::any_of(columns, mismatched)) {
        return "an attribute has " +
               std::to_string(
                   std::ranges::find_if(columns, mismatched)->size()) +
               " values for " + std::to_string(batch.numbers.size()) +
               " node numbers";
    }
    return std::nullopt;
}

// Whether a batch key is valid. In a ROOT batch the keys are the numbers
// themselves and must lie in the node number range; in any other batch an
// invalid entry was given a key below that range.
[[nodiscard]] bool valid_key(NodeKey key, bool keys_are_numbers) noexcept {
    return keys_are_numbers ? is_valid_node_num(key) : key >= MIN_NODE_NUM;
}

// Whether every key of a batch is valid: one pass, or just the two ends when
// the batch is sorted.
[[nodiscard]] bool all_valid_keys(std::span<const NodeKey> keys, bool sorted,
                                  bool keys_are_numbers) {
    const auto valid = [keys_are_numbers](NodeKey key) {
        return valid_key(key, keys_are_numbers);
    };
    if (keys.empty()) {
        return true;
    }
    return sorted ? valid(keys.front()) && valid(keys.back())
                  : std::ranges::all_of(keys, valid);
}

// Why a valid batch entry is rejected, or nullptr when it is accepted.
[[nodiscard]] const char* rejection_reason(bool repeated,
                                           bool exists) noexcept {
    if (repeated) {
        return " appears more than once in the batch";
    }
    return exists ? " already exists" : nullptr;
}

// Whether a strictly increasing batch of valid keys is accepted whole: it
// lies above every key of its block and none of its keys is in the other
// block, so its entries need no check one by one.
[[nodiscard]] bool accepted_whole(std::span<const NodeKey> keys,
                                  const std::vector<NodeKey>& block,
                                  const std::vector<NodeKey>& other_block) {
    if (keys.empty()) {
        return true;
    }
    if (!block.empty() && keys.front() <= block.back()) {
        return false;
    }
    const auto other = std::ranges::lower_bound(other_block, keys.front());
    return other == other_block.end() || *other > keys.back();
}

// The batch entries to insert, by increasing key: every invalid entry, every
// copy of a key repeated in the batch and every key already stored is
// rejected. The batch itself is never copied, only a permutation of it when
// it is not sorted. `describe(position, invalid)` gives the text of a
// rejection: the whole message for an invalid entry, "node <label>"
// otherwise.
template <typename Describe>
[[nodiscard]] BatchPlacement select_entries(
    std::span<const NodeKey> keys, bool keys_are_numbers,
    const std::vector<NodeKey>& block, const std::vector<NodeKey>& other_block,
    BulkReport& report, const Describe& describe) {
    const auto count = to_idx(keys.size());
    const bool sorted =
        std::ranges::adjacent_find(keys, std::greater_equal<>{}) == keys.end();
    // The per-entry validity test below only runs when some key is invalid.
    const bool all_valid = all_valid_keys(keys, sorted, keys_are_numbers);
    BatchPlacement placement;
    if (sorted && all_valid && accepted_whole(keys, block, other_block)) {
        placement.count = count;
        return placement;
    }
    std::vector<std::uint32_t> order;
    if (!sorted) {
        order.resize(to_sizet(count));
        std::ranges::iota(order, 0U);
        std::ranges::stable_sort(
            order, {}, [&keys](std::uint32_t entry) { return keys[entry]; });
    }
    const auto ordered = [&](Index j) {
        return sorted ? to_sizet(j) : std::size_t{order[to_sizet(j)]};
    };

    placement.identity = sorted;
    std::size_t cursor = 0;
    const auto reject = [&](Index j, std::string message) {
        if (placement.identity) {
            // Everything before j was accepted: materialise it.
            placement.identity = false;
            placement.accepted.resize(to_sizet(j));
            std::ranges::iota(placement.accepted, 0U);
        }
        report.reject(std::move(message));
    };
    for (Index j = 0; j < count; ++j) {
        const std::size_t position = ordered(j);
        const NodeKey key = keys[position];
        if (!all_valid && !valid_key(key, keys_are_numbers)) {
            reject(j, describe(position, true));
            continue;
        }
        const bool repeated = (j > 0 && keys[ordered(j - 1)] == key) ||
                              (j + 1 < count && keys[ordered(j + 1)] == key);
        while (cursor < block.size() && block[cursor] < key) {
            ++cursor;
        }
        const bool exists = (cursor < block.size() && block[cursor] == key) ||
                            std::ranges::binary_search(other_block, key);
        if (const char* reason = rejection_reason(repeated, exists);
            reason != nullptr) {
            reject(j, describe(position, false) + reason);
            continue;
        }
        if (!placement.identity) {
            placement.accepted.push_back(static_cast<std::uint32_t>(position));
        }
    }
    placement.count =
        placement.identity ? count : to_idx(placement.accepted.size());
    return placement;
}

// First position at or after `from` whose number is not below `number`.
// The search gallops from `from`, so walking k numbers through a block of n
// costs O(k log(n / k)) and never reads the block between them.
[[nodiscard]] Index gallop_lower_bound(const std::vector<NodeKey>& block,
                                       Index from, NodeKey number) {
    const auto size = to_idx(block.size());
    Index bound = 1;
    while (from + bound <= size && block[to_sizet(from + bound - 1)] < number) {
        bound *= 2;
    }
    const auto first = block.begin() + from + (bound / 2);
    const auto last = block.begin() + std::min(from + bound, size);
    return to_idx(std::distance(block.begin(),
                                std::ranges::lower_bound(first, last, number)));
}

// Where every node of the block and every accepted entry lands: nothing moves
// on an append; otherwise each accepted entry finds its place in the block,
// and the old nodes between two of them move by the entries before them.
void plan_positions(BatchPlacement& placement,
                    const std::vector<NodeKey>& block,
                    std::span<const NodeKey> numbers) {
    placement.old_block_size = to_idx(block.size());
    placement.append =
        block.empty() || numbers[placement.batch_position(0)] > block.back();
    if (placement.append) {
        return;
    }
    placement.old_to_new.resize(to_sizet(placement.old_block_size));
    placement.new_local_positions.resize(to_sizet(placement.count));
    Index old_local = 0;
    for (Index j = 0; j < placement.count; ++j) {
        const Index position = gallop_lower_bound(
            block, old_local, numbers[placement.batch_position(j)]);
        for (; old_local < position; ++old_local) {
            placement.old_to_new[to_sizet(old_local)] = old_local + j;
        }
        placement.new_local_positions[to_sizet(j)] = position + j;
    }
    for (; old_local < placement.old_block_size; ++old_local) {
        placement.old_to_new[to_sizet(old_local)] = old_local + placement.count;
    }
}

}  // namespace

namespace {

// Rejects a whole batch with one reason.
BulkReport reject_batch(std::size_t count, const std::string& problem) {
    BulkReport report;
    report.rejected = count;
    report.first_rejections.push_back(problem);
    SPDLOG_LOGGER_WARN(pycanha::get_logger(),
                       "add_nodes: batch of {} nodes rejected: {}", count,
                       problem);
    return report;
}

// The key given to an invalid batch entry: below every valid key, and
// different for every entry so that two invalid entries never look repeated.
[[nodiscard]] NodeKey invalid_key(std::size_t position) noexcept {
    return std::numeric_limits<NodeKey>::min() + to_idx(position);
}

constexpr const char* out_of_range =
    " is outside the node number range (-2^47, 2^47)";

}  // namespace

BulkReport Nodes::add_nodes(const NodeBatch& batch) {
    return add_keyed_nodes(batch, batch.numbers, /*keys_are_numbers=*/true,
                           [&batch](std::size_t position) {
                               return "node " +
                                      std::to_string(batch.numbers[position]) +
                                      out_of_range;
                           });
}

BulkReport Nodes::add_nodes(const NodeBatch& batch, SubmodelId submodel) {
    if (submodel == ROOT_SUBMODEL) {
        return add_nodes(batch);
    }
    if (!_submodels.contains(submodel)) {
        return reject_batch(batch.numbers.size(),
                            "there is no submodel with id " +
                                std::to_string(std::to_underlying(submodel)));
    }
    std::vector<NodeKey> keys(batch.numbers.size());
    for (std::size_t position = 0; position < keys.size(); ++position) {
        const NodeNum node_num = batch.numbers[position];
        keys[position] = is_valid_node_num(node_num)
                             ? node_key::make(node_num, submodel)
                             : invalid_key(position);
    }
    const std::string& name = _submodels.name(submodel);
    return add_keyed_nodes(batch, keys, /*keys_are_numbers=*/false,
                           [&batch, &name](std::size_t position) {
                               return "node " + name + ":" +
                                      std::to_string(batch.numbers[position]) +
                                      out_of_range;
                           });
}

BulkReport Nodes::add_nodes(const NodeBatch& batch,
                            std::span<const SubmodelId> submodels) {
    if (submodels.size() != batch.numbers.size()) {
        return reject_batch(
            batch.numbers.size(),
            std::to_string(submodels.size()) + " submodels for " +
                std::to_string(batch.numbers.size()) + " node numbers");
    }
    std::vector<NodeKey> keys(batch.numbers.size());
    for (std::size_t position = 0; position < keys.size(); ++position) {
        const NodeNum node_num = batch.numbers[position];
        const SubmodelId submodel = submodels[position];
        keys[position] =
            is_valid_node_num(node_num) && _submodels.contains(submodel)
                ? node_key::make(node_num, submodel)
                : invalid_key(position);
    }
    return add_keyed_nodes(
        batch, keys, /*keys_are_numbers=*/false,
        [&](std::size_t position) -> std::string {
            const NodeNum node_num = batch.numbers[position];
            const SubmodelId submodel = submodels[position];
            if (!_submodels.contains(submodel)) {
                return "node " + std::to_string(node_num) +
                       " is in submodel id " +
                       std::to_string(std::to_underlying(submodel)) +
                       ", which does not exist";
            }
            const std::string prefix = submodel == ROOT_SUBMODEL
                                           ? std::string{}
                                           : _submodels.name(submodel) + ":";
            return "node " + prefix + std::to_string(node_num) + out_of_range;
        });
}

BulkReport Nodes::add_keyed_nodes(
    const NodeBatch& batch, std::span<const NodeKey> keys,
    bool keys_are_numbers,
    const std::function<std::string(std::size_t)>& invalid_message) {
    BulkReport report;
    const char type = batch.type;
    if (const auto problem = batch_problem(batch, num_nodes());
        problem.has_value()) {
        return reject_batch(batch.numbers.size(), *problem);
    }

    auto& block = type == 'D' ? _diff_node_keys : _bound_node_keys;
    const auto describe = [&](std::size_t position, bool invalid) {
        return invalid ? invalid_message(position)
                       : "node " + key_label(keys[position]);
    };
    BatchPlacement placement = select_entries(
        keys, keys_are_numbers, block,
        type == 'D' ? _bound_node_keys : _diff_node_keys, report, describe);
    report.accepted = to_sizet(placement.count);

    if (placement.count > 0) {
        plan_positions(placement, block, keys);
        placement.block_start =
            type == 'D' ? 0 : to_idx(_diff_node_keys.size());
        placement.num_nodes_before = to_idx(T_vector.size());
        const bool map_was_valid = is_mapped();
        place_numbers(block, placement, keys);
        place_dense(T_vector, placement, batch.temperature);
        place_dense(C_vector, placement, batch.capacity);
        place_load(qs_vector, placement, batch.qs);
        place_load(qa_vector, placement, batch.qa);
        place_load(qe_vector, placement, batch.qe);
        place_load(qi_vector, placement, batch.qi);
        place_load(qr_vector, placement, batch.qr);
        const std::array<
            std::pair<std::span<const double>, Eigen::SparseVector<double>*>, 6>
            sparse_columns{{{batch.a, &a_vector},
                            {batch.fx, &fx_vector},
                            {batch.fy, &fy_vector},
                            {batch.fz, &fz_vector},
                            {batch.eps, &eps_vector},
                            {batch.aph, &aph_vector}}};
        for (const auto& [column, storage] : sparse_columns) {
            place_sparse(*storage, placement, column);
        }
        _sources.for_each_with(makers_of(batch),
                               [&placement](auto& made_by, auto maker) {
                                   place_constant(made_by, placement, maker);
                               });

        if (placement.append) {
            update_map_after_append(
                type,
                std::span<const NodeKey>(block).last(to_sizet(placement.count)),
                map_was_valid);
        } else {
            ++_structure_version;
            notify_block_remap(type, placement.old_to_new);
        }
    }

    SPDLOG_LOGGER_DEBUG(pycanha::get_logger(),
                        "add_nodes: {} '{}' nodes added, {} rejected",
                        report.accepted, type, report.rejected);
    if (report.rejected > 0) {
        SPDLOG_LOGGER_WARN(pycanha::get_logger(),
                           "add_nodes: {} of {} nodes rejected, e.g. {}",
                           report.rejected, batch.numbers.size(),
                           report.first_rejections.front());
    }
    return report;
}

// ---------------------------------------------------------------------------
// Bulk getters and setters
// ---------------------------------------------------------------------------

namespace {

// The storage behind one attribute, for a const or non-const Nodes alike.
template <typename NodesType>
[[nodiscard]] auto* dense_storage_of(NodesType& nodes,
                                     NodeAttribute attribute) noexcept {
    decltype(&nodes.T_vector) storage = nullptr;
    if (attribute == NodeAttribute::T) {
        storage = &nodes.T_vector;
    } else if (attribute == NodeAttribute::C) {
        storage = &nodes.C_vector;
    }
    return storage;
}

template <typename NodesType>
[[nodiscard]] auto* load_storage_of(NodesType& nodes,
                                    NodeAttribute attribute) noexcept {
    decltype(&nodes.qs_vector) storage = nullptr;
    switch (attribute) {
        case NodeAttribute::QS:
            storage = &nodes.qs_vector;
            break;
        case NodeAttribute::QA:
            storage = &nodes.qa_vector;
            break;
        case NodeAttribute::QE:
            storage = &nodes.qe_vector;
            break;
        case NodeAttribute::QI:
            storage = &nodes.qi_vector;
            break;
        case NodeAttribute::QR:
            storage = &nodes.qr_vector;
            break;
        case NodeAttribute::T:
        case NodeAttribute::C:
        case NodeAttribute::A:
        case NodeAttribute::FX:
        case NodeAttribute::FY:
        case NodeAttribute::FZ:
        case NodeAttribute::EPS:
        case NodeAttribute::APH:
            break;
    }
    return storage;
}

template <typename NodesType>
[[nodiscard]] auto* sparse_storage_of(NodesType& nodes,
                                      NodeAttribute attribute) noexcept {
    decltype(&nodes.a_vector) storage = nullptr;
    switch (attribute) {
        case NodeAttribute::A:
            storage = &nodes.a_vector;
            break;
        case NodeAttribute::FX:
            storage = &nodes.fx_vector;
            break;
        case NodeAttribute::FY:
            storage = &nodes.fy_vector;
            break;
        case NodeAttribute::FZ:
            storage = &nodes.fz_vector;
            break;
        case NodeAttribute::EPS:
            storage = &nodes.eps_vector;
            break;
        case NodeAttribute::APH:
            storage = &nodes.aph_vector;
            break;
        case NodeAttribute::T:
        case NodeAttribute::C:
        case NodeAttribute::QS:
        case NodeAttribute::QA:
        case NodeAttribute::QE:
        case NodeAttribute::QI:
        case NodeAttribute::QR:
            break;
    }
    return storage;
}

}  // namespace

std::vector<double>* Nodes::dense_storage(NodeAttribute attribute) noexcept {
    return dense_storage_of(*this, attribute);
}

const std::vector<double>* Nodes::dense_storage(
    NodeAttribute attribute) const noexcept {
    return dense_storage_of(*this, attribute);
}

std::vector<double>* Nodes::load_storage(NodeAttribute attribute) noexcept {
    return load_storage_of(*this, attribute);
}

const std::vector<double>* Nodes::load_storage(
    NodeAttribute attribute) const noexcept {
    return load_storage_of(*this, attribute);
}

bool Nodes::is_load_dense(NodeAttribute attribute) const noexcept {
    const auto* load = load_storage(attribute);
    return load != nullptr && !load->empty();
}

Eigen::SparseVector<double>* Nodes::sparse_storage(
    NodeAttribute attribute) noexcept {
    return sparse_storage_of(*this, attribute);
}

const Eigen::SparseVector<double>* Nodes::sparse_storage(
    NodeAttribute attribute) const noexcept {
    return sparse_storage_of(*this, attribute);
}

namespace {

// One merge of a sparse vector's stored entries with new values given as
// (index, value position) sorted by index: a node given twice keeps its last
// value, and a value at or below ZERO_THR_ATTR removes the entry.
void merge_sparse_values(Eigen::SparseVector<double>& sparse,
                         std::span<const std::pair<Index, std::size_t>> targets,
                         std::span<const double> values) {
    const auto stored = to_sizet(sparse.nonZeros());
    const std::span<const int> old_indices(sparse.innerIndexPtr(), stored);
    const std::span<const double> old_values(sparse.valuePtr(), stored);
    std::vector<int> merged_indices;
    std::vector<double> merged_values;
    merged_indices.reserve(stored + targets.size());
    merged_values.reserve(stored + targets.size());
    std::size_t old_read = 0;
    for (std::size_t next = 0; next < targets.size(); ++next) {
        const Index index = targets[next].first;
        if (next + 1 < targets.size() && targets[next + 1].first == index) {
            continue;  // a later value for the same node wins
        }
        while (old_read < stored && old_indices[old_read] < index) {
            merged_indices.push_back(old_indices[old_read]);
            merged_values.push_back(old_values[old_read]);
            ++old_read;
        }
        if (old_read < stored && old_indices[old_read] == index) {
            ++old_read;  // replaced
        }
        const double value = values[targets[next].second];
        if (std::abs(value) > ZERO_THR_ATTR) {
            merged_indices.push_back(static_cast<int>(index));
            merged_values.push_back(value);
        }
    }
    merged_indices.insert(merged_indices.end(),
                          old_indices.begin() + to_idx(old_read),
                          old_indices.end());
    merged_values.insert(merged_values.end(),
                         old_values.begin() + to_idx(old_read),
                         old_values.end());
    sparse.data().resize(to_idx(merged_indices.size()));
    std::ranges::copy(merged_indices, sparse.innerIndexPtr());
    std::ranges::copy(merged_values, sparse.valuePtr());
}

}  // namespace

namespace {

// A value refused by a node value that outranks it is dropped. For a
// generated value that is how it works; for a value of a file the user is
// told, once per call.
void warn_dropped_file_values(Origin source, std::size_t kept,
                              std::size_t count) {
    if (kept > 0U && rank(source) == OriginRank::file) {
        SPDLOG_LOGGER_WARN(pycanha::get_logger(),
                           "set_values: {} of {} nodes keep the value the "
                           "user set, the value of {} is dropped",
                           kept, count, to_string(source));
    }
}

}  // namespace

void Nodes::after_bulk_write(
    NodeQuantity quantity,
    std::span<const std::pair<Index, std::size_t>> written, Origin source) {
    if (_solve_depth.solving()) {
        return;
    }
    // A span, not the vector: a byte store may alias the vector.
    const std::span<std::uint8_t> made_by(_sources.of(quantity));
    const std::uint8_t maker = std::to_underlying(source);
    const auto formulas = formulas_to_release(quantity, rank(source));
    const bool marks_complete = formula_marks_complete();
    // Which written values had the mark, while the release needs it.
    std::vector<std::uint8_t> marked;
    if (formulas != nullptr && marks_complete) {
        marked.reserve(written.size());
        std::ranges::transform(
            written, std::back_inserter(marked), [made_by](const auto& target) {
                return static_cast<std::uint8_t>(
                    made_by[to_sizet(target.first)] & detail::formula_mark);
            });
    }
    // A user value drops the formula mark (see after_user_write); any other
    // keeps it.
    if (rank(source) == OriginRank::user) {
        for (const auto& target : written) {
            made_by[to_sizet(target.first)] = maker;
        }
    } else {
        for (const auto& target : written) {
            std::uint8_t& byte = made_by[to_sizet(target.first)];
            const auto mark =
                static_cast<std::uint8_t>(byte & detail::formula_mark);
            byte = static_cast<std::uint8_t>(mark | maker);
        }
    }
    if (formulas == nullptr) {
        return;
    }
    for (std::size_t entry = 0; entry < written.size(); ++entry) {
        if (!marks_complete || marked[entry] != 0U) {
            release_formula(*formulas, quantity, written[entry].first,
                            rank(source));
        }
    }
}

template <typename IndexOf, typename Describe>
BulkReport Nodes::set_values_impl(NodeAttribute attribute,
                                  std::span<const double> values, Origin source,
                                  const IndexOf& index_of,
                                  const Describe& describe) {
    if (source == Origin::none) {
        BulkReport report = BulkReport::reject_all(
            values.size(), "a value needs a writer, and none is nobody");
        SPDLOG_LOGGER_WARN(pycanha::get_logger(), "set_values: {}",
                           report.first_rejections.front());
        return report;
    }
    BulkReport report;
    ensure_node_map();
    const NodeQuantity quantity = quantity_of(attribute);
    const std::vector<std::uint8_t>& made_by = _sources.of(quantity);
    // A user value outranks every other, so only a file or a generator
    // reads who made each value first. Inside a solve the temperatures are
    // the solution being computed, not the initial ones their makers set:
    // every writer may change them.
    const bool reads_makers =
        rank(source) != OriginRank::user &&
        (quantity != NodeQuantity::T || !_solve_depth.solving());
    std::vector<std::pair<Index, std::size_t>> targets;  // (index, entry)
    targets.reserve(values.size());
    for (std::size_t entry = 0; entry < values.size(); ++entry) {
        const std::optional<Index> index = index_of(entry);
        if (!index.has_value()) {
            report.reject("node " + describe(entry) + " does not exist");
            continue;
        }
        if (reads_makers &&
            !may_overwrite(source,
                           detail::origin_in(made_by[to_sizet(*index)]))) {
            ++report.kept;
            continue;
        }
        targets.emplace_back(*index, entry);
    }
    report.accepted = targets.size() + report.kept;

    if (auto* dense = dense_storage(attribute); dense != nullptr) {
        for (const auto& [index, entry] : targets) {
            (*dense)[to_sizet(index)] = values[entry];
        }
    } else if (auto* load = load_storage(attribute); load != nullptr) {
        const bool has_value =
            std::ranges::any_of(targets, [&values](const auto& target) {
                return values[target.second] != 0.0;
            });
        if (!load->empty() || has_value) {
            make_dense(*load);
            for (const auto& [index, entry] : targets) {
                (*load)[to_sizet(index)] = values[entry];
            }
        }
    } else if (auto* sparse = sparse_storage(attribute); sparse != nullptr) {
        std::ranges::stable_sort(
            targets, {}, [](const auto& target) { return target.first; });
        merge_sparse_values(*sparse, targets, values);
    }

    after_bulk_write(quantity, targets, source);
    warn_dropped_file_values(source, report.kept, values.size());
    if (report.rejected > 0) {
        SPDLOG_LOGGER_WARN(pycanha::get_logger(),
                           "set_values: {} of {} nodes skipped, e.g. {}",
                           report.rejected, values.size(),
                           report.first_rejections.front());
    }
    return report;
}

BulkReport Nodes::set_values(NodeAttribute attribute,
                             std::span<const NodeNum> node_nums,
                             std::span<const double> values, Origin source) {
    if (node_nums.size() != values.size()) {
        BulkReport report = BulkReport::reject_all(
            node_nums.size(), std::to_string(values.size()) + " values for " +
                                  std::to_string(node_nums.size()) +
                                  " node numbers");
        SPDLOG_LOGGER_WARN(pycanha::get_logger(), "set_values: {}",
                           report.first_rejections.front());
        return report;
    }
    return set_values_impl(
        attribute, values, source,
        [this, node_nums](std::size_t entry) {
            return lookup_node_index(node_nums[entry]);
        },
        [node_nums](std::size_t entry) {
            return std::to_string(node_nums[entry]);
        });
}

BulkReport Nodes::set_values(NodeAttribute attribute,
                             std::span<const NodeNum> node_nums,
                             std::span<const double> values,
                             SubmodelId submodel, Origin source) {
    return set_values_sm(attribute, node_nums, values,
                         SubmodelColumn{.scalar = submodel, .array = {}},
                         source);
}

BulkReport Nodes::set_values(NodeAttribute attribute,
                             std::span<const NodeNum> node_nums,
                             std::span<const double> values,
                             std::span<const SubmodelId> submodels,
                             Origin source) {
    if (submodels.size() != node_nums.size()) {
        return submodel_length_mismatch("set_values", submodels.size(),
                                        node_nums.size());
    }
    return set_values_sm(
        attribute, node_nums, values,
        SubmodelColumn{.scalar = ROOT_SUBMODEL, .array = submodels}, source);
}

BulkReport Nodes::set_values_sm(NodeAttribute attribute,
                                std::span<const NodeNum> node_nums,
                                std::span<const double> values,
                                const SubmodelColumn& submodels,
                                Origin source) {
    if (node_nums.size() != values.size()) {
        BulkReport report = BulkReport::reject_all(
            node_nums.size(), std::to_string(values.size()) + " values for " +
                                  std::to_string(node_nums.size()) +
                                  " node numbers");
        SPDLOG_LOGGER_WARN(pycanha::get_logger(), "set_values: {}",
                           report.first_rejections.front());
        return report;
    }
    return set_values_impl(
        attribute, values, source,
        [this, node_nums, submodels](std::size_t entry) {
            return lookup_node_index(node_nums[entry], submodels[entry]);
        },
        [this, node_nums, submodels](std::size_t entry) {
            return node_label(node_nums[entry], submodels[entry]);
        });
}

template <typename IndexOf, typename Describe>
BulkReport Nodes::get_values_impl(NodeAttribute attribute,
                                  std::span<double> values,
                                  const IndexOf& index_of,
                                  const Describe& describe) const {
    BulkReport report;
    ensure_node_map();
    const auto* dense = dense_storage(attribute);
    if (dense == nullptr) {
        dense = load_storage(attribute);
    }
    const auto* sparse = sparse_storage(attribute);
    for (std::size_t entry = 0; entry < values.size(); ++entry) {
        const std::optional<Index> index = index_of(entry);
        if (!index.has_value()) {
            values[entry] = std::numeric_limits<double>::quiet_NaN();
            report.reject("node " + describe(entry) + " does not exist");
            continue;
        }
        if (dense != nullptr) {
            values[entry] = dense->empty() ? 0.0 : (*dense)[to_sizet(*index)];
        } else {
            values[entry] = sparse->coeff(*index);
        }
        ++report.accepted;
    }

    if (report.rejected > 0) {
        SPDLOG_LOGGER_WARN(pycanha::get_logger(),
                           "get_values: {} of {} nodes do not exist, e.g. {}",
                           report.rejected, values.size(),
                           report.first_rejections.front());
    }
    return report;
}

BulkReport Nodes::get_values(NodeAttribute attribute,
                             std::span<const NodeNum> node_nums,
                             std::span<double> values) const {
    if (node_nums.size() != values.size()) {
        BulkReport report = BulkReport::reject_all(
            node_nums.size(), std::to_string(values.size()) + " outputs for " +
                                  std::to_string(node_nums.size()) +
                                  " node numbers");
        SPDLOG_LOGGER_WARN(pycanha::get_logger(), "get_values: {}",
                           report.first_rejections.front());
        return report;
    }
    return get_values_impl(
        attribute, values,
        [this, node_nums](std::size_t entry) {
            return lookup_node_index(node_nums[entry]);
        },
        [node_nums](std::size_t entry) {
            return std::to_string(node_nums[entry]);
        });
}

BulkReport Nodes::get_values(NodeAttribute attribute,
                             std::span<const NodeNum> node_nums,
                             std::span<double> values,
                             SubmodelId submodel) const {
    return get_values_sm(attribute, node_nums, values,
                         SubmodelColumn{.scalar = submodel, .array = {}});
}

BulkReport Nodes::get_values(NodeAttribute attribute,
                             std::span<const NodeNum> node_nums,
                             std::span<double> values,
                             std::span<const SubmodelId> submodels) const {
    if (submodels.size() != node_nums.size()) {
        return submodel_length_mismatch("get_values", submodels.size(),
                                        node_nums.size());
    }
    return get_values_sm(
        attribute, node_nums, values,
        SubmodelColumn{.scalar = ROOT_SUBMODEL, .array = submodels});
}

BulkReport Nodes::get_values_sm(NodeAttribute attribute,
                                std::span<const NodeNum> node_nums,
                                std::span<double> values,
                                const SubmodelColumn& submodels) const {
    if (node_nums.size() != values.size()) {
        BulkReport report = BulkReport::reject_all(
            node_nums.size(), std::to_string(values.size()) + " outputs for " +
                                  std::to_string(node_nums.size()) +
                                  " node numbers");
        SPDLOG_LOGGER_WARN(pycanha::get_logger(), "get_values: {}",
                           report.first_rejections.front());
        return report;
    }
    return get_values_impl(
        attribute, values,
        [this, node_nums, submodels](std::size_t entry) {
            return lookup_node_index(node_nums[entry], submodels[entry]);
        },
        [this, node_nums, submodels](std::size_t entry) {
            return node_label(node_nums[entry], submodels[entry]);
        });
}

std::vector<double> Nodes::get_values(NodeAttribute attribute) const {
    if (const auto* dense = dense_storage(attribute); dense != nullptr) {
        return *dense;
    }
    if (const auto* load = load_storage(attribute); load != nullptr) {
        return load->empty() ? std::vector<double>(T_vector.size(), 0.0)
                             : *load;
    }
    std::vector<double> values(T_vector.size(), 0.0);
    const auto* sparse = sparse_storage(attribute);
    for (Eigen::SparseVector<double>::InnerIterator it(*sparse); it; ++it) {
        values[to_sizet(it.index())] = it.value();
    }
    return values;
}

// ---------------------------------------------------------------------------
// Who made the nodes and their values
// ---------------------------------------------------------------------------

namespace {

// The formula target type of a node quantity; nullopt for a quantity no
// formula can target.
[[nodiscard]] std::optional<EntityType> entity_type_of(
    NodeQuantity quantity) noexcept {
    switch (quantity) {
        case NodeQuantity::T:
            return EntityType::t;
        case NodeQuantity::C:
            return EntityType::c;
        case NodeQuantity::QS:
            return EntityType::qs;
        case NodeQuantity::QA:
            return EntityType::qa;
        case NodeQuantity::QE:
            return EntityType::qe;
        case NodeQuantity::QI:
            return EntityType::qi;
        case NodeQuantity::QR:
            return EntityType::qr;
        case NodeQuantity::A:
        case NodeQuantity::POSITION:
        case NodeQuantity::EPS:
        case NodeQuantity::APH:
            break;
    }
    return std::nullopt;
}

// The attribute that holds the values of a node quantity formulas can
// target; nullopt for any other.
[[nodiscard]] std::optional<NodeAttribute> attribute_of(
    NodeQuantity quantity) noexcept {
    switch (quantity) {
        case NodeQuantity::T:
            return NodeAttribute::T;
        case NodeQuantity::C:
            return NodeAttribute::C;
        case NodeQuantity::QS:
            return NodeAttribute::QS;
        case NodeQuantity::QA:
            return NodeAttribute::QA;
        case NodeQuantity::QE:
            return NodeAttribute::QE;
        case NodeQuantity::QI:
            return NodeAttribute::QI;
        case NodeQuantity::QR:
            return NodeAttribute::QR;
        case NodeQuantity::A:
        case NodeQuantity::POSITION:
        case NodeQuantity::EPS:
        case NodeQuantity::APH:
            break;
    }
    return std::nullopt;
}

}  // namespace

template <typename... Where>
std::optional<Index> Nodes::index_of_node(Where... where) const {
    ensure_node_map();
    return lookup_node_index(where...);
}

std::optional<NodeOwners> Nodes::owners(NodeNum node_num) const {
    const auto index = index_of_node(node_num);
    if (!index.has_value()) {
        return std::nullopt;
    }
    return _sources.owners(*index);
}

std::optional<NodeOwners> Nodes::owners(NodeNum node_num,
                                        SubmodelId submodel) const {
    const auto index = index_of_node(node_num, submodel);
    if (!index.has_value()) {
        return std::nullopt;
    }
    return _sources.owners(*index);
}

std::optional<Origin> Nodes::source(NodeNum node_num,
                                    NodeAttribute attribute) const {
    const auto index = index_of_node(node_num);
    if (!index.has_value()) {
        return std::nullopt;
    }
    return _sources.origin(quantity_of(attribute), *index);
}

std::optional<Origin> Nodes::source(NodeNum node_num, NodeAttribute attribute,
                                    SubmodelId submodel) const {
    const auto index = index_of_node(node_num, submodel);
    if (!index.has_value()) {
        return std::nullopt;
    }
    return _sources.origin(quantity_of(attribute), *index);
}

const NodeSources& Nodes::sources() const noexcept { return _sources; }

void Nodes::restore_sources(const NodeSources& kept) {
    for (const auto quantity :
         {NodeQuantity::T, NodeQuantity::C, NodeQuantity::QS, NodeQuantity::QA,
          NodeQuantity::QE, NodeQuantity::QI, NodeQuantity::QR}) {
        std::vector<std::uint8_t>& stored = _sources.of(quantity);
        std::ranges::transform(
            stored, kept.of(quantity), stored.begin(),
            [](std::uint8_t now, std::uint8_t then) {
                return std::to_underlying(detail::restored_maker(
                    static_cast<Origin>(now), static_cast<Origin>(then)));
            });
    }
}

void Nodes::link_formulas(const std::weak_ptr<Formulas>& formulas) noexcept {
    _formulas = formulas;
    const auto linked = _formulas.lock();
    _formula_counts = linked != nullptr ? linked->_node_counts : nullptr;
}

void Nodes::release_formula(Formulas& formulas, NodeQuantity quantity,
                            Index index, OriginRank writer) {
    const auto type = entity_type_of(quantity);
    if (!type.has_value()) {
        return;
    }
    const auto release = formulas.remove_formula_below(
        *type, key_at(index), Entity::invalid_node, writer);
    // No formula is left that a write of this rank leaves alone.
    if ((release != Formulas::Release::kept) || (writer == OriginRank::user)) {
        std::uint8_t& made_by = _sources.of(quantity).at(to_sizet(index));
        made_by = static_cast<std::uint8_t>(made_by & detail::origin_bits);
    }
}

void Nodes::set_formula_mark(NodeQuantity quantity, const double* value,
                             bool marked) noexcept {
    const auto attribute = attribute_of(quantity);
    if (!attribute.has_value()) {
        return;
    }
    const std::vector<double>* values = dense_storage(*attribute);
    if (values == nullptr) {
        values = load_storage(*attribute);
    }
    if (values == nullptr) {
        return;
    }
    // std::less orders pointers into different arrays too.
    const std::less<> before;
    if (before(value, values->data()) ||
        !before(value, std::to_address(values->end()))) {
        return;
    }
    std::vector<std::uint8_t>& made_by = _sources.of(quantity);
    const auto index = to_sizet(std::distance(values->data(), value));
    if (index >= made_by.size()) {
        return;
    }
    made_by[index] = static_cast<std::uint8_t>(
        marked ? (made_by[index] | detail::formula_mark)
               : (made_by[index] & detail::origin_bits));
}
