#include "pycanha-core/gmm/geometrymodel.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <iterator>
#include <map>
#include <memory>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/cutting/cutter.hpp"
#include "pycanha-core/gmm/edge_interface.hpp"
#include "pycanha-core/gmm/ids.hpp"
#include "pycanha-core/gmm/lumped_solid.hpp"
#include "pycanha-core/gmm/materials/bulk_material.hpp"
#include "pycanha-core/gmm/materials/optical_material.hpp"
#include "pycanha-core/gmm/mesh/mesh_options.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/mesh/trimesh.hpp"
#include "pycanha-core/gmm/non_geometric_node.hpp"
#include "pycanha-core/gmm/scene/geometry.hpp"
#include "pycanha-core/gmm/scene/geometry_group.hpp"
#include "pycanha-core/gmm/scene/geometry_group_cutted.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"
#include "pycanha-core/thermaldata/lookup_table.hpp"
#include "pycanha-core/utils/logger.hpp"

namespace pycanha::gmm {

namespace {
[[nodiscard]] std::uint64_t raw(GeometryId id) noexcept {
    return static_cast<std::uint64_t>(id);
}
}  // namespace

namespace {

// Copies a scene, one object at a time, children before their parent.
// Materials are copied once each, so items sharing a material in the original
// share its copy.
class SceneCopy {
  public:
    // Copies `object`, whose children must have been copied already.
    void add(const Geometry& object) {
        _copies.emplace(&object, copy_of_object(object));
    }

    [[nodiscard]] const std::shared_ptr<Geometry>& copy_of(
        const Geometry& object) const {
        return _copies.at(&object);
    }

    // The copy of a bulk material, shared with every item that shares it.
    [[nodiscard]] std::shared_ptr<BulkMaterial> bulk(
        const std::shared_ptr<BulkMaterial>& material) {
        return copied(material, _bulk);
    }

  private:
    [[nodiscard]] std::shared_ptr<Geometry> copy_of_object(
        const Geometry& object) {
        if (const auto* item = dynamic_cast<const GeometryItem*>(&object)) {
            return copy_item(*item);
        }
        if (const auto* cut =
                dynamic_cast<const GeometryGroupCutted*>(&object)) {
            std::vector<std::shared_ptr<Geometry>> targets(
                cut->targets().size());
            std::ranges::transform(
                cut->targets(), targets.begin(),
                [this](const auto& target) { return copy_of(*target); });
            std::vector<std::shared_ptr<GeometryItem>> cutters(
                cut->cutters().size());
            std::ranges::transform(
                cut->cutters(), cutters.begin(), [this](const auto& cutter) {
                    return std::static_pointer_cast<GeometryItem>(
                        copy_of(*cutter));
                });
            const std::vector<CutSense> senses(cut->cut_senses().begin(),
                                               cut->cut_senses().end());
            return std::make_shared<GeometryGroupCutted>(
                cut->name(), std::move(targets), std::move(cutters),
                cut->transform(), senses);
        }
        auto group = std::make_shared<GeometryGroup>(
            object.name(), std::vector<std::shared_ptr<Geometry>>{},
            object.transform());
        for (const auto& child : object.children()) {
            group->add(copy_of(*child));
        }
        return group;
    }

    [[nodiscard]] std::shared_ptr<GeometryItem> copy_item(
        const GeometryItem& item) {
        ThermalMesh mesh = item.thermal_mesh();
        mesh.set_side1_material(copied(mesh.get_side1_material(), _bulk));
        mesh.set_side2_material(copied(mesh.get_side2_material(), _bulk));
        mesh.set_side1_optical(copied(mesh.get_side1_optical(), _optical));
        mesh.set_side2_optical(copied(mesh.get_side2_optical(), _optical));
        mesh.renew_face_opticals(
            [this](const auto& optical) { return copied(optical, _optical); });
        auto item_copy = std::make_shared<GeometryItem>(
            item.name(), item.primitive(), std::move(mesh), item.transform());
        item_copy->set_mesh_options_override(item.mesh_options_override());
        return item_copy;
    }

    template <typename Material>
    [[nodiscard]] static std::shared_ptr<Material> copied(
        const std::shared_ptr<Material>& material,
        std::unordered_map<const Material*, std::shared_ptr<Material>>&
            copies) {
        if (material == nullptr) {
            return nullptr;
        }
        auto& material_copy = copies[material.get()];
        if (material_copy == nullptr) {
            material_copy = std::make_shared<Material>(*material);
        }
        return material_copy;
    }

    std::unordered_map<const Geometry*, std::shared_ptr<Geometry>> _copies;
    std::unordered_map<const BulkMaterial*, std::shared_ptr<BulkMaterial>>
        _bulk;
    std::unordered_map<const OpticalMaterial*, std::shared_ptr<OpticalMaterial>>
        _optical;
};

}  // namespace

GeometryModel::GeometryModel(std::string name)
    : _name(std::move(name)), _root(std::make_shared<GeometryGroup>("")) {
    _root->_owning_model = this;
}

GeometryModel::~GeometryModel() {
    _root->_owning_model = nullptr;
    for (const auto& [id, object] : _by_id) {
        object->_owning_model = nullptr;
    }
}

const std::string& GeometryModel::name() const noexcept { return _name; }

std::shared_ptr<GeometryModel> GeometryModel::copy(std::string new_name) const {
    auto model = std::make_shared<GeometryModel>(std::move(new_name));
    model->_root->set_transform(_root->transform());
    model->_auto_name_counter = _auto_name_counter;
    model->_default_mesh_options = _default_mesh_options;
    SceneCopy scene;
    for (const auto& child : _root->children()) {
        // Parents come before their children here, so the reverse order
        // copies every child before its parent.
        std::vector<std::shared_ptr<Geometry>> subtree;
        collect_subtree(child, subtree);
        for (const auto& object : std::views::reverse(subtree)) {
            scene.add(*object);
        }
        model->add(scene.copy_of(*child));
    }
    for (NonGeometricNode node : _non_geometric_nodes) {
        node.bulk = scene.bulk(node.bulk);
        model->_non_geometric_nodes.push_back(std::move(node));
    }
    model->_edge_interfaces = _edge_interfaces;
    for (LumpedSolid solid : _lumped_solids) {
        solid.set_bulk(scene.bulk(solid.bulk()));
        model->_lumped_solids.push_back(std::move(solid));
    }
    model->_temperature_tables = _temperature_tables;
    return model;
}

namespace {

// Adds `entry` to `entries` unless its name is taken.
template <typename Entry>
void add_named(std::vector<Entry>& entries, Entry entry,
               const std::string& name, const char* kind) {
    if (std::ranges::any_of(entries, [&name](const Entry& other) {
            if constexpr (std::is_same_v<Entry, LumpedSolid>) {
                return other.name() == name;
            } else {
                return other.name == name;
            }
        })) {
        throw std::invalid_argument(std::string("GeometryModel: a ") + kind +
                                    " named '" + name + "' already exists");
    }
    entries.push_back(std::move(entry));
}

template <typename Entry>
bool remove_named(std::vector<Entry>& entries, const std::string& name) {
    const auto removed = std::erase_if(entries, [&name](const Entry& entry) {
        if constexpr (std::is_same_v<Entry, LumpedSolid>) {
            return entry.name() == name;
        } else {
            return entry.name == name;
        }
    });
    return removed > 0U;
}

}  // namespace

void GeometryModel::add_non_geometric_node(NonGeometricNode node) {
    const std::string key = node.name;
    add_named(_non_geometric_nodes, std::move(node), key, "non-geometric node");
}

std::span<const NonGeometricNode> GeometryModel::non_geometric_nodes()
    const noexcept {
    return _non_geometric_nodes;
}

bool GeometryModel::remove_non_geometric_node(const std::string& name) {
    return remove_named(_non_geometric_nodes, name);
}

void GeometryModel::add_edge_interface(EdgeInterface joint) {
    const std::string key = joint.name;
    add_named(_edge_interfaces, std::move(joint), key, "edge interface");
}

std::span<const EdgeInterface> GeometryModel::edge_interfaces() const noexcept {
    return _edge_interfaces;
}

bool GeometryModel::remove_edge_interface(const std::string& name) {
    return remove_named(_edge_interfaces, name);
}

void GeometryModel::add_lumped_solid(LumpedSolid solid) {
    const std::string key = solid.name();
    add_named(_lumped_solids, std::move(solid), key, "lumped solid");
}

std::span<const LumpedSolid> GeometryModel::lumped_solids() const noexcept {
    return _lumped_solids;
}

bool GeometryModel::remove_lumped_solid(const std::string& name) {
    return remove_named(_lumped_solids, name);
}

void GeometryModel::set_temperature_table(std::string name,
                                          LookupTable1D table) {
    if (name.empty()) {
        throw std::invalid_argument(
            "GeometryModel: a temperature table needs a name");
    }
    _temperature_tables.insert_or_assign(std::move(name), std::move(table));
}

const std::map<std::string, LookupTable1D>& GeometryModel::temperature_tables()
    const noexcept {
    return _temperature_tables;
}

bool GeometryModel::remove_temperature_table(const std::string& name) {
    return _temperature_tables.erase(name) > 0U;
}

std::string GeometryModel::canonicalize(const std::string& name) {
    std::string canonical = name;
    std::ranges::transform(canonical, canonical.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return canonical;
}

std::shared_ptr<Geometry> GeometryModel::find(const std::string& name) const {
    const auto id_it = _name_to_id.find(canonicalize(name));
    if (id_it == _name_to_id.end()) {
        return nullptr;
    }
    const auto node_it = _by_id.find(raw(id_it->second));
    return node_it == _by_id.end() ? nullptr : node_it->second;
}

void GeometryModel::collect_subtree(
    const std::shared_ptr<Geometry>& object,
    std::vector<std::shared_ptr<Geometry>>& out) {
    std::vector<std::shared_ptr<Geometry>> pending{object};
    while (!pending.empty()) {
        const std::shared_ptr<Geometry> node = pending.back();
        pending.pop_back();
        out.push_back(node);
        const auto child_nodes = node->children();
        // Push children reversed so they pop left-to-right, preserving the
        // original pre-order DFS ordering.
        pending.insert(pending.end(), child_nodes.rbegin(), child_nodes.rend());
    }
}

void GeometryModel::add(const std::shared_ptr<Geometry>& object,
                        const std::string& parent_name) {
    if (object == nullptr) {
        throw std::invalid_argument("GeometryModel::add: null object");
    }

    std::shared_ptr<GeometryGroup> parent = _root;
    if (!parent_name.empty()) {
        parent = std::dynamic_pointer_cast<GeometryGroup>(find(parent_name));
        if (parent == nullptr) {
            throw std::invalid_argument("GeometryModel::add: parent '" +
                                        parent_name +
                                        "' is not a registered group");
        }
    }

    adopt(object, parent);
    parent->_children.push_back(object);
}

void GeometryModel::adopt(const std::shared_ptr<Geometry>& object,
                          const std::shared_ptr<Geometry>& parent) {
    std::vector<std::shared_ptr<Geometry>> nodes;
    collect_subtree(object, nodes);

    if (std::ranges::any_of(nodes, [](const auto& node) {
            return node->owning_model() != nullptr;
        })) {
        throw std::invalid_argument(
            "GeometryModel::add: a node is already registered");
    }

    std::unordered_set<std::string> batch_names;
    for (const auto& node : nodes) {
        if (node->name().empty()) {
            continue;
        }
        const std::string canonical = canonicalize(node->name());
        if (_name_to_id.contains(canonical) ||
            !batch_names.insert(canonical).second) {
            throw std::invalid_argument("GeometryModel::add: name '" +
                                        node->name() + "' already exists");
        }
    }

    // Recursive registration with parent tracking.
    struct Frame {
        std::shared_ptr<Geometry> node;
        std::shared_ptr<Geometry> parent;
    };
    std::vector<Frame> stack{{.node = object, .parent = parent}};
    while (!stack.empty()) {
        const Frame frame = stack.back();
        stack.pop_back();

        // The id is assigned at construction; registration only wires the
        // owning model and indexes the (possibly auto-generated) name.
        const GeometryId id = frame.node->_id;
        frame.node->_owning_model = this;
        if (frame.node->_name.empty()) {
            // Auto-name from the per-model counter, probing past any existing
            // name (e.g. a "geo_<N>" carried in from a loaded file). The
            // counter is never driven by parsed external input, so it cannot
            // be pushed to overflow.
            std::string candidate =
                "geo_" + std::to_string(_auto_name_counter++);
            while (_name_to_id.contains(canonicalize(candidate))) {
                candidate = "geo_" + std::to_string(_auto_name_counter++);
            }
            frame.node->_name = std::move(candidate);
        }
        _name_to_id.emplace(canonicalize(frame.node->_name), id);
        _id_to_name.emplace(raw(id), frame.node->_name);
        _by_id.emplace(raw(id), frame.node);
        _parent_of.emplace(raw(id), frame.parent);

        const auto child_nodes = frame.node->children();
        static_cast<void>(std::ranges::transform(
            child_nodes, std::back_inserter(stack),
            [&frame](const std::shared_ptr<Geometry>& child) {
                return Frame{.node = child, .parent = frame.node};
            }));
    }

    mark_structural_change();
}

bool GeometryModel::contains(const std::string& name) const noexcept {
    return _name_to_id.contains(canonicalize(name));
}

bool GeometryModel::contains(
    const std::shared_ptr<Geometry>& object) const noexcept {
    if (object == nullptr || object->owning_model() == nullptr) {
        return false;
    }
    const auto it = _by_id.find(raw(object->id()));
    return it != _by_id.end() && it->second == object;
}

std::shared_ptr<Geometry> GeometryModel::get(const std::string& name) const {
    return find(name);
}

std::shared_ptr<GeometryItem> GeometryModel::get_item(
    const std::string& name) const {
    return std::dynamic_pointer_cast<GeometryItem>(find(name));
}

std::shared_ptr<GeometryGroup> GeometryModel::get_group(
    const std::string& name) const {
    return std::dynamic_pointer_cast<GeometryGroup>(find(name));
}

std::shared_ptr<GeometryGroupCutted> GeometryModel::get_cut_group(
    const std::string& name) const {
    return std::dynamic_pointer_cast<GeometryGroupCutted>(find(name));
}

void GeometryModel::unregister_node(const std::shared_ptr<Geometry>& node) {
    const std::uint64_t key = raw(node->id());
    _name_to_id.erase(canonicalize(node->name()));
    _id_to_name.erase(key);
    _by_id.erase(key);
    _parent_of.erase(key);
    // _id is the object's permanent runtime identity; it is NOT reset here.
    // Registration state is tracked solely by _owning_model.
    node->_owning_model = nullptr;
}

void GeometryModel::adopt(const std::shared_ptr<Geometry>& object,
                          const Geometry& parent) {
    adopt(object, &parent == _root.get() ? _root : _by_id.at(raw(parent.id())));
}

void GeometryModel::detach(const std::shared_ptr<Geometry>& node) {
    const auto found = _parent_of.find(raw(node->id()));
    if (found == _parent_of.end()) {
        return;
    }
    if (const auto cut =
            std::dynamic_pointer_cast<GeometryGroupCutted>(found->second)) {
        cut->drop(node);
    } else if (const auto group =
                   std::dynamic_pointer_cast<GeometryGroup>(found->second)) {
        group->drop(node);
    }
}

void GeometryModel::remove(const std::string& name) {
    const auto node = find(name);
    if (node == nullptr) {
        SPDLOG_LOGGER_WARN(pycanha::get_logger(), "Geometry '{}' doesn't exist",
                           name);
        return;
    }
    remove(node);
}

void GeometryModel::remove(const std::shared_ptr<Geometry>& object) {
    if (!contains(object)) {
        return;
    }

    // `object` may be an entry of the very list it is taken out of.
    // NOLINTNEXTLINE(performance-unnecessary-copy-initialization)
    const std::shared_ptr<Geometry> removed = object;
    detach(removed);

    std::vector<std::shared_ptr<Geometry>> nodes;
    collect_subtree(removed, nodes);
    for (const auto& node : nodes) {
        if (node->owning_model() != nullptr) {
            unregister_node(node);
        }
    }

    mark_structural_change();
}

void GeometryModel::rename(const std::string& current_name,
                           std::string new_name) {
    const auto node = find(current_name);
    if (node == nullptr) {
        SPDLOG_LOGGER_WARN(pycanha::get_logger(), "Geometry '{}' doesn't exist",
                           current_name);
        return;
    }

    const std::string current_canonical = canonicalize(current_name);
    const std::string new_canonical = canonicalize(new_name);
    if (new_canonical != current_canonical &&
        _name_to_id.contains(new_canonical)) {
        throw std::invalid_argument("Geometry '" + new_name +
                                    "' already exists");
    }

    const GeometryId id = node->id();
    _name_to_id.erase(current_canonical);
    _name_to_id.emplace(new_canonical, id);
    _id_to_name[raw(id)] = new_name;
    node->_name = std::move(new_name);
    mark_structural_change();
}

void GeometryModel::reparent(const std::string& name,
                             const std::string& new_parent_name) {
    const auto node = find(name);
    if (node == nullptr) {
        SPDLOG_LOGGER_WARN(pycanha::get_logger(), "Geometry '{}' doesn't exist",
                           name);
        return;
    }

    std::shared_ptr<GeometryGroup> new_parent = _root;
    if (!new_parent_name.empty()) {
        new_parent =
            std::dynamic_pointer_cast<GeometryGroup>(find(new_parent_name));
        if (new_parent == nullptr) {
            throw std::invalid_argument("Parent '" + new_parent_name +
                                        "' is not a group");
        }
    }

    // Cycle check: new_parent must not be `node` or a descendant of it.
    for (std::shared_ptr<Geometry> ancestor = new_parent;
         ancestor != nullptr;) {
        if (ancestor == node) {
            throw std::logic_error("Reparent would create a cycle");
        }
        const auto it = _parent_of.find(raw(ancestor->id()));
        ancestor = (it == _parent_of.end()) ? nullptr : it->second;
    }

    detach(node);
    new_parent->_children.push_back(node);
    _parent_of[raw(node->id())] = new_parent;
    mark_structural_change();
}

std::span<const std::shared_ptr<Geometry>> GeometryModel::children()
    const noexcept {
    return _root->children();
}

std::vector<std::shared_ptr<Geometry>> GeometryModel::children_recursive()
    const {
    std::vector<std::shared_ptr<Geometry>> out;
    for (const auto& child : _root->children()) {
        collect_subtree(child, out);
    }
    return out;
}

void GeometryModel::set_default_mesh_options(
    MeshOptions mesh_options) noexcept {
    _default_mesh_options = mesh_options;
    _mesh_dirty = true;
    _faces_of_node_dirty = true;
}

const MeshOptions& GeometryModel::default_mesh_options() const noexcept {
    return _default_mesh_options;
}

std::uint64_t GeometryModel::get_structure_version() const {
    notice_edits();
    return _structure_version;
}

void GeometryModel::notice_edits() const {
    _root->notice_edits();
    for (const auto& node : std::views::values(_by_id)) {
        node->notice_edits();
    }
}

void GeometryModel::mark_structural_change() noexcept {
    ++_structure_version;
    _mesh_dirty = true;
    _faces_of_node_dirty = true;
}

void GeometryModel::notify_content_changed() noexcept {
    mark_structural_change();
}

bool GeometryModel::mesh_is_current() const noexcept {
    return !_mesh_dirty && _cached_mesh_options == _default_mesh_options;
}

void GeometryModel::rebuild_mesh() const {
    detail::renew_mesh(_cached_mesh, _root->mesh().cast<float>());
    _cached_mesh_options = _default_mesh_options;
    _mesh_dirty = false;
    _faces_of_node_dirty = true;
}

std::shared_ptr<const TriMeshF> GeometryModel::mesh_ptr() const {
    notice_edits();
    if (!mesh_is_current()) {
        rebuild_mesh();
    }
    return _cached_mesh;
}

void GeometryModel::create_mesh() {
    _root->create_mesh();
    rebuild_mesh();
}

void GeometryModel::invalidate_mesh() noexcept {
    _mesh_dirty = true;
    _faces_of_node_dirty = true;
}

const TriMeshD& GeometryModel::root_group_mesh() const { return _root->mesh(); }

const std::shared_ptr<GeometryGroup>& GeometryModel::root_group()
    const noexcept {
    return _root;
}

void GeometryModel::rebuild_faces_of_node() const {
    if (!mesh_is_current()) {
        rebuild_mesh();
    }
    _cached_faces_of_node.clear();
    const auto& node_numbers = _cached_mesh->node_numbers;
    for (Eigen::Index face = 0; face < node_numbers.rows(); ++face) {
        const NodeNum node_num = node_numbers(face);
        if (node_num != NO_NODE) {
            _cached_faces_of_node[node_num].push_back(
                static_cast<FaceId>(static_cast<pycanha::MeshIndex>(face)));
        }
    }
    _faces_of_node_dirty = false;
}

std::span<const FaceId> GeometryModel::faces_of_node(NodeNum node_num) const {
    notice_edits();
    if (_faces_of_node_dirty || !mesh_is_current()) {
        rebuild_faces_of_node();
    }
    const auto it = _cached_faces_of_node.find(node_num);
    if (it == _cached_faces_of_node.end()) {
        return {};
    }
    return it->second;
}

}  // namespace pycanha::gmm
