#include "pycanha-core/tmm/submodels.hpp"

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace pycanha {

namespace {

constexpr std::string_view root_name = "root";

[[nodiscard]] std::size_t slot(SubmodelId id) noexcept {
    return std::size_t{std::to_underlying(id)};
}

}  // namespace

SubmodelRegistry::SubmodelRegistry()
    : _names{std::string(root_name)},
      _ids_by_name{{std::string(root_name), ROOT_SUBMODEL}} {}

std::optional<std::string> SubmodelRegistry::normalize(std::string_view name) {
    if (name.empty() ||
        std::isalpha(static_cast<unsigned char>(name.front())) == 0) {
        return std::nullopt;
    }
    std::string lower;
    lower.reserve(name.size());
    for (const char ch : name) {
        const auto byte = static_cast<unsigned char>(ch);
        if (std::isalnum(byte) == 0 && ch != '_') {
            return std::nullopt;
        }
        lower.push_back(static_cast<char>(std::tolower(byte)));
    }
    return lower;
}

SubmodelId SubmodelRegistry::add(std::string_view name) {
    const auto lower = normalize(name);
    if (!lower.has_value()) {
        throw std::invalid_argument(
            "Invalid submodel name '" + std::string(name) +
            "': it must start with a letter and contain only letters, "
            "digits and '_'");
    }
    if (find(*lower).has_value()) {
        throw std::invalid_argument("Submodel '" + *lower + "' already exists");
    }
    if (_names.size() > MAX_SUBMODEL_ID) {
        throw std::length_error("Every submodel id (1.." +
                                std::to_string(MAX_SUBMODEL_ID) +
                                ") has been used");
    }
    const auto id =
        static_cast<SubmodelId>(static_cast<std::uint16_t>(_names.size()));
    _names.push_back(*lower);
    _ids_by_name.emplace(*lower, id);
    return id;
}

void SubmodelRegistry::rename(SubmodelId id, std::string_view name) {
    if (id == ROOT_SUBMODEL) {
        throw std::invalid_argument("The root submodel cannot be renamed");
    }
    if (!contains(id)) {
        throw std::invalid_argument("Unknown submodel id " +
                                    std::to_string(std::to_underlying(id)));
    }
    const auto lower = normalize(name);
    if (!lower.has_value()) {
        throw std::invalid_argument(
            "Invalid submodel name '" + std::string(name) +
            "': it must start with a letter and contain only letters, "
            "digits and '_'");
    }
    const auto existing = find(*lower);
    if (existing.has_value() && *existing != id) {
        throw std::invalid_argument("Submodel '" + *lower + "' already exists");
    }
    _ids_by_name.erase(_names[slot(id)]);
    _ids_by_name.emplace(*lower, id);
    _names[slot(id)] = *lower;
}

void SubmodelRegistry::remove(SubmodelId id) {
    if (id == ROOT_SUBMODEL) {
        throw std::invalid_argument("The root submodel cannot be removed");
    }
    if (!contains(id)) {
        throw std::invalid_argument("Unknown submodel id " +
                                    std::to_string(std::to_underlying(id)));
    }
    _ids_by_name.erase(_names[slot(id)]);
    _names[slot(id)].clear();
}

std::optional<SubmodelId> SubmodelRegistry::find(std::string_view name) const {
    const auto lower = normalize(name);
    if (!lower.has_value()) {
        return std::nullopt;
    }
    const auto it = _ids_by_name.find(*lower);
    if (it == _ids_by_name.end()) {
        return std::nullopt;
    }
    return it->second;
}

bool SubmodelRegistry::contains(SubmodelId id) const noexcept {
    return slot(id) < _names.size() && !_names[slot(id)].empty();
}

const std::string& SubmodelRegistry::name(SubmodelId id) const {
    if (!contains(id)) {
        throw std::invalid_argument("Unknown submodel id " +
                                    std::to_string(std::to_underlying(id)));
    }
    return _names[slot(id)];
}

std::vector<SubmodelId> SubmodelRegistry::ids() const {
    std::vector<SubmodelId> result;
    result.reserve(_ids_by_name.size());
    for (std::size_t id = 0; id < _names.size(); ++id) {
        if (!_names[id].empty()) {
            result.push_back(
                static_cast<SubmodelId>(static_cast<std::uint16_t>(id)));
        }
    }
    return result;
}

}  // namespace pycanha
