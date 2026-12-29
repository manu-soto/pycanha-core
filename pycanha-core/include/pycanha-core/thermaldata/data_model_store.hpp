#pragma once

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pycanha-core/thermaldata/data_model.hpp"

namespace pycanha {

/**
 * Results by name. The store shares each one with whoever asked for it as a
 * pointer: replacing or removing a name leaves the results they hold as they
 * are. A copy of the store has copies of the results.
 */
class DataModelStore {
  public:
    DataModelStore() = default;
    ~DataModelStore() = default;
    DataModelStore(DataModelStore&&) noexcept = default;
    DataModelStore& operator=(DataModelStore&&) noexcept = default;
    DataModelStore(const DataModelStore& other) {
        for (const auto& [name, model] : other._models) {
            _models.emplace(name, std::make_shared<DataModel>(*model));
        }
    }
    DataModelStore& operator=(const DataModelStore& other) {
        if (this != &other) {
            *this = DataModelStore(other);
        }
        return *this;
    }

    DataModel& add_model(const std::string& name, DataModel model) {
        return add_model(name, std::make_shared<DataModel>(std::move(model)));
    }

    /// Stores results that the caller goes on sharing.
    DataModel& add_model(const std::string& name,
                         std::shared_ptr<DataModel> model) {
        if (model == nullptr) {
            throw std::invalid_argument("add_model needs a model");
        }
        return *_models.insert_or_assign(name, std::move(model)).first->second;
    }

    /// The model, or nullptr when the store has none of that name.
    [[nodiscard]] std::shared_ptr<DataModel> find_model(
        const std::string& name) const {
        const auto iterator = _models.find(name);
        return iterator != _models.end() ? iterator->second : nullptr;
    }

    [[nodiscard]] DataModel& get_model(const std::string& name) {
        const auto iterator = _models.find(name);
        if (iterator == _models.end()) {
            throw std::out_of_range("Model does not exist");
        }

        return *iterator->second;
    }

    [[nodiscard]] const DataModel& get_model(const std::string& name) const {
        const auto iterator = _models.find(name);
        if (iterator == _models.end()) {
            throw std::out_of_range("Model does not exist");
        }

        return *iterator->second;
    }

    [[nodiscard]] bool has_model(const std::string& name) const noexcept {
        return _models.contains(name);
    }

    void remove_model(const std::string& name) { _models.erase(name); }

    [[nodiscard]] std::size_t size() const noexcept { return _models.size(); }

    [[nodiscard]] std::vector<std::string> model_names() const {
        std::vector<std::string> names;
        names.reserve(_models.size());
        for (const auto& [name, model] : _models) {
            (void)model;
            names.push_back(name);
        }

        return names;
    }

  private:
    std::unordered_map<std::string, std::shared_ptr<DataModel>> _models;
};

}  // namespace pycanha
