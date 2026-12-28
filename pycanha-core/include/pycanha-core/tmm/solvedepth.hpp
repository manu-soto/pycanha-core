#pragma once

namespace pycanha {

/// How many solves run on the model an object belongs to. It says so of the
/// object, not of its values: a copy, a moved object and an object that is
/// assigned other values are outside a solve.
class SolveDepth {
  public:
    SolveDepth() = default;
    SolveDepth(const SolveDepth& /*other*/) noexcept {}
    SolveDepth(SolveDepth&& /*other*/) noexcept {}
    SolveDepth& operator=(const SolveDepth& other) noexcept {
        if (this != &other) {
            _depth = 0;
        }
        return *this;
    }
    SolveDepth& operator=(SolveDepth&& /*other*/) noexcept {
        _depth = 0;
        return *this;
    }
    ~SolveDepth() = default;

    void enter() noexcept { ++_depth; }
    void leave() noexcept { _depth = _depth > 0 ? _depth - 1 : 0; }
    [[nodiscard]] bool solving() const noexcept { return _depth > 0; }

  private:
    int _depth = 0;
};

}  // namespace pycanha
