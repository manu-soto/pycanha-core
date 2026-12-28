#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#include "pycanha-core/utils/threads.hpp"

namespace pycanha::utils {

// The workers for `tasks` independent tasks: the application threads, at most
// one per task.
[[nodiscard]] inline unsigned workers_for(std::size_t tasks) noexcept {
    return static_cast<unsigned>(
        std::min(static_cast<std::size_t>(application_threads()), tasks));
}

// Runs `body(index)` for every index in [0, count) across `threads` workers,
// handing indices out dynamically so uneven work items balance themselves.
//
// The caller is responsible for the only property that makes this safe and
// deterministic: every work item must write only its own output face, so which
// worker takes which index cannot change the result. `threads <= 1` runs the
// loop inline, which is what lets a test pin the worker count and show the
// result does not depend on it.
//
// An exception thrown by `body` reaches the caller, the same one whatever the
// worker count: no index is handed out after a failure, the workers finish the
// items they hold, and the exception of the lowest failing index is rethrown
// once they have joined. Indices are handed out in order, so that index was
// always reached.
template <typename Body>
void parallel_for_index(std::size_t count, unsigned threads, const Body& body) {
    if (count == 0) {
        return;
    }
    if (threads <= 1) {
        for (std::size_t index = 0; index < count; ++index) {
            body(index);
        }
        return;
    }
    std::atomic<std::size_t> next{0};
    std::mutex error_mutex;
    std::exception_ptr error;
    std::size_t error_index = count;
    {
        std::vector<std::jthread> workers;
        workers.reserve(threads);
        for (unsigned worker = 0; worker < threads; ++worker) {
            workers.emplace_back([&] {
                for (std::size_t index = next.fetch_add(1); index < count;
                     index = next.fetch_add(1)) {
                    try {
                        body(index);
                    } catch (...) {
                        next.store(count);
                        const std::scoped_lock lock(error_mutex);
                        if (index < error_index) {
                            error_index = index;
                            error = std::current_exception();
                        }
                    }
                }
            });
        }
    }
    if (error) {
        std::rethrow_exception(error);
    }
}

}  // namespace pycanha::utils
