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
// An exception thrown by `body` on a worker reaches the caller, as it would
// from the inline loop: no index is handed out after it, the workers finish
// the items they hold, and the first exception is rethrown once they have
// joined. (Left on a worker thread, it would end the whole process.)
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
    {
        std::vector<std::jthread> workers;
        workers.reserve(threads);
        for (unsigned worker = 0; worker < threads; ++worker) {
            workers.emplace_back([&] {
                try {
                    for (std::size_t index = next.fetch_add(1); index < count;
                         index = next.fetch_add(1)) {
                        body(index);
                    }
                } catch (...) {
                    next.store(count);
                    const std::scoped_lock lock(error_mutex);
                    if (!error) {
                        error = std::current_exception();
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
