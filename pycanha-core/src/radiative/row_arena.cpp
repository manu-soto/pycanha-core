#include "row_arena.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <memory>
#include <mutex>
#include <span>
#include <utility>

namespace pycanha::radiative::detail {

RowArena::Chunk::Chunk(std::size_t bytes)
    // Left uninitialised: the rows write every byte they use, and zeroing a
    // chunk here would fault all of its pages in on this thread.
    // NOLINTNEXTLINE(hicpp-avoid-c-arrays,cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
    : data(std::make_unique_for_overwrite<std::byte[]>(bytes)), size(bytes) {}

void* RowArena::bump(Chunk& chunk, std::size_t bytes,
                     std::size_t alignment) noexcept {
    const std::span<std::byte> storage(chunk.data.get(), chunk.size);
    std::size_t used = chunk.used.load(std::memory_order_relaxed);
    while (true) {
        if (used > chunk.size) {
            return nullptr;
        }
        void* start = storage.subspan(used).data();
        std::size_t space = chunk.size - used;
        if (std::align(alignment, bytes, start, space) == nullptr) {
            return nullptr;
        }
        // std::align moved `start` up and took the padding off `space`.
        const std::size_t end = chunk.size - space + bytes;
        if (chunk.used.compare_exchange_weak(used, end,
                                             std::memory_order_relaxed)) {
            return start;
        }
    }
}

RowArena::Chunk& RowArena::add_chunk(std::size_t bytes, std::size_t alignment) {
    const std::size_t size = std::max(_next_chunk, bytes + alignment);
    _chunks.push_back(std::make_unique<Chunk>(size));
    Chunk& chunk = *_chunks.back();
    _next_chunk =
        std::max(std::min(size, max_growth_chunk / 2) * 2, default_first_chunk);
    _current.store(&chunk, std::memory_order_release);
    return chunk;
}

void* RowArena::allocate(std::size_t bytes, std::size_t alignment) {
    bytes = std::max<std::size_t>(bytes, 1);
    Chunk* chunk = _current.load(std::memory_order_acquire);
    void* pointer = chunk != nullptr ? bump(*chunk, bytes, alignment) : nullptr;
    if (pointer == nullptr) {
        const std::scoped_lock lock(_grow);
        // Another worker may have added a chunk while this one waited.
        chunk = _current.load(std::memory_order_acquire);
        pointer = chunk != nullptr ? bump(*chunk, bytes, alignment) : nullptr;
        if (pointer == nullptr) {
            pointer = bump(add_chunk(bytes, alignment), bytes, alignment);
        }
    }
    _allocated.fetch_add(bytes, std::memory_order_relaxed);
    return pointer;
}

void RowArena::deallocate(void* pointer, std::size_t bytes) noexcept {
    if (pointer == nullptr) {
        return;
    }
    _abandoned.fetch_add(std::max<std::size_t>(bytes, 1),
                         std::memory_order_relaxed);
}

void RowArena::reserve(std::size_t bytes) {
    if (bytes == 0) {
        return;
    }
    const std::scoped_lock lock(_grow);
    const Chunk* chunk = _current.load(std::memory_order_acquire);
    if (chunk != nullptr &&
        chunk->size - std::min(chunk->size,
                               chunk->used.load(std::memory_order_relaxed)) >=
            bytes) {
        return;
    }
    _next_chunk = bytes;
    add_chunk(bytes, alignof(std::max_align_t));
}

bool RowArena::rewind() {
    const std::scoped_lock lock(_grow);
    if (live_bytes() != 0) {
        return false;
    }
    if (!_chunks.empty()) {
        const auto largest = std::ranges::max_element(
            _chunks, {},
            [](const std::unique_ptr<Chunk>& chunk) { return chunk->size; });
        std::swap(_chunks.front(), *largest);
        _chunks.resize(1);
        _chunks.front()->used.store(0, std::memory_order_relaxed);
        _current.store(_chunks.front().get(), std::memory_order_release);
    }
    _allocated.store(0, std::memory_order_relaxed);
    _abandoned.store(0, std::memory_order_relaxed);
    return true;
}

std::size_t RowArena::chunk_count() const {
    const std::scoped_lock lock(_grow);
    return _chunks.size();
}

std::size_t RowArena::reserved_bytes() const {
    const std::scoped_lock lock(_grow);
    std::size_t total = 0;
    for (const auto& chunk : _chunks) {
        total += chunk->size;
    }
    return total;
}

std::size_t RowArena::live_bytes() const noexcept {
    return _allocated.load(std::memory_order_relaxed) -
           _abandoned.load(std::memory_order_relaxed);
}

std::size_t RowArena::abandoned_bytes() const noexcept {
    return _abandoned.load(std::memory_order_relaxed);
}

}  // namespace pycanha::radiative::detail
