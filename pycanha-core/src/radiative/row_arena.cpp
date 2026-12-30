#include "row_arena.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <span>
#include <utility>

namespace pycanha::radiative::detail {

namespace {

// Left uninitialised: the rows write every byte they use, and zeroing a block
// here would fault all of its pages in on this thread.
[[nodiscard]] ChunkPool::Block fresh_block(std::size_t bytes) {
    // NOLINTNEXTLINE(hicpp-avoid-c-arrays,cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
    return {.data = std::make_unique_for_overwrite<std::byte[]>(bytes),
            .size = bytes};
}

}  // namespace

ChunkPool::Block ChunkPool::take(std::size_t bytes) {
    {
        const std::scoped_lock lock(_mutex);
        // The smallest block that holds `bytes`; one too small never wins.
        const auto best =
            std::ranges::min_element(_kept, {}, [bytes](const Block& block) {
                return block.size >= bytes
                           ? block.size
                           : std::numeric_limits<std::size_t>::max();
            });
        if (best != _kept.end() && best->size >= bytes) {
            Block block = std::move(*best);
            *best = std::move(_kept.back());
            _kept.pop_back();
            _kept_bytes -= block.size;
            _lent += block.size;
            _peak = std::max(_peak, _lent);
            return block;
        }
    }
    Block block = fresh_block(bytes);
    const std::scoped_lock lock(_mutex);
    _lent += block.size;
    _peak = std::max(_peak, _lent);
    return block;
}

void ChunkPool::give(Block block) noexcept {
    if (block.data == nullptr) {
        return;
    }
    try {
        const std::scoped_lock lock(_mutex);
        const std::size_t size = block.size;
        _lent -= std::min(_lent, size);
        if (_kept_bytes + size <= _peak) {
            _kept.push_back(std::move(block));
            _kept_bytes += size;
        }
    } catch (...) {  // NOLINT(bugprone-empty-catch)
        // Not kept: the block is freed with the argument.
    }
}

std::size_t ChunkPool::kept_bytes() const {
    const std::scoped_lock lock(_mutex);
    return _kept_bytes;
}

std::size_t ChunkPool::lent_bytes() const {
    const std::scoped_lock lock(_mutex);
    return _lent;
}

RowArena::~RowArena() {
    for (std::unique_ptr<Chunk>& chunk : _chunks) {
        release(std::move(chunk));
    }
}

std::size_t RowArena::chunk_size_for(std::size_t bytes) noexcept {
    constexpr std::size_t page = 4096;
    if (bytes <= page) {
        return page;
    }
    // 2^width is the smallest power of two that holds `bytes`.
    const auto width = static_cast<unsigned>(std::bit_width(bytes - 1));
    const std::size_t step = std::max(std::size_t{1} << (width - 4U), page);
    return (bytes + step - 1) / step * step;
}

void* RowArena::bump(Chunk& chunk, std::size_t bytes,
                     std::size_t alignment) noexcept {
    const std::size_t size = chunk.block.size;
    const std::span<std::byte> storage(chunk.block.data.get(), size);
    std::size_t used = chunk.used.load(std::memory_order_relaxed);
    while (true) {
        if (used > size) {
            return nullptr;
        }
        void* start = storage.subspan(used).data();
        std::size_t space = size - used;
        if (std::align(alignment, bytes, start, space) == nullptr) {
            return nullptr;
        }
        // std::align moved `start` up and took the padding off `space`.
        const std::size_t end = size - space + bytes;
        if (chunk.used.compare_exchange_weak(used, end,
                                             std::memory_order_relaxed)) {
            return start;
        }
    }
}

RowArena::Chunk& RowArena::add_chunk(std::size_t bytes, std::size_t alignment) {
    const std::size_t size =
        chunk_size_for(std::max(_next_chunk, bytes + alignment));
    // Room first, so that nothing taken from the pool can be dropped.
    _chunks.reserve(_chunks.size() + 1);
    auto chunk = std::make_unique<Chunk>(ChunkPool::Block{});
    chunk->block = _pool != nullptr ? _pool->take(size) : fresh_block(size);
    _chunks.push_back(std::move(chunk));
    Chunk& added = *_chunks.back();
    _next_chunk =
        std::max(std::min(size, max_growth_chunk / 2) * 2, default_first_chunk);
    return added;
}

void RowArena::release(std::unique_ptr<Chunk> chunk) noexcept {
    if (chunk != nullptr && _pool != nullptr) {
        _pool->give(std::move(chunk->block));
    }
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
            // This block is cut before the others can see the chunk: they
            // take from the current one without the lock, and could use up
            // a chunk already current before the block it was made for.
            Chunk& added = add_chunk(bytes, alignment);
            pointer = bump(added, bytes, alignment);
            _current.store(&added, std::memory_order_release);
        }
    }
    _allocated.fetch_add(bytes, std::memory_order_relaxed);
    return pointer;
}

void RowArena::deallocate(const void* pointer, std::size_t bytes) noexcept {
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
        chunk->block.size -
                std::min(chunk->block.size,
                         chunk->used.load(std::memory_order_relaxed)) >=
            bytes) {
        return;
    }
    _next_chunk = bytes;
    _current.store(&add_chunk(bytes, alignof(std::max_align_t)),
                   std::memory_order_release);
}

bool RowArena::rewind() {
    const std::scoped_lock lock(_grow);
    if (live_bytes() != 0) {
        return false;
    }
    if (!_chunks.empty()) {
        const auto largest = std::ranges::max_element(
            _chunks, {}, [](const std::unique_ptr<Chunk>& chunk) {
                return chunk->block.size;
            });
        std::swap(_chunks.front(), *largest);
        for (std::size_t index = 1; index < _chunks.size(); ++index) {
            release(std::move(_chunks[index]));
        }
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
    return std::accumulate(
        _chunks.begin(), _chunks.end(), std::size_t{0},
        [](std::size_t total, const std::unique_ptr<Chunk>& chunk) {
            return total + chunk->block.size;
        });
}

std::size_t RowArena::live_bytes() const noexcept {
    return _allocated.load(std::memory_order_relaxed) -
           _abandoned.load(std::memory_order_relaxed);
}

std::size_t RowArena::abandoned_bytes() const noexcept {
    return _abandoned.load(std::memory_order_relaxed);
}

}  // namespace pycanha::radiative::detail
