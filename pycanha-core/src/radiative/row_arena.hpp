#pragma once

// Storage for the many short rows the radiative assembly builds: one per
// face in an accumulator's tiled layout, and again one per face for the rows
// an assembly emits before they are packed into the result. Each of those
// rows used to be a heap block of its own, so a scene of 1e5 faces made and
// freed a few 1e5 blocks per trace. The frees ran one after another on the
// calling thread, and on Windows most of them gave pages back to the system
// (NtFreeVirtualMemory) — on large exchange traces and orbits a tenth of the
// wall time went there, and freeing on all workers was slower still, because
// the heap serialises the frees. A RowArena hands out the rows' storage from
// a few large chunks and gives back nothing until it is destroyed, rewound or
// replaced: the frees become a handful, whatever the face count.
//
// What is left after that is the system's own work on fresh memory: every
// page of a new chunk faults in on first touch, and every page goes back when
// the chunk is freed — about as much time as the rows' frees took. A scene
// traces again and again (each orbit position, each band) with rows of much
// the same size, so its arenas take their chunks from a ChunkPool the scene
// owns and give them back to it: from the second trace on, the rows land in
// memory that is already there.

#include <atomic>
#include <cstddef>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

namespace pycanha::radiative::detail {

// Memory blocks kept between the arenas of one owner (a scene). It keeps what
// comes back as long as it holds no more than the most that was ever out at
// once — one trace's worth — and frees the rest; everything goes with it.
class ChunkPool {
  public:
    struct Block {
        // NOLINTNEXTLINE(hicpp-avoid-c-arrays,cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        std::unique_ptr<std::byte[]> data;
        std::size_t size = 0;
    };

    ChunkPool() = default;
    ChunkPool(const ChunkPool&) = delete;
    ChunkPool& operator=(const ChunkPool&) = delete;
    ChunkPool(ChunkPool&&) = delete;
    ChunkPool& operator=(ChunkPool&&) = delete;
    ~ChunkPool() = default;

    // The smallest kept block of at least `bytes`, or a new one of `bytes`
    // (left uninitialised).
    [[nodiscard]] Block take(std::size_t bytes);
    void give(Block block) noexcept;

    [[nodiscard]] std::size_t kept_bytes() const;
    [[nodiscard]] std::size_t lent_bytes() const;

  private:
    mutable std::mutex _mutex;
    std::vector<Block> _kept;
    std::size_t _kept_bytes = 0;
    std::size_t _lent = 0;
    std::size_t _peak = 0;
};

// Thread-safe bump allocator over chunks it owns. A deallocation only counts
// the bytes as given up; the memory comes back when the arena is rewound or
// destroyed, so whatever was allocated from it must be gone by then. With a
// pool, its chunks come from the pool and go back to it.
class RowArena {
  public:
    // Size of the first chunk when nothing says otherwise; each later chunk
    // doubles the last up to `max_growth_chunk`.
    static constexpr std::size_t default_first_chunk = std::size_t{1} << 20U;
    static constexpr std::size_t max_growth_chunk = std::size_t{256} << 20U;
    // Room to reserve per container on top of its entries: its storage can
    // start up to an alignment past where the last one ended, and a checked
    // standard library takes a proxy per container (two while one is moved)
    // from its allocator. What goes unused is the end of the block, never
    // touched.
    static constexpr std::size_t container_slack = 64;

    RowArena() = default;
    explicit RowArena(ChunkPool* pool) noexcept : _pool(pool) {}
    RowArena(const RowArena&) = delete;
    RowArena& operator=(const RowArena&) = delete;
    RowArena(RowArena&&) = delete;
    RowArena& operator=(RowArena&&) = delete;
    ~RowArena();

    // Chunk sizes go up in steps of a sixteenth of a power of two, so that
    // traces of nearly the same size ask a pool for the same blocks.
    [[nodiscard]] static std::size_t chunk_size_for(std::size_t bytes) noexcept;

    // `bytes` aligned to `alignment` (a power of two). Throws std::bad_alloc
    // when a new chunk cannot be had.
    [[nodiscard]] void* allocate(std::size_t bytes, std::size_t alignment);
    void deallocate(const void* pointer, std::size_t bytes) noexcept;

    // Makes room for `bytes` more in one piece: a new chunk of that size is
    // made now if the current one cannot take them. A caller that knows its
    // total asks once and gets a single block, and an allocation failure
    // surfaces here rather than half-way through filling the rows.
    void reserve(std::size_t bytes);

    // Starts over in the largest chunk and frees the others. Refused (false,
    // nothing changes) while any allocation is still live.
    bool rewind();

    [[nodiscard]] std::size_t chunk_count() const;
    // Bytes of all chunks.
    [[nodiscard]] std::size_t reserved_bytes() const;
    // Bytes handed out and not given back.
    [[nodiscard]] std::size_t live_bytes() const noexcept;
    // Bytes given back since the last rewind, still held by the chunks.
    [[nodiscard]] std::size_t abandoned_bytes() const noexcept;

  private:
    struct Chunk {
        explicit Chunk(ChunkPool::Block from) noexcept
            : block(std::move(from)) {}

        ChunkPool::Block block;
        std::atomic<std::size_t> used{0};
    };

    [[nodiscard]] static void* bump(Chunk& chunk, std::size_t bytes,
                                    std::size_t alignment) noexcept;
    // Adds a chunk of at least `bytes` + `alignment`, which the caller makes
    // current. Called with `_grow` held.
    Chunk& add_chunk(std::size_t bytes, std::size_t alignment);
    // Hands a chunk's memory back: to the pool, or to the system.
    void release(std::unique_ptr<Chunk> chunk) noexcept;

    ChunkPool* _pool = nullptr;
    mutable std::mutex _grow;
    std::vector<std::unique_ptr<Chunk>> _chunks;
    std::atomic<Chunk*> _current{nullptr};
    std::size_t _next_chunk = default_first_chunk;
    std::atomic<std::size_t> _allocated{0};
    std::atomic<std::size_t> _abandoned{0};
};

// Allocator for containers whose storage comes from a RowArena; without an
// arena it is std::allocator, so a container that never names one behaves
// as before. Moves and swaps carry the arena along. A copy starts on the
// heap: it may outlive the arena of the original.
template <typename T>
class ArenaAllocator {
  public:
    using value_type = T;
    using propagate_on_container_copy_assignment = std::false_type;
    using propagate_on_container_move_assignment = std::true_type;
    using propagate_on_container_swap = std::true_type;
    using is_always_equal = std::false_type;

    ArenaAllocator() noexcept = default;
    explicit ArenaAllocator(RowArena* arena) noexcept : _arena(arena) {}
    template <typename U>
    // Implicit, as std::allocator's: a container rebinds its allocator.
    // cppcheck-suppress noExplicitConstructor
    // NOLINTNEXTLINE(google-explicit-constructor,hicpp-explicit-conversions)
    ArenaAllocator(const ArenaAllocator<U>& other) noexcept
        : _arena(other.arena()) {}

    [[nodiscard]] T* allocate(std::size_t count) {
        if (_arena == nullptr) {
            return std::allocator<T>{}.allocate(count);
        }
        if (count > max_count) {
            throw std::bad_array_new_length();
        }
        return static_cast<T*>(_arena->allocate(count * sizeof(T), alignof(T)));
    }

    void deallocate(T* pointer, std::size_t count) noexcept {
        if (_arena == nullptr) {
            std::allocator<T>{}.deallocate(pointer, count);
            return;
        }
        _arena->deallocate(pointer, count * sizeof(T));
    }

    [[nodiscard]] ArenaAllocator select_on_container_copy_construction()
        const noexcept {
        return ArenaAllocator();
    }

    [[nodiscard]] RowArena* arena() const noexcept { return _arena; }

    template <typename U>
    [[nodiscard]] bool operator==(
        const ArenaAllocator<U>& other) const noexcept {
        return _arena == other.arena();
    }

  private:
    static constexpr std::size_t max_count =
        std::numeric_limits<std::size_t>::max() / sizeof(T);

    RowArena* _arena = nullptr;
};

}  // namespace pycanha::radiative::detail
