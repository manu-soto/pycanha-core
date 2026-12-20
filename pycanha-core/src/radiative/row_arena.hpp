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

#include <atomic>
#include <cstddef>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <type_traits>
#include <vector>

namespace pycanha::radiative::detail {

// Thread-safe bump allocator over chunks it owns. A deallocation only counts
// the bytes as given up; the memory comes back when the arena is rewound or
// destroyed, so whatever was allocated from it must be gone by then.
class RowArena {
  public:
    // Size of the first chunk when nothing says otherwise; each later chunk
    // doubles the last up to `max_growth_chunk`.
    static constexpr std::size_t default_first_chunk = std::size_t{1} << 20U;
    static constexpr std::size_t max_growth_chunk = std::size_t{256} << 20U;

    RowArena() = default;
    RowArena(const RowArena&) = delete;
    RowArena& operator=(const RowArena&) = delete;
    RowArena(RowArena&&) = delete;
    RowArena& operator=(RowArena&&) = delete;
    ~RowArena() = default;

    // `bytes` aligned to `alignment` (a power of two). Throws std::bad_alloc
    // when a new chunk cannot be had.
    [[nodiscard]] void* allocate(std::size_t bytes, std::size_t alignment);
    void deallocate(void* pointer, std::size_t bytes) noexcept;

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
        explicit Chunk(std::size_t bytes);

        // NOLINTNEXTLINE(hicpp-avoid-c-arrays,cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        std::unique_ptr<std::byte[]> data;
        std::size_t size = 0;
        std::atomic<std::size_t> used{0};
    };

    [[nodiscard]] static void* bump(Chunk& chunk, std::size_t bytes,
                                    std::size_t alignment) noexcept;
    // Adds a chunk of at least `bytes` + `alignment` and makes it current.
    // Called with `_grow` held.
    Chunk& add_chunk(std::size_t bytes, std::size_t alignment);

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
