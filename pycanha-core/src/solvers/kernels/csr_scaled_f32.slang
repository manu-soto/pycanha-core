// y[:, c] = K0 s[:, c] for up to 32 columns c, with K0 a sparse matrix in
// compressed rows (FP32 values, 32-bit indices) and s, y FP32, column major
// with leading dimension `ld`: the shared radiative products of a case set
// (s = 4 sigma T^3 .* x of each case, formed on the host). One workgroup per
// row: its 64 threads stride over the row's entries, each keeping a sum per
// column, and the sums are added in shared memory.

struct Push {
    float* values;
    uint* columns;
    uint* offsets;
    float* scaled;
    float* result;
    uint rows;
    uint ld;
    uint count;
    uint pad;
};

[[vk::push_constant]]
Push p;

static const uint THREADS = 64;
static const uint MAX_COLUMNS = 32;

groupshared float sums[THREADS][MAX_COLUMNS + 1];

[shader("compute")]
[numthreads(64, 1, 1)]
void csMain(uint3 group: SV_GroupID, uint3 thread: SV_GroupThreadID) {
    uint row = group.x;
    uint tid = thread.x;
    float sum[MAX_COLUMNS];
    [ForceUnroll]
    for (uint c = 0; c < MAX_COLUMNS; ++c) {
        sum[c] = 0.0;
    }
    uint last = p.offsets[row + 1];
    // Loops over the fixed MAX_COLUMNS, unrolled, so that the sums stay in
    // registers (a loop bounded by p.count would index them at run time).
    for (uint k = p.offsets[row] + tid; k < last; k += THREADS) {
        float value = p.values[k];
        uint col = p.columns[k];
        [ForceUnroll]
        for (uint c = 0; c < MAX_COLUMNS; ++c) {
            if (c < p.count) {
                sum[c] += value * p.scaled[c * p.ld + col];
            }
        }
    }
    [ForceUnroll]
    for (uint c = 0; c < MAX_COLUMNS; ++c) {
        sums[tid][c] = sum[c];
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint width = THREADS / 2; width > 0; width /= 2) {
        if (tid < width) {
            for (uint c = 0; c < p.count; ++c) {
                sums[tid][c] += sums[tid + width][c];
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid < p.count) {
        p.result[tid * p.ld + row] = sums[0][tid];
    }
}
