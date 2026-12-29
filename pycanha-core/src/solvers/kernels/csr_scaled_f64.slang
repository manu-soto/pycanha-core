// csr_scaled_f32 in FP64 (values, scaled vectors, sums and results): the
// shared radiative products that enter the Newton residuals of a case set.
// Needs a device with shaderFloat64; the products are bound by memory, so
// the low FP64 rate of consumer GPUs costs little.

struct Push {
    double* values;
    uint* columns;
    uint* offsets;
    double* scaled;
    double* result;
    uint rows;
    uint ld;
    uint count;
    uint pad;
};

[[vk::push_constant]]
Push p;

static const uint THREADS = 64;
static const uint MAX_COLUMNS = 32;

groupshared double sums[THREADS][MAX_COLUMNS + 1];

[shader("compute")]
[numthreads(64, 1, 1)]
void csMain(uint3 group: SV_GroupID, uint3 thread: SV_GroupThreadID) {
    uint row = group.x;
    uint tid = thread.x;
    double sum[MAX_COLUMNS];
    [ForceUnroll]
    for (uint c = 0; c < MAX_COLUMNS; ++c) {
        sum[c] = 0.0;
    }
    uint last = p.offsets[row + 1];
    // Loops over the fixed MAX_COLUMNS, unrolled, so that the sums stay in
    // registers (a loop bounded by p.count would index them at run time).
    for (uint k = p.offsets[row] + tid; k < last; k += THREADS) {
        double value = p.values[k];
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
