// Step 1 of block `k` of the in-place Gauss-Jordan inversion: the diagonal
// block A_kk is replaced by its inverse, by the scalar sweep without row
// exchanges (one workgroup). Its smallest pivot in magnitude is written to
// pivots[k], so the host can refuse a matrix that needs row exchanges.

import dense_common;

struct Push {
    float* matrix;
    float* pivots;
    uint ld;
    uint k;
};

[[vk::push_constant]]
Push p;

groupshared float block[BLOCK][BLOCK + 1];

[shader("compute")]
[numthreads(256, 1, 1)]
void csMain(uint3 thread: SV_GroupThreadID) {
    uint tid = thread.x;
    uint first = p.k * BLOCK;
    for (uint q = 0; q < LOADS; ++q) {
        uint e = tid + THREADS * q;
        block[e % BLOCK][e / BLOCK] =
            p.matrix[at(first + e % BLOCK, first + e / BLOCK, p.ld)];
    }
    GroupMemoryBarrierWithGroupSync();

    float smallest = 3.4e38;
    float values[LOADS];
    for (uint s = 0; s < BLOCK; ++s) {
        float pivot = block[s][s];
        smallest = min(smallest, abs(pivot));
        float inverse = 1.0 / pivot;
        for (uint q = 0; q < LOADS; ++q) {
            uint e = tid + THREADS * q;
            uint row = e % BLOCK;
            uint col = e / BLOCK;
            float value = block[row][col];
            if (row == s && col == s) {
                value = inverse;
            } else if (row == s) {
                value = value * inverse;
            } else if (col == s) {
                value = -value * inverse;
            } else {
                value = value - block[row][s] * block[s][col] * inverse;
            }
            values[q] = value;
        }
        GroupMemoryBarrierWithGroupSync();
        for (uint q = 0; q < LOADS; ++q) {
            uint e = tid + THREADS * q;
            block[e % BLOCK][e / BLOCK] = values[q];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    for (uint q = 0; q < LOADS; ++q) {
        uint e = tid + THREADS * q;
        p.matrix[at(first + e % BLOCK, first + e / BLOCK, p.ld)] =
            block[e % BLOCK][e / BLOCK];
    }
    if (tid == 0) {
        p.pivots[p.k] = smallest;
    }
}
