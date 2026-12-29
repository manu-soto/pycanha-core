// partial[s] = M[:, K_s] B[K_s, :] for the part s of the columns of M that
// workgroup (row block, s) takes: the first pass of X = M B for a square
// FP32 matrix M (the inverse) and up to 32 columns B. Workgroup (g, s)
// covers rows 64 g .. 64 g + 63 and the column blocks s, s + splits, ...;
// thread tid takes row tid % 64 and the columns tid / 64 + 4 m, m = 0..7.
// Reading M is the whole cost: each of its entries is read once, by
// consecutive threads at consecutive rows.

import dense_common;

struct Push {
    float* matrix;
    float* rhs;
    float* partial;
    uint ld;
    uint columns;
    uint splits;
    uint blocks;
};

[[vk::push_constant]]
Push p;

static const uint MAX_COLUMNS = 32;
static const uint GROUPS = THREADS / BLOCK;  // 4 column groups

groupshared float chunk[BLOCK][MAX_COLUMNS + 1];

[shader("compute")]
[numthreads(256, 1, 1)]
void csMain(uint3 group: SV_GroupID, uint3 thread: SV_GroupThreadID) {
    uint tid = thread.x;
    uint row = group.x * BLOCK + tid % BLOCK;
    uint first = tid / BLOCK;
    uint split = group.y;
    float sum[MAX_COLUMNS / GROUPS];
    for (uint m = 0; m < MAX_COLUMNS / GROUPS; ++m) {
        sum[m] = 0.0;
    }
    for (uint kb = split; kb < p.blocks; kb += p.splits) {
        for (uint e = tid; e < BLOCK * p.columns; e += THREADS) {
            chunk[e % BLOCK][e / BLOCK] =
                p.rhs[at(kb * BLOCK + e % BLOCK, e / BLOCK, p.ld)];
        }
        GroupMemoryBarrierWithGroupSync();
        for (uint kk = 0; kk < BLOCK; ++kk) {
            float value = p.matrix[at(row, kb * BLOCK + kk, p.ld)];
            for (uint m = 0; m < MAX_COLUMNS / GROUPS; ++m) {
                uint col = first + GROUPS * m;
                if (col < p.columns) {
                    sum[m] += value * chunk[kk][col];
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    for (uint m = 0; m < MAX_COLUMNS / GROUPS; ++m) {
        uint col = first + GROUPS * m;
        if (col < p.columns) {
            p.partial[(split * p.columns + col) * p.ld + row] = sum[m];
        }
    }
}
