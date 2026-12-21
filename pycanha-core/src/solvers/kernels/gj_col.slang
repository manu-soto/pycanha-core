// Step 4 of block `k` of the in-place Gauss-Jordan inversion: the blocks of
// block column k, A_ik for i != k, become -A_ik P, P = A_kk already
// inverted. One workgroup per block i.

import dense_common;

struct Push {
    float* matrix;
    uint ld;
    uint k;
};

[[vk::push_constant]]
Push p;

groupshared float pivot[BLOCK][BLOCK + 1];
groupshared float tile[BLOCK][BLOCK + 1];

[shader("compute")]
[numthreads(256, 1, 1)]
void csMain(uint3 group: SV_GroupID, uint3 thread: SV_GroupThreadID) {
    uint i = group.x;
    if (i == p.k) {
        return;
    }
    uint tid = thread.x;
    uint rows = i * BLOCK;
    uint cols = p.k * BLOCK;
    for (uint q = 0; q < LOADS; ++q) {
        uint e = tid + THREADS * q;
        uint r = e % BLOCK;
        uint c = e / BLOCK;
        pivot[r][c] = p.matrix[at(cols + r, cols + c, p.ld)];
        tile[r][c] = p.matrix[at(rows + r, cols + c, p.ld)];
    }
    GroupMemoryBarrierWithGroupSync();

    uint tr = tid % SPAN;
    uint tc = tid / SPAN;
    float sum[4][4];
    for (uint a = 0; a < 4; ++a) {
        for (uint b = 0; b < 4; ++b) {
            sum[a][b] = 0.0;
        }
    }
    for (uint kk = 0; kk < BLOCK; ++kk) {
        for (uint a = 0; a < 4; ++a) {
            float left = tile[tr + SPAN * a][kk];
            for (uint b = 0; b < 4; ++b) {
                sum[a][b] += left * pivot[kk][tc + SPAN * b];
            }
        }
    }
    for (uint a = 0; a < 4; ++a) {
        for (uint b = 0; b < 4; ++b) {
            p.matrix[at(rows + tr + SPAN * a, cols + tc + SPAN * b, p.ld)] =
                -sum[a][b];
        }
    }
}
