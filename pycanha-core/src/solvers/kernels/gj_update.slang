// Step 3 of block `k` of the in-place Gauss-Jordan inversion: every block
// outside block row and column k, A_ij, becomes A_ij - A_ik A_kj, with A_kj
// already multiplied by the inverted pivot block (step 2) and A_ik still as
// it was (step 4 follows). One workgroup per block (i, j); this step holds
// nearly all the arithmetic of the inversion.

import dense_common;

struct Push {
    float* matrix;
    uint ld;
    uint k;
};

[[vk::push_constant]]
Push p;

groupshared float left[BLOCK][BLOCK + 1];
groupshared float right[BLOCK][BLOCK + 1];

[shader("compute")]
[numthreads(256, 1, 1)]
void csMain(uint3 group: SV_GroupID, uint3 thread: SV_GroupThreadID) {
    uint i = group.x;
    uint j = group.y;
    if (i == p.k || j == p.k) {
        return;
    }
    uint tid = thread.x;
    uint rows = i * BLOCK;
    uint cols = j * BLOCK;
    uint middle = p.k * BLOCK;
    for (uint q = 0; q < LOADS; ++q) {
        uint e = tid + THREADS * q;
        uint r = e % BLOCK;
        uint c = e / BLOCK;
        left[r][c] = p.matrix[at(rows + r, middle + c, p.ld)];
        right[r][c] = p.matrix[at(middle + r, cols + c, p.ld)];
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
        float lhs[4];
        float rhs[4];
        for (uint a = 0; a < 4; ++a) {
            lhs[a] = left[tr + SPAN * a][kk];
            rhs[a] = right[kk][tc + SPAN * a];
        }
        for (uint a = 0; a < 4; ++a) {
            for (uint b = 0; b < 4; ++b) {
                sum[a][b] += lhs[a] * rhs[b];
            }
        }
    }
    for (uint a = 0; a < 4; ++a) {
        for (uint b = 0; b < 4; ++b) {
            uint offset = at(rows + tr + SPAN * a, cols + tc + SPAN * b, p.ld);
            p.matrix[offset] = p.matrix[offset] - sum[a][b];
        }
    }
}
