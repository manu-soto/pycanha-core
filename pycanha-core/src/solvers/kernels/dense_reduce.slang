// Second pass of X = M B (dense_apply): X(row, col) is the sum of the
// partial products of every split. One thread per entry of X.

import dense_common;

struct Push {
    float* partial;
    float* result;
    uint ld;
    uint columns;
    uint splits;
    uint pad;
};

[[vk::push_constant]]
Push p;

[shader("compute")]
[numthreads(256, 1, 1)]
void csMain(uint3 id: SV_DispatchThreadID) {
    uint index = id.x;
    if (index >= p.ld * p.columns) {
        return;
    }
    float sum = 0.0;
    for (uint s = 0; s < p.splits; ++s) {
        sum += p.partial[s * p.columns * p.ld + index];
    }
    p.result[index] = sum;
}
