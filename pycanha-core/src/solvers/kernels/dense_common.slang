// Shared by the dense kernels of the solvers: the matrix is FP32, column
// major with leading dimension `ld`, its size a whole number of 64 x 64
// blocks (the host pads it with an identity). Buffers are reached through
// device addresses in the push constants. A workgroup of 256 threads works
// on one 64 x 64 block: for loads, element e = tid + 256 q of a block is at
// row e % 64, column e / 64 (consecutive threads read consecutive rows of a
// column); for results, thread tid holds rows tid % 16 + 16 a and columns
// tid / 16 + 16 b, a, b = 0..3.

module dense_common;

public static const uint BLOCK = 64;
public static const uint THREADS = 256;
public static const uint LOADS = BLOCK * BLOCK / THREADS;  // 16
public static const uint SPAN = 16;                         // THREADS / 16

// Offset of element (row, col) in a column-major matrix.
public uint at(uint row, uint col, uint ld) {
    return col * ld + row;
}
