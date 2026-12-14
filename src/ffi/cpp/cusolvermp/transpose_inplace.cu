// transpose_inplace.cu — Bank-conflict-free shared-memory tiled (32x32 + 1 pad)
// in-place square-matrix transpose for float64 and complex128.
//
// Each thread block processes either one diagonal tile (r == c) in-place or one
// strictly disjoint off-diagonal pair (r, c) <-> (c, r) with r < c, using an
// exact bijective folded 2-D grid (zero wasted blocks, zero sqrt/64-bit div).
// All global element offsets use int64_t so n > 46340 never overflows int32_t.

#include "transpose_inplace.h"

#include <complex>
#include <cstdint>
#include <cuda_runtime.h>

namespace lorrax_ffi::cusolvermp {
namespace {

constexpr int kTileDim = 32;
constexpr int kBlockRows = 8;

struct C128Pair {
    double x;
    double y;
};

static_assert(sizeof(std::complex<double>) == sizeof(double2),
              "std::complex<double> must match double2 size");
static_assert(sizeof(std::complex<double>) == sizeof(C128Pair),
              "std::complex<double> must match C128Pair size");

// Exact bijection from a rectangular 2-D launch grid onto all upper-triangle
// tile pairs (r, c) with 0 <= r <= c < num_tiles:
//   - num_tiles odd  (2k + 1): grid = (num_tiles, k + 1)
//   - num_tiles even (2k):     grid = (num_tiles + 1, k)
__device__ __forceinline__ void decode_upper_tile(int num_tiles, int& r, int& c) {
    const int gx = static_cast<int>(blockIdx.x);
    const int gy = static_cast<int>(blockIdx.y);
    if ((num_tiles & 1) != 0) {
        if (gy <= gx) {
            r = gy;
            c = gx;
        } else {
            r = num_tiles - gy;
            c = num_tiles - 1 - gx;
        }
    } else {
        if (gx < num_tiles && gy <= gx) {
            r = gy;
            c = gx;
        } else if (gx == num_tiles) {
            const int half = num_tiles >> 1;
            r = half + gy;
            c = r;
        } else {
            r = num_tiles - 1 - gy;
            c = num_tiles - 1 - gx;
        }
    }
}

template <typename T>
__global__ void transpose_inplace_square_kernel(T* data, int64_t n, int num_tiles) {
    // +1 column pad eliminates shared-memory bank conflicts for both 8-byte
    // (double, 16-lane half-warp) and 16-byte (double2, 8-lane quarter-warp)
    // transactions across Ampere/Hopper/Blackwell 32-bank SMEM.
    __shared__ T tileA[kTileDim][kTileDim + 1];
    __shared__ T tileB[kTileDim][kTileDim + 1];

    int r = 0;
    int c = 0;
    decode_upper_tile(num_tiles, r, c);

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int64_t rowA = static_cast<int64_t>(r) * kTileDim;
    const int64_t colA = static_cast<int64_t>(c) * kTileDim;

    if (r == c) {
        if (rowA + kTileDim <= n) {
#pragma unroll
            for (int k = 0; k < kTileDim; k += kBlockRows) {
                tileA[ty + k][tx] = data[(rowA + ty + k) * n + (colA + tx)];
            }
            __syncthreads();
#pragma unroll
            for (int k = 0; k < kTileDim; k += kBlockRows) {
                data[(rowA + ty + k) * n + (colA + tx)] = tileA[tx][ty + k];
            }
        } else {
#pragma unroll
            for (int k = 0; k < kTileDim; k += kBlockRows) {
                const int64_t y = rowA + ty + k;
                const int64_t x = colA + tx;
                if (y < n && x < n) {
                    tileA[ty + k][tx] = data[y * n + x];
                }
            }
            __syncthreads();
#pragma unroll
            for (int k = 0; k < kTileDim; k += kBlockRows) {
                const int64_t y = rowA + ty + k;
                const int64_t x = colA + tx;
                if (y < n && x < n) {
                    data[y * n + x] = tileA[tx][ty + k];
                }
            }
        }
        return;
    }

    // Off-diagonal pair: tile A at (rowA, colA) <-> tile B at (colA, rowA).
    // Since r < c, colA + kTileDim <= n guarantees both tiles are strictly interior.
    if (colA + kTileDim <= n) {
#pragma unroll
        for (int k = 0; k < kTileDim; k += kBlockRows) {
            tileA[ty + k][tx] = data[(rowA + ty + k) * n + (colA + tx)];
            tileB[ty + k][tx] = data[(colA + ty + k) * n + (rowA + tx)];
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kTileDim; k += kBlockRows) {
            data[(rowA + ty + k) * n + (colA + tx)] = tileB[tx][ty + k];
            data[(colA + ty + k) * n + (rowA + tx)] = tileA[tx][ty + k];
        }
    } else {
#pragma unroll
        for (int k = 0; k < kTileDim; k += kBlockRows) {
            const int64_t yA = rowA + ty + k;
            const int64_t xA = colA + tx;
            if (yA < n && xA < n) {
                tileA[ty + k][tx] = data[yA * n + xA];
            }
            const int64_t yB = colA + ty + k;
            const int64_t xB = rowA + tx;
            if (yB < n && xB < n) {
                tileB[ty + k][tx] = data[yB * n + xB];
            }
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kTileDim; k += kBlockRows) {
            const int64_t yA = rowA + ty + k;
            const int64_t xA = colA + tx;
            if (yA < n && xA < n) {
                data[yA * n + xA] = tileB[tx][ty + k];
            }
            const int64_t yB = colA + ty + k;
            const int64_t xB = rowA + tx;
            if (yB < n && xB < n) {
                data[yB * n + xB] = tileA[tx][ty + k];
            }
        }
    }
}

template <typename T>
cudaError_t launch_transpose_inplace(int64_t n, T* data, cudaStream_t stream) {
    if (n < 0) return cudaErrorInvalidValue;
    if (n <= 1) return cudaSuccess;
    if (data == nullptr) return cudaErrorInvalidValue;
    const int64_t tiles64 = (n + kTileDim - 1) / kTileDim;
    // Grid y extent is ceil(tiles / 2) <= 65535 (supports n up to ~4.19e6).
    const int64_t grid_x = ((tiles64 & 1) != 0) ? tiles64 : (tiles64 + 1);
    const int64_t grid_y = ((tiles64 & 1) != 0) ? ((tiles64 + 1) >> 1) : (tiles64 >> 1);
    if (tiles64 > 2147483647LL || grid_y > 65535LL) return cudaErrorInvalidConfiguration;
    const dim3 block(kTileDim, kBlockRows, 1);
    const dim3 grid(static_cast<unsigned int>(grid_x),
                    static_cast<unsigned int>(grid_y), 1);
    transpose_inplace_square_kernel<T><<<grid, block, 0, stream>>>(
        data, n, static_cast<int>(tiles64));
    return cudaGetLastError();
}

}  // namespace

cudaError_t transpose_inplace_square_f64(int64_t n, double* data, cudaStream_t stream) {
    return launch_transpose_inplace<double>(n, data, stream);
}

cudaError_t transpose_inplace_square_c128(int64_t n, std::complex<double>* data,
                                          cudaStream_t stream) {
    // Use 16-byte aligned double2 for single-instruction LDG.E.128/STG.E.128 on
    // XLA/CUDA buffers; fall back to 8-byte aligned C128Pair if ever misaligned.
    if ((reinterpret_cast<uintptr_t>(data) & uintptr_t(15)) == 0) {
        return launch_transpose_inplace<double2>(
            n, reinterpret_cast<double2*>(data), stream);
    }
    return launch_transpose_inplace<C128Pair>(
        n, reinterpret_cast<C128Pair*>(data), stream);
}

}  // namespace lorrax_ffi::cusolvermp
