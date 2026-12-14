// transpose_inplace.h — Zero-allocation in-place square-tile CUDA transpose
// for float64 and complex128 (maps row-major (n x n) <-> col-major (n x n)).
#pragma once

#include <complex>
#include <cstdint>

#include <cuda_runtime.h>

namespace lorrax_ffi::cusolvermp {

cudaError_t transpose_inplace_square_f64(int64_t n, double* data, cudaStream_t stream);
cudaError_t transpose_inplace_square_c128(int64_t n, std::complex<double>* data, cudaStream_t stream);

template <typename T>
inline cudaError_t transpose_inplace_square(int64_t n, T* data, cudaStream_t stream);

template <>
inline cudaError_t transpose_inplace_square<double>(int64_t n, double* data, cudaStream_t stream) {
    return transpose_inplace_square_f64(n, data, stream);
}

template <>
inline cudaError_t transpose_inplace_square<std::complex<double>>(
    int64_t n, std::complex<double>* data, cudaStream_t stream) {
    return transpose_inplace_square_c128(n, data, stream);
}

}  // namespace lorrax_ffi::cusolvermp
