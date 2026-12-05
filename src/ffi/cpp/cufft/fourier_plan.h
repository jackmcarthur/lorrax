// Shared between fourier_plan.cu (the remap kernel) and fourier_plan_cuda_ffi.cc.
#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>

#include "../common/fourier_plan_common.h"

namespace lorrax_ffi::fourier_plan {

using lorrax_ffi::fourier_plan_common::RemapShape;

void launch_remap(const void* in, void* out, const RemapShape& sh, double sr, double si,
                  cudaStream_t stream);

}  // namespace lorrax_ffi::fourier_plan
