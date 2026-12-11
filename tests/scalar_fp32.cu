// CUDA 4.2-compatible scalar FMA calibration. Compile for sm_20 and run in a generated local profile.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

enum { blocks = 276, threads = 256, iterations = 64, fmas_per_iteration = 64 };

__global__ void scalar_fma(float *result) {
    float acc = 0;
    // Keep the entire FMA group in PTX registers to avoid compiler-inserted moves.
#define FMA_STEP "fma.rn.f32 sum, sum, 0f3f800000, 0f3f800000;\n"
#define FMA_8 FMA_STEP FMA_STEP FMA_STEP FMA_STEP FMA_STEP FMA_STEP FMA_STEP FMA_STEP
#pragma unroll 1
    for (int i = 0; i < iterations; ++i) {
        asm volatile("{ .reg .f32 sum; mov.f32 sum, %1;\n"
                     FMA_8 FMA_8 FMA_8 FMA_8 FMA_8 FMA_8 FMA_8 FMA_8
                     "mov.f32 %0, sum; }" : "=f"(acc) : "f"(acc));
    }
#undef FMA_8
#undef FMA_STEP
    result[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}

int main() {
    std::vector<float> output(blocks * threads);
    float *device = 0;
    size_t bytes = output.size() * sizeof(float);
    if (cudaMalloc((void **)&device, bytes) != cudaSuccess) return 1;
    scalar_fma<<<blocks, threads>>>(device);
    if (cudaGetLastError() != cudaSuccess || cudaThreadSynchronize() != cudaSuccess ||
        cudaMemcpy(&output[0], device, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
    for (size_t i = 0; i < output.size(); ++i)
        if (output[i] != iterations * fmas_per_iteration) return 1;
    printf("Verified %llu scalar FP32 FLOPs\n", 2ULL * blocks * threads * iterations * fmas_per_iteration);
    return cudaThreadExit() != cudaSuccess;
}
