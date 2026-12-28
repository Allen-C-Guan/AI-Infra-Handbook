// N contiguous output rows, 37 FP32 features, non-negative int32 CSR with valid indices.
// Exactly 128 threads, no atomics. Use launch.cu with a selected SM90 device.
#ifndef PITCH
#define PITCH 40
#endif
static_assert(PITCH>=37);
constexpr int F = 37;
__device__ __forceinline__ float2 partial(const int* __restrict__ src,
    const float* __restrict__ weight, const float* __restrict__ x,
    int begin, int end, int step, int lane) {
    float2 z = {0.0f, 0.0f};
    #pragma unroll 1
    for (int e = begin; e < end; e += step) {
        const float* row = x + (long long)src[e] * F;
        float w = weight[e];
        z.x = fmaf(row[lane], w, z.x);
        if (lane < 5) z.y = fmaf(row[lane + 32], w, z.y);
    }
    return z;
}
extern "C" __global__ void four_rows(const int* offsets, const int* src,
    const float* weight, const float* x, float* out, int n) {
    int lane = threadIdx.x % 32;
    int r = 4 * blockIdx.x + threadIdx.x / 32;
    if (r >= n) return;
    auto z = partial(src, weight, x, offsets[r], offsets[r+1], 1, lane);
    float* y = out + (long long)r * F;
    y[lane] = z.x;
    if (lane < 5) y[lane+32] = z.y;
}
extern "C" __global__ void four_teams(const int* offsets, const int* src,
    const float* weight, const float* x, float* out, int n) {
    __shared__ float part[4][PITCH];
    int lane = threadIdx.x % 32, team = threadIdx.x / 32;
    int r = blockIdx.x;
    if (r >= n) return; // uniform across this block
    auto z = partial(src, weight, x, offsets[r]+team, offsets[r+1], 4, lane);
    part[team][lane] = z.x;
    if (lane < 5) part[team][lane+32] = z.y;
    __syncthreads();
    if (team == 0) {
        float* y = out + (long long)r * F;
        float a = 0, b = 0;
        #pragma unroll
        for (int j=0; j<4; ++j) {
            a += part[j][lane];
            if (lane < 5) b += part[j][lane+32];
        }
        y[lane] = a;
        if (lane < 5) y[lane+32] = b;
    }
}
