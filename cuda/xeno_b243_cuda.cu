/* xeno_b243_cuda.cu — XENO-B243 Fixed-Rate Ternary CUDA GEMV for DGX Spark (GB10 sm_121)
 *
 * Exact wire format of xeno_b243.c (v2):
 *   - 1 group = 32 bytes x 5 digit planes = 160 ternary weights in {-1, 0, +1} (1.60 bpp)
 *   - Encoder: t = sum_{n=0..4} d_n * 3^(4-n),  b = (t * 256 + 242) / 243
 *   - Decoder: q_0 = b, d_n = (3*q_n) >> 8, q_{n+1} = (3*q_n) & 255
 *   - GPU optimization: 1,280-byte LUT243 (256 x 5 trits) loaded into __shared__,
 *     1 warp (32 lanes) per row, contiguous 32-wide activation slices per plane,
 *     zero multiplications (branchless add/sub via signed trit), warp __shfl_down_sync.
 *
 * Zero external dependencies. Compatible with CUDA 12.4 .. 13.x.
 */
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CUDA_CHECK(call) do {                                                \
    cudaError_t _err = (call);                                               \
    if (_err != cudaSuccess) {                                               \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",                         \
                __FILE__, __LINE__, cudaGetErrorString(_err));               \
        exit(1);                                                             \
    }                                                                        \
} while (0)

#define B243_GROUP 160u

__constant__ int8_t d_lut243[256][5];
static int8_t h_lut243[256][5];

static inline float u32_to_f32(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f32_to_u32(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
__host__ __device__ static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static inline uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = f32_to_u32(x);
    if ((u & 0x7F800000u) == 0x7F800000u) return (uint16_t)(u >> 16);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static uint64_t g_rng = 0x243F6A8885A308D3ULL;
static uint64_t rng_next(void) {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void init_and_selftest_b243(void) {
    for (int b = 0; b < 256; ++b) {
        uint32_t q = (uint32_t)b;
        for (int nd = 0; nd < 5; ++nd) {
            uint32_t d = (q * 3u) >> 8;
            q = (q * 3u) & 255u;
            h_lut243[b][nd] = (int8_t)((int)d - 1);
        }
    }
    /* Verify all 243 canonical base-3 codes round-trip bit-exact */
    for (uint32_t t = 0; t < 243u; ++t) {
        uint32_t tmp = t;
        int8_t want[5];
        for (int nd = 4; nd >= 0; --nd) {
            want[nd] = (int8_t)((int)(tmp % 3u) - 1);
            tmp /= 3u;
        }
        uint8_t byte = (uint8_t)((t * 256u + 242u) / 243u);
        for (int nd = 0; nd < 5; ++nd) {
            if (h_lut243[byte][nd] != want[nd]) {
                fprintf(stderr, "B243 self-test FAIL at t=%u byte=%u nd=%d\n", t, byte, nd);
                exit(1);
            }
        }
    }
    CUDA_CHECK(cudaMemcpyToSymbol(d_lut243, h_lut243, sizeof(h_lut243)));
    printf("[PASS] XENO-B243 243/243 canonical byte codes verified bit-exact\n");
}

static void pack_b243_row(const uint8_t *trits, size_t cols, uint8_t *out) {
    size_t o = 0;
    for (size_t g = 0; g < cols; g += B243_GROUP) {
        for (uint32_t j = 0; j < 32u; ++j) {
            uint32_t t = 0u;
            for (uint32_t nd = 0; nd < 5u; ++nd) t = t * 3u + trits[g + nd * 32u + j];
            out[o + j] = (uint8_t)((t * 256u + 242u) / 243u);
        }
        o += 32u;
    }
}

__global__ void k_bf16_gemv_ref(float *__restrict__ out,
                                const uint16_t *__restrict__ w,
                                const float *__restrict__ x,
                                int rows, int cols) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const uint16_t *wr = w + (size_t)row * (size_t)cols;
    float acc = 0.0f;
    for (int c = lane; c < cols; c += 32) acc += bf16_to_f32(wr[c]) * x[c];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) out[row] = acc;
}

/* 1 warp (32 lanes) per row; 1 byte/lane covers 5 contiguous 32-wide activation planes. */
__global__ void k_b243_gemv(float *__restrict__ out,
                            const uint8_t *__restrict__ packed,
                            const float *__restrict__ row_scales,
                            const float *__restrict__ x,
                            int rows, int cols) {
    __shared__ int8_t s_lut[256][5];
    for (int i = threadIdx.x; i < 256 * 5; i += blockDim.x) {
        s_lut[i / 5][i % 5] = d_lut243[i / 5][i % 5];
    }
    __syncthreads();

    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;

    int n_groups = cols / (int)B243_GROUP;
    const uint8_t *rp = packed + (size_t)row * (size_t)n_groups * 32u;
    float acc = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
        uint8_t byte = rp[g * 32 + lane];
        const float *xg = x + g * (int)B243_GROUP + lane;
        #pragma unroll
        for (int nd = 0; nd < 5; ++nd) {
            int8_t t = s_lut[byte][nd];
            float a = xg[nd * 32];
            acc += (t > 0) ? a : ((t < 0) ? -a : 0.0f);
        }
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) out[row] = acc * row_scales[row];
}

static void run_shape(int rows, int cols, int iters) {
    int n_groups = cols / (int)B243_GROUP;
    size_t packed_bytes = (size_t)rows * (size_t)n_groups * 32u;
    size_t bf16_bytes = (size_t)rows * (size_t)cols * sizeof(uint16_t);

    uint8_t *packed = nullptr;
    uint16_t *w_bf16 = nullptr;
    float *scales = nullptr, *x = nullptr, *y_b243 = nullptr, *y_ref = nullptr;
    CUDA_CHECK(cudaMallocManaged(&packed, packed_bytes));
    CUDA_CHECK(cudaMallocManaged(&w_bf16, bf16_bytes));
    CUDA_CHECK(cudaMallocManaged(&scales, (size_t)rows * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&x, (size_t)cols * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&y_b243, (size_t)rows * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&y_ref, (size_t)rows * sizeof(float)));

    uint8_t *trits = (uint8_t *)malloc((size_t)cols);
    for (int c = 0; c < cols; ++c) x[c] = 0.05f * (float)((c % 31) - 15);
    for (int r = 0; r < rows; ++r) {
        float sc = 0.01f + 0.002f * (float)(r & 7);
        scales[r] = sc;
        for (int c = 0; c < cols; ++c) {
            uint8_t tr = (uint8_t)(rng_next() % 3u);
            trits[c] = tr;
            w_bf16[(size_t)r * (size_t)cols + (size_t)c] = f32_to_bf16_rn(((float)tr - 1.0f) * sc);
        }
        pack_b243_row(trits, (size_t)cols, packed + (size_t)r * (size_t)n_groups * 32u);
    }
    free(trits);

    int tpb = 256, wpb = tpb / 32;
    int grid = (rows + wpb - 1) / wpb;
    k_b243_gemv<<<grid, tpb>>>(y_b243, packed, scales, x, rows, cols);
    k_bf16_gemv_ref<<<grid, tpb>>>(y_ref, w_bf16, x, rows, cols);
    CUDA_CHECK(cudaDeviceSynchronize());

    double max_err = 0.0;
    for (int r = 0; r < rows; ++r) {
        double e = fabs((double)y_b243[r] - (double)y_ref[r]);
        if (e > max_err) max_err = e;
    }

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    float ms_b243 = 0.0f, ms_bf16 = 0.0f;

    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i) k_bf16_gemv_ref<<<grid, tpb>>>(y_ref, w_bf16, x, rows, cols);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    CUDA_CHECK(cudaEventElapsedTime(&ms_bf16, ev0, ev1));
    ms_bf16 /= (float)iters;

    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i) k_b243_gemv<<<grid, tpb>>>(y_b243, packed, scales, x, rows, cols);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    CUDA_CHECK(cudaEventElapsedTime(&ms_b243, ev0, ev1));
    ms_b243 /= (float)iters;

    double bf16_gbs = (double)bf16_bytes / ((double)ms_bf16 * 1e6);
    double eff_gbs  = (double)bf16_bytes / ((double)ms_b243 * 1e6);
    double raw_gbs  = (double)packed_bytes / ((double)ms_b243 * 1e6);
    printf("[SHAPE %dx%d] BF16=%.3fms (%.1f GB/s) | B243=%.3fms (%.1f raw-GB/s, %.1f eff-GB/s, %.2fx, ratio=%.3f, err=%.2e)\n",
           rows, cols, ms_bf16, bf16_gbs, ms_b243, raw_gbs, eff_gbs,
           ms_bf16 / ms_b243, (double)packed_bytes / (double)bf16_bytes, max_err);
    if (max_err > 1e-2) { fprintf(stderr, "PARITY FAIL err=%.3e\n", max_err); exit(1); }

    CUDA_CHECK(cudaEventDestroy(ev0)); CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(packed)); CUDA_CHECK(cudaFree(w_bf16));
    CUDA_CHECK(cudaFree(scales)); CUDA_CHECK(cudaFree(x));
    CUDA_CHECK(cudaFree(y_b243)); CUDA_CHECK(cudaFree(y_ref));
}

int main(void) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("=== XENO-B243 CUDA (DGX Spark / Blackwell, 1.60 bpp Ternary) ===\n");
    printf("GPU: %s | sm_%d%d | SMs=%d | mem=%.1f GiB\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    init_and_selftest_b243();
    run_shape(4096, 4160, 200);
    run_shape(8192, 8160, 100);
    run_shape(16384, 8160, 50);
    printf("XENO-B243-CUDA: ALL CHECKS PASS\n");
    return 0;
}
