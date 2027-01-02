// src/vision/encoder_gemm_lt.cuh - width-invariant single-pass cublasLt GEMM for chunked Qwen/Hy4 vision projections.
//
// Chunking patch rows changes the M passed to cuBLAS (e.g. 2048 or a remainder tail like 388 vs full 8580 / 16384 /
// 32640). On high-SM GPUs cublasGemmEx switches to Split-K when M*N tiles undersubscribe the SMs, changing FP32
// reduction order; across 27 BF16/FP16 layers those 1-ULP flips cascade into ~1% RMS output drift.
// Following prefill/gemm.cu (#132), each (device, dtype, N, K) shape pins one single-pass (split-K 1, reduction NONE)
// cublasLt algorithm chosen at full image width and verified bit-for-bit invariant across chunk and tail widths.
#pragma once

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <mutex>
#include <tuple>

#include "basalt/log.hpp"

namespace basalt::vision {
namespace detail {

constexpr int kVisPinRefM = 16384;   // 2048x2048 patches: data-parallel single-pass regime across SM counts
constexpr int kVisPinProbes[] = {4, 12, 64, 128, 256, 388, 512, 1024, 1920, 2048, 4096, 8580, 16384};
constexpr int kVisSameBitsSub[] = {4, 12, 64, 128, 256, 388, 512, 1024, 1920, 2048};
constexpr size_t kVisWidthCacheMax = 128;

__global__ void vis_pin_fill_bf16_k(uint16_t* p, size_t n, uint32_t seed) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        uint32_t h = ((uint32_t) i * 0x9E3779B1u) ^ seed;
        h ^= h >> 16;
        h *= 0x7FEB352Du;
        h ^= h >> 15;
        h *= 0x846CA68Bu;
        h ^= h >> 16;
        const float v = (float) (h >> 8) * (1.0f / 8388608.0f) - 1.0f;
        p[i] = __bfloat16_as_ushort(__float2bfloat16_rn(v));
    }
}

__global__ void vis_pin_fill_f32_k(float* p, size_t n, uint32_t seed) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        uint32_t h = ((uint32_t) i * 0x9E3779B1u) ^ seed;
        h ^= h >> 16;
        h *= 0x7FEB352Du;
        h ^= h >> 15;
        h *= 0x846CA68Bu;
        h ^= h >> 16;
        p[i] = (float) (h >> 8) * (1.0f / 8388608.0f) - 1.0f;
    }
}

__global__ void vis_pin_differ_k(const float* a, const float* b, size_t n, int* differ) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        if (__float_as_uint(a[i]) != __float_as_uint(b[i])) {
            atomicExch(differ, 1);
            return;
        }
    }
}

struct VisLtWidth {
    cublasLtMatrixLayout_t b = nullptr;
    cublasLtMatrixLayout_t c = nullptr;
    bool ok = false;
    size_t need_ws = 0;
};

struct VisLtShape {
    bool tried = false;
    bool ok = false;
    bool warned = false;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr;
    cublasLtMatmulAlgo_t algo{};
    size_t need_ws = 0;
    std::map<int, VisLtWidth> widths;
};

inline std::mutex& vis_lt_mutex() {
    static std::mutex mu;
    return mu;
}

inline std::map<std::tuple<int, int, int, int>, VisLtShape>& vis_lt_shapes() {
    static std::map<std::tuple<int, int, int, int>, VisLtShape> shapes;
    return shapes;
}

inline bool vis_lt_is_single_pass(const cublasLtMatmulAlgo_t& algo) {
    int sk = 0, red = -1;
    size_t ret = 0;
    return cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof sk, &ret) ==
               CUBLAS_STATUS_SUCCESS &&
           sk == 1 &&
           cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof red, &ret) ==
               CUBLAS_STATUS_SUCCESS &&
           red == (int) CUBLASLT_REDUCTION_SCHEME_NONE;
}

inline bool vis_lt_valid_at_probes(cublasLtHandle_t lt, cublasLtMatmulDesc_t op, cublasLtMatrixLayout_t a,
                                   const cublasLtMatmulAlgo_t& algo, cudaDataType_t dt, int N, int K, size_t ws_bytes) {
    for (int m : kVisPinProbes) {
        cublasLtMatrixLayout_t bt = nullptr, ct = nullptr;
        cublasLtMatmulHeuristicResult_t chk{};
        const bool ok = cublasLtMatrixLayoutCreate(&bt, dt, (uint64_t) K, (uint64_t) m, K) == CUBLAS_STATUS_SUCCESS &&
                        cublasLtMatrixLayoutCreate(&ct, CUDA_R_32F, (uint64_t) N, (uint64_t) m, N) == CUBLAS_STATUS_SUCCESS &&
                        cublasLtMatmulAlgoCheck(lt, op, a, bt, ct, ct, &algo, &chk) == CUBLAS_STATUS_SUCCESS &&
                        chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= ws_bytes;
        if (bt) cublasLtMatrixLayoutDestroy(bt);
        if (ct) cublasLtMatrixLayoutDestroy(ct);
        if (!ok) return false;
    }
    return true;
}

inline bool vis_lt_same_bits_one(cublasLtHandle_t lt, cublasLtMatmulDesc_t op, cublasLtMatrixLayout_t a,
                                 const cublasLtMatmulAlgo_t& algo, cudaDataType_t dt, int N, int K, int test_m,
                                 const void* W, const void* X, float* Y0, float* Y1, void* ws, size_t ws_bytes,
                                 int* differ, cudaStream_t s) {
    const float one = 1.f, zero = 0.f;
    const size_t elem = dt == CUDA_R_32F ? 4 : 2;
    auto run = [&](int m, const void* x, float* y) {
        cublasLtMatrixLayout_t bt = nullptr, ct = nullptr;
        const bool ok = cublasLtMatrixLayoutCreate(&bt, dt, (uint64_t) K, (uint64_t) m, K) == CUBLAS_STATUS_SUCCESS &&
                        cublasLtMatrixLayoutCreate(&ct, CUDA_R_32F, (uint64_t) N, (uint64_t) m, N) == CUBLAS_STATUS_SUCCESS &&
                        cublasLtMatmul(lt, op, &one, W, a, x, bt, &zero, y, ct, y, ct, &algo, ws, ws_bytes, s) ==
                            CUBLAS_STATUS_SUCCESS;
        if (bt) cublasLtMatrixLayoutDestroy(bt);
        if (ct) cublasLtMatrixLayoutDestroy(ct);
        return ok;
    };
    if (!run(test_m, X, Y0) || cudaMemsetAsync(differ, 0, sizeof(int), s) != cudaSuccess) return false;
    for (int sub : kVisSameBitsSub) {
        if (sub >= test_m) break;
        const int r0 = test_m - sub >= 8 ? 8 : 0;
        const void* xsub = static_cast<const uint8_t*>(X) + (size_t) r0 * (size_t) K * elem;
        if (!run(sub, xsub, Y1)) return false;
        vis_pin_differ_k<<<256, 256, 0, s>>>(Y0 + (size_t) r0 * (size_t) N, Y1, (size_t) sub * (size_t) N, differ);
    }
    int h = 1;
    return cudaMemcpyAsync(&h, differ, sizeof h, cudaMemcpyDeviceToHost, s) == cudaSuccess &&
           cudaStreamSynchronize(s) == cudaSuccess && h == 0;
}

// Returns the index of the first candidate whose outputs are bit-identical across chunk/tail widths,
// -1 if none passes, or -2 if the device has no free room for the temporary probe buffers.
inline int vis_lt_first_same_bits(cublasLtHandle_t lt, cublasLtMatmulDesc_t op, cublasLtMatrixLayout_t a,
                                  const cublasLtMatmulHeuristicResult_t* cands, int count, cudaDataType_t dt, int N,
                                  int K) {
    auto align256 = [](size_t v) { return (v + 255u) & ~(size_t) 255u; };
    const size_t elem = dt == CUDA_R_32F ? 4 : 2;
    size_t max_ws = 0;
    for (int i = 0; i < count; ++i) max_ws = std::max(max_ws, cands[i].workspaceSize);
    const size_t wb = align256((size_t) N * (size_t) K * elem);

    // Prefer 4096 rows so the check spans across high-SM wave boundaries (e.g. 170 SMs on RTX 5090); fall back on tight VRAM.
    uint8_t* mem = nullptr;
    int test_m = 0;
    size_t xb = 0, y0b = 0, y1b = 0;
    for (int tm : {4096, 2048, 512}) {
        int max_sub = 0;
        for (int sub : kVisSameBitsSub)
            if (sub < tm) max_sub = sub;
        if (max_sub <= 0) continue;
        const size_t try_xb = align256((size_t) tm * (size_t) K * elem);
        const size_t try_y0b = align256((size_t) tm * (size_t) N * 4);
        const size_t try_y1b = align256((size_t) max_sub * (size_t) N * 4);
        const size_t total = wb + try_xb + try_y0b + try_y1b + 256u + align256(max_ws);
        if (cudaMalloc((void**) &mem, total) == cudaSuccess) {
            test_m = tm;
            xb = try_xb;
            y0b = try_y0b;
            y1b = try_y1b;
            break;
        }
        (void) cudaGetLastError();
    }
    if (!mem) return -2;

    int found = -2;
    cudaStream_t s = nullptr;
    if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess) {
        void* W = mem;
        void* X = mem + wb;
        float* Y0 = reinterpret_cast<float*>(mem + wb + xb);
        float* Y1 = reinterpret_cast<float*>(mem + wb + xb + y0b);
        int* differ = reinterpret_cast<int*>(mem + wb + xb + y0b + y1b);
        void* wsp = max_ws > 0 ? (mem + wb + xb + y0b + y1b + 256u) : nullptr;
        if (dt == CUDA_R_32F) {
            vis_pin_fill_f32_k<<<256, 256, 0, s>>>(static_cast<float*>(W), (size_t) N * (size_t) K, 0x5EEDu);
            vis_pin_fill_f32_k<<<256, 256, 0, s>>>(static_cast<float*>(X), (size_t) test_m * (size_t) K, 0xC0FFEEu);
        } else {
            vis_pin_fill_bf16_k<<<256, 256, 0, s>>>(static_cast<uint16_t*>(W), (size_t) N * (size_t) K, 0x5EEDu);
            vis_pin_fill_bf16_k<<<256, 256, 0, s>>>(static_cast<uint16_t*>(X), (size_t) test_m * (size_t) K, 0xC0FFEEu);
        }
        found = -1;
        for (int i = 0; i < count && found == -1; ++i)
            if (vis_lt_same_bits_one(lt, op, a, cands[i].algo, dt, N, K, test_m, W, X, Y0, Y1, wsp, max_ws, differ, s))
                found = i;
        (void) cudaStreamSynchronize(s);
        cudaStreamDestroy(s);
    }
    cudaFree(mem);
    (void) cudaGetLastError();
    return found;
}

inline VisLtShape& vis_lt_shape_locked(int device, cublasLtHandle_t lt, cudaDataType_t dt, int N, int K,
                                       size_t ws_bytes) {
    VisLtShape& sh = vis_lt_shapes()[std::make_tuple(device, (int) dt, N, K)];
    if (sh.tried) return sh;
    sh.tried = true;

    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    bool ok = cublasLtMatmulDescCreate(&sh.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(sh.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta) ==
                  CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(sh.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb) ==
                  CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutCreate(&sh.a, dt, (uint64_t) K, (uint64_t) N, K) == CUBLAS_STATUS_SUCCESS;

    cublasLtMatrixLayout_t b_ref = nullptr, c_ref = nullptr;
    ok = ok &&
         cublasLtMatrixLayoutCreate(&b_ref, dt, (uint64_t) K, (uint64_t) kVisPinRefM, K) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatrixLayoutCreate(&c_ref, CUDA_R_32F, (uint64_t) N, (uint64_t) kVisPinRefM, N) ==
             CUBLAS_STATUS_SUCCESS;

    // Plain array rather than std::vector: NVCC 13.0 ICEs compiling std::vector<cublasLtMatmulHeuristicResult_t>.
    cublasLtMatmulHeuristicResult_t rs[16]{};
    int count = 0;
    auto collect = [&](size_t cap_ws) {
        if (!ok || count > 0) return;
        cublasLtMatmulPreference_t pref = nullptr;
        int got = 0;
        if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &cap_ws,
                                                 sizeof cap_ws) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulAlgoGetHeuristic(lt, sh.op, sh.a, b_ref, c_ref, c_ref, pref, 16, rs, &got) ==
                CUBLAS_STATUS_SUCCESS) {
            for (int i = 0; i < got && i < 16; ++i) {
                if (rs[i].state == CUBLAS_STATUS_SUCCESS && rs[i].workspaceSize <= ws_bytes &&
                    vis_lt_is_single_pass(rs[i].algo) &&
                    vis_lt_valid_at_probes(lt, sh.op, sh.a, rs[i].algo, dt, N, K, ws_bytes))
                    rs[count++] = rs[i];
            }
        }
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
    };
    collect(ws_bytes);
    if (count == 0 && ws_bytes > 0) collect(0);
    if (b_ref) cublasLtMatrixLayoutDestroy(b_ref);
    if (c_ref) cublasLtMatrixLayoutDestroy(c_ref);

    ok = ok && count > 0;
    if (ok) {
        const int same = vis_lt_first_same_bits(lt, sh.op, sh.a, rs, count, dt, N, K);
        if (same == -1)
            basalt::log::warn("basalt vision",
                              "encoder gemm: no single-pass algorithm kept %d x %d bits identical across chunk widths; "
                              "using heuristic's first single-pass candidate",
                              N, K);
        else if (same == -2)
            basalt::log::warn("basalt vision",
                              "encoder gemm: no free VRAM to verify %d x %d chunk-width invariance; "
                              "using heuristic's first single-pass candidate",
                              N, K);
        const cublasLtMatmulHeuristicResult_t& pick = rs[same > 0 ? same : 0];
        sh.algo = pick.algo;
        sh.need_ws = pick.workspaceSize;
    } else {
        basalt::log::warn("basalt vision",
                          "encoder gemm: no single-pass algorithm for %d x %d across chunk widths; "
                          "falling back to cublasGemmEx",
                          N, K);
    }
    sh.ok = ok;
    (void) cudaGetLastError();
    return sh;
}

// Runs Y[M][N] = X[M][K] . W[N][K]^T using the pinned width-invariant algorithm for (device, dt, N, K).
// Returns true if cublasLtMatmul was invoked (with its status in `status`), or false if the caller should fall back to
// cublasGemmEx.
inline bool vis_lt_gemm(int device, cublasLtHandle_t lt, cudaDataType_t dt, const void* W, const void* X, float* Y,
                        int M, int N, int K, void* ws, size_t ws_bytes, cudaStream_t stream, cublasStatus_t& status) {
    status = CUBLAS_STATUS_SUCCESS;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool transient = false;
    {
        std::lock_guard<std::mutex> lk(vis_lt_mutex());
        VisLtShape& sh = vis_lt_shape_locked(device, lt, dt, N, K, ws_bytes);
        if (!sh.ok) return false;
        op = sh.op;
        a = sh.a;
        algo = sh.algo;
        if (const auto it = sh.widths.find(M); it != sh.widths.end()) {
            if (!it->second.ok || it->second.need_ws > ws_bytes) return false;
            b = it->second.b;
            c = it->second.c;
        } else if (sh.widths.size() < kVisWidthCacheMax) {
            VisLtWidth w{};
            if (cublasLtMatrixLayoutCreate(&w.b, dt, (uint64_t) K, (uint64_t) M, K) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatrixLayoutCreate(&w.c, CUDA_R_32F, (uint64_t) N, (uint64_t) M, N) == CUBLAS_STATUS_SUCCESS) {
                cublasLtMatmulHeuristicResult_t chk{};
                if (cublasLtMatmulAlgoCheck(lt, op, a, w.b, w.c, w.c, &algo, &chk) == CUBLAS_STATUS_SUCCESS &&
                    chk.state == CUBLAS_STATUS_SUCCESS) {
                    w.ok = true;
                    w.need_ws = chk.workspaceSize;
                }
            }
            if (!w.ok) {
                if (w.b) cublasLtMatrixLayoutDestroy(w.b);
                if (w.c) cublasLtMatrixLayoutDestroy(w.c);
                w.b = nullptr;
                w.c = nullptr;
                (void) cudaGetLastError();
                if (!sh.warned) {
                    sh.warned = true;
                    basalt::log::warn("basalt vision",
                                      "encoder gemm: pinned algorithm rejected width %d for %d x %d; falling back to "
                                      "cublasGemmEx",
                                      M, N, K);
                }
            }
            sh.widths.emplace(M, w);
            if (!w.ok || w.need_ws > ws_bytes) return false;
            b = w.b;
            c = w.c;
        } else {
            transient = true;
        }
    }
    if (transient) {
        cublasLtMatmulHeuristicResult_t chk{};
        const bool ok = cublasLtMatrixLayoutCreate(&b, dt, (uint64_t) K, (uint64_t) M, K) == CUBLAS_STATUS_SUCCESS &&
                        cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, (uint64_t) N, (uint64_t) M, N) ==
                            CUBLAS_STATUS_SUCCESS &&
                        cublasLtMatmulAlgoCheck(lt, op, a, b, c, c, &algo, &chk) == CUBLAS_STATUS_SUCCESS &&
                        chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= ws_bytes;
        if (!ok) {
            if (b) cublasLtMatrixLayoutDestroy(b);
            if (c) cublasLtMatrixLayoutDestroy(c);
            (void) cudaGetLastError();
            return false;
        }
    }
    const float one = 1.f, zero = 0.f;
    status = cublasLtMatmul(lt, op, &one, W, a, X, b, &zero, Y, c, Y, c, &algo, ws, ws_bytes, stream);
    if (transient) {
        cublasLtMatrixLayoutDestroy(b);
        cublasLtMatrixLayoutDestroy(c);
    }
    return true;
}

}  // namespace detail
}  // namespace basalt::vision
