// nu=3 term of the non-SOC symmetric contraction, fp64, forward and first backward.
//
//   out[b,a] = sum_{k,Q} W[s(b),k,P(Q),a] * centre[b,c(Q)] * H[b,a,k,Q]
//   H[k,Q]   = sum_t Um[t,Q] C[k,t],   t = (l,m,g)
//   C[k,lmg] = sum_{f} B[kf,lm] x[f,g],  B[kf,lm] = sum_j A[kfj,l] x[j,m],
//   A[kfj,l] = sum_i U[ijfk] x[i,l]
// (exact reordering of "ijfk,lmgQ,bkQa,bail,bajm,bafg,bQ->ba"; only active spatial prefixes).
//
// Forward: one CTA of 256 threads per (b, a, k). Backward: one CTA per (b, a, k-group); it loops
// over the k of its group and accumulates dx and dcentre in shared memory. Thread tid owns C
// entries t = tid + 256*q, q=0..15, i.e. (lm = tid/16 + 16q, g = tid%16). Nothing is retained
// between forward and backward: backward recomputes C.
//
// C (and Cbar) live in shared memory padded to 17 doubles per lm row, so that reading row tid
// (C[tid][g]) does not put all threads of a warp on one bank.
#include <cuda_runtime.h>
#include <stdint.h>
#include <mutex>

#define NT 256
#define NS 16          // spatial and spin components (l <= 3)
#define NSS 256        // NS*NS
#define NT3 4096       // NS^3 spin triples
#define CPAD 4352      // NSS rows of 17

__device__ __forceinline__ int caddr(int t) { return t + (t >> 4); }   // (lm*16 + g) -> lm*17 + g

#include "nonsoc_tables.h"

// Build C[k, :] for this CTA into per-thread registers creg[16]; xs is x[b,a] in shared memory.
__device__ __forceinline__ void build_C(const Tables& T, int k, const double* xs, double* Af,
                                        double* Bf, double* creg) {
  const int tid = threadIdx.x;
#pragma unroll
  for (int q = 0; q < 16; ++q) creg[q] = 0.0;
  for (int fi = T.kf_ptr[k]; fi < T.kf_ptr[k + 1]; ++fi) {
    const int f = T.kf_f[fi];
    const int j0 = T.kfj_ptr[fi], nj = T.kfj_ptr[fi + 1] - j0;
    if (tid < nj * NS) {                       // A_f[jj, l]
      const int jj = tid / NS, l = tid % NS, r = j0 + jj;
      double s = 0.0;
      for (int p = T.kfji_ptr[r]; p < T.kfji_ptr[r + 1]; ++p) s += T.u_val[p] * xs[T.u_i[p] * NS + l];
      Af[jj * NS + l] = s;
    }
    __syncthreads();
    {                                          // B_f[l, m], tid = l*16 + m
      const int l = tid / NS, m = tid % NS;
      double s = 0.0;
      for (int jj = 0; jj < nj; ++jj) s += Af[jj * NS + l] * xs[T.kfj_j[j0 + jj] * NS + m];
      Bf[tid] = s;
    }
    __syncthreads();
    const double xfg = xs[f * NS + (tid % NS)];
#pragma unroll
    for (int q = 0; q < 16; ++q) creg[q] += Bf[(tid / NS) + 16 * q] * xfg;
    __syncthreads();                           // Af/Bf are reused by the next f
  }
}

__device__ __forceinline__ double block_sum(double v, double* red) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  double s = 0.0;
  if (threadIdx.x == 0)
    for (int w = 0; w < NT / 32; ++w) s += red[w];
  return s;                                    // valid in thread 0
}

__global__ void __launch_bounds__(NT) nonsoc_nu3_fwd_kernel(
    Tables T, const double* __restrict__ x, const double* __restrict__ W,
    const int64_t* __restrict__ species, const double* __restrict__ centre, int A, int K, int P,
    int NC, int Q, double* __restrict__ partial) {
  extern __shared__ double sm[];
  double* xs = sm;               // 256
  double* Af = xs + NSS;         // 256
  double* Bf = Af + NSS;         // 256
  double* C = Bf + NSS;          // CPAD
  double* red = C + CPAD;        // 8
  const int tid = threadIdx.x;
  const int k = blockIdx.x % K, ba = blockIdx.x / K, a = ba % A, b = ba / A;
  if (T.kf_ptr[k] == T.kf_ptr[k + 1]) {        // no spatial path for this k
    if (tid == 0) partial[(size_t)ba * K + k] = 0.0;
    return;
  }
  xs[tid] = x[(size_t)ba * NSS + tid];
  __syncthreads();
  double creg[16];
  build_C(T, k, xs, Af, Bf, creg);
#pragma unroll
  for (int q = 0; q < 16; ++q) C[caddr(tid + NT * q)] = creg[q];
  __syncthreads();
  const int64_t s = species[b];
  const double* Wk = W + ((size_t)s * K + k) * (size_t)P * A;
  const double* cb = centre + (size_t)b * NC;
  double acc = 0.0;
  for (int qi = tid; qi < Q; qi += NT) {
    double h = 0.0;
    for (int p = T.q_ptr[qi]; p < T.q_ptr[qi + 1]; ++p) h += T.q_val[p] * C[caddr(T.q_t[p])];
    acc += h * Wk[(size_t)T.w_index[qi] * A + a] * cb[T.c_index[qi]];
  }
  const double tot = block_sum(acc, red);
  if (tid == 0) partial[(size_t)ba * K + k] = tot;
}

// Backward. hb == 0 skips the work (finite inputs assumed; 0 * NaN is not propagated).
// CTA = (b, a, kg); it handles k = kg, kg + KG, ... < K. Writes, without global atomics,
//   dx_partial[b,a,kg,256], dc_partial[b,a,kg,NC], and dw_partial[b,a,k,P] for every k (zeros for
//   inactive k) when dw_partial != nullptr.
__global__ void __launch_bounds__(NT) nonsoc_nu3_bwd_kernel(
    Tables T, const double* __restrict__ x, const double* __restrict__ W,
    const int64_t* __restrict__ species, const double* __restrict__ centre,
    const double* __restrict__ grad_out, int A, int K, int KG, int P, int NC, int Q,
    double* __restrict__ dx_partial, double* __restrict__ dc_partial, double* __restrict__ dw_partial) {
  extern __shared__ double sm[];
  double* xs = sm;               // 256
  double* Af = xs + NSS;         // 256
  double* Bf = Af + NSS;         // 256
  double* Bb = Bf + NSS;         // 256  (Bbar)
  double* Ab = Bb + NSS;         // 256  (Abar)
  double* dxs = Ab + NSS;        // 256
  double* C = dxs + NSS;         // CPAD (C, then Cbar)
  double* Hs = C + CPAD;         // Q    (Hbar)
  double* dcs = Hs + Q;          // NC
  double* dws = dcs + NC;        // P
  const int tid = threadIdx.x;
  const int kg = blockIdx.x % KG, ba = blockIdx.x / KG, a = ba % A, b = ba / A;
  const bool want_w = dw_partial != nullptr;
  xs[tid] = x[(size_t)ba * NSS + tid];
  dxs[tid] = 0.0;
  for (int c = tid; c < NC; c += NT) dcs[c] = 0.0;
  const double hb = grad_out[ba];
  const int64_t s = species[b];
  const double* cb = centre + (size_t)b * NC;
  __syncthreads();
  for (int k = kg; k < K; k += KG) {
    double* dwk = want_w ? dw_partial + ((size_t)ba * K + k) * P : nullptr;
    if (T.kf_ptr[k] == T.kf_ptr[k + 1] || hb == 0.0) {   // uniform over the CTA
      if (want_w)
        for (int p = tid; p < P; p += NT) dwk[p] = 0.0;
      continue;
    }
    if (want_w)
      for (int p = tid; p < P; p += NT) dws[p] = 0.0;
    double creg[16];
    build_C(T, k, xs, Af, Bf, creg);           // ends with __syncthreads (also orders the dws zeroing)
#pragma unroll
    for (int q = 0; q < 16; ++q) C[caddr(tid + NT * q)] = creg[q];
    __syncthreads();
    const double* Wk = W + ((size_t)s * K + k) * (size_t)P * A;
    for (int qi = tid; qi < Q; qi += NT) {
      double h = 0.0;
      for (int p = T.q_ptr[qi]; p < T.q_ptr[qi + 1]; ++p) h += T.q_val[p] * C[caddr(T.q_t[p])];
      const int P_ = T.w_index[qi], c_ = T.c_index[qi];
      const double w = Wk[(size_t)P_ * A + a], v = cb[c_];
      atomicAdd(&dcs[c_], hb * w * h);
      if (want_w) atomicAdd(&dws[P_], hb * v * h);
      Hs[qi] = hb * w * v;                     // Hbar
    }
    __syncthreads();
    // Cbar[t] = sum_Q Um[t,Q] Hbar[Q], gathered per triple (no atomics). Every read of C finished
    // at the barrier above, so C can be overwritten directly.
#pragma unroll
    for (int q = 0; q < 16; ++q) {
      const int t = tid + NT * q;
      double s2 = 0.0;
      for (int p = T.t_ptr[t]; p < T.t_ptr[t + 1]; ++p) s2 += T.t_val[p] * Hs[T.t_q[p]];
      C[caddr(t)] = s2;
    }
    __syncthreads();
    for (int fi = T.kf_ptr[k]; fi < T.kf_ptr[k + 1]; ++fi) {
      const int f = T.kf_f[fi];
      const int j0 = T.kfj_ptr[fi], nj = T.kfj_ptr[fi + 1] - j0;
      if (tid < nj * NS) {                     // recompute A_f
        const int jj = tid / NS, l = tid % NS, r = j0 + jj;
        double sa = 0.0;
        for (int p = T.kfji_ptr[r]; p < T.kfji_ptr[r + 1]; ++p) sa += T.u_val[p] * xs[T.u_i[p] * NS + l];
        Af[jj * NS + l] = sa;
      }
      __syncthreads();
      {                                        // recompute B_f; Bbar_f[l,m] = sum_g Cbar[lm,g] x[f,g]
        const int l = tid / NS, m = tid % NS;
        double sb = 0.0;
        for (int jj = 0; jj < nj; ++jj) sb += Af[jj * NS + l] * xs[T.kfj_j[j0 + jj] * NS + m];
        Bf[tid] = sb;
        double sbb = 0.0;
        for (int g = 0; g < NS; ++g) sbb += C[tid * 17 + g] * xs[f * NS + g];
        Bb[tid] = sbb;
      }
      __syncthreads();
      {                                        // dx[f,g] += sum_lm Cbar[lm,g] B_f[lm]
        const int g = tid % NS, part = tid / NS;
        double sd = 0.0;
        for (int r = 0; r < NS; ++r) {
          const int lm = part * NS + r;
          sd += C[lm * 17 + g] * Bf[lm];
        }
        atomicAdd(&dxs[f * NS + g], sd);
      }
      if (tid < nj * NS) {                     // Abar[jj,l] = sum_m Bbar[l,m] x[j,m]; dx[j,m] += sum_l Bbar[l,m] A_f[jj,l]
        const int jj = tid / NS, r = tid % NS, j = T.kfj_j[j0 + jj];
        double sab = 0.0, sdx = 0.0;
        for (int mm = 0; mm < NS; ++mm) sab += Bb[r * NS + mm] * xs[j * NS + mm];        // r plays l
        for (int ll = 0; ll < NS; ++ll) sdx += Bb[ll * NS + r] * Af[jj * NS + ll];      // r plays m
        Ab[jj * NS + r] = sab;
        atomicAdd(&dxs[j * NS + r], sdx);
      }
      __syncthreads();
      if (tid < nj * NS) {                     // dx[i,l] += sum U[ijfk] Abar[jj,l]
        const int jj = tid / NS, l = tid % NS, rr = j0 + jj;
        for (int p = T.kfji_ptr[rr]; p < T.kfji_ptr[rr + 1]; ++p)
          atomicAdd(&dxs[T.u_i[p] * NS + l], T.u_val[p] * Ab[jj * NS + l]);
      }
      __syncthreads();
    }
    if (want_w)
      for (int p = tid; p < P; p += NT) dwk[p] = dws[p];
    __syncthreads();                           // dws/C/Hs are reused by the next k
  }
  __syncthreads();
  const size_t pg = (size_t)ba * KG + kg;
  dx_partial[pg * NSS + tid] = dxs[tid];
  for (int c = tid; c < NC; c += NT) dc_partial[pg * NC + c] = dcs[c];
}

// Raise the dynamic shared-memory limit of a kernel on the current device, once per device and
// size (high-water mark, never lowered). The mutex guards the cache against concurrent host threads.
template <typename Kernel>
static cudaError_t ensure_smem(Kernel kernel, size_t smem, size_t* cache) {
  int dev = 0;
  cudaError_t e = cudaGetDevice(&dev);
  if (e != cudaSuccess) return e;
  if (dev < 0 || dev >= 64) return cudaErrorInvalidDevice;
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  if (cache[dev] >= smem) return cudaSuccess;
  e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  if (e == cudaSuccess) cache[dev] = smem;
  return e;
}

extern "C" cudaError_t nonsoc_nu3_fwd_launch(Tables T, const double* x, const double* W, const int64_t* species,
                                             const double* centre, int B, int A, int K, int P, int NC, int Q,
                                             double* partial, cudaStream_t stream) {
  const size_t smem = (3 * NSS + CPAD + 8) * sizeof(double);   // 41 KB: below the 48 KB default
  const long grid = (long)B * A * K;
  if (grid > 0)
    nonsoc_nu3_fwd_kernel<<<(unsigned)grid, NT, smem, stream>>>(T, x, W, species, centre, A, K, P, NC, Q, partial);
  return cudaGetLastError();
}

extern "C" cudaError_t nonsoc_nu3_bwd_launch(Tables T, const double* x, const double* W, const int64_t* species,
                                             const double* centre, const double* grad_out, int B, int A, int K,
                                             int KG, int P, int NC, int Q, double* dx_partial, double* dc_partial,
                                             double* dw_partial, cudaStream_t stream) {
  static size_t cache[64] = {0};
  const size_t smem = (6 * NSS + CPAD + Q + NC + P) * sizeof(double);
  cudaError_t e = ensure_smem(nonsoc_nu3_bwd_kernel, smem, cache);
  if (e != cudaSuccess) return e;
  const long grid = (long)B * A * KG;
  if (grid > 0)
    nonsoc_nu3_bwd_kernel<<<(unsigned)grid, NT, smem, stream>>>(T, x, W, species, centre, grad_out, A, K, KG, P,
                                                                NC, Q, dx_partial, dc_partial, dw_partial);
  return cudaGetLastError();
}
