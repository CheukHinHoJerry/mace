#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <algorithm>

#include "nonsoc_tables.h"

extern "C" cudaError_t nonsoc_nu3_fwd_launch(Tables T, const double* x, const double* W, const int64_t* species,
                                             const double* centre, int B, int A, int K, int P, int NC, int Q,
                                             double* partial, cudaStream_t stream);
extern "C" cudaError_t nonsoc_nu3_bwd_launch(Tables T, const double* x, const double* W, const int64_t* species,
                                             const double* centre, const double* grad_out, int B, int A, int K,
                                             int KG, int P, int NC, int Q, double* dx_partial, double* dc_partial,
                                             double* dw_partial, cudaStream_t stream);

// Table index ranges (w_index < P, c_index < NC, u_i < 16, ...) are validated once on the host when
// the tables are built (nonsoc_ext.device_tables); here only counts, dtypes, devices and shapes.
static Tables make_tables(const std::vector<torch::Tensor>& t, const torch::Device& dev, int K) {
  TORCH_CHECK(t.size() == NONSOC_N_TABLES, "expected ", NONSOC_N_TABLES, " table tensors, got ", t.size());
  for (const auto& a : t)
    TORCH_CHECK(a.is_cuda() && a.device() == dev && a.is_contiguous() && a.dim() == 1,
                "tables must be contiguous 1-D CUDA tensors on the device of x");
  auto I = [&](int n) { TORCH_CHECK(t[n].scalar_type() == torch::kInt32, "table ", n, " must be int32"); return t[n].data_ptr<int>(); };
  auto D = [&](int n) { TORCH_CHECK(t[n].scalar_type() == torch::kFloat64, "table ", n, " must be float64"); return t[n].data_ptr<double>(); };
  TORCH_CHECK(t[0].size(0) == K + 1, "kf_ptr must have K+1 entries (K from W)");
  TORCH_CHECK(t[2].size(0) == t[1].size(0) + 1 && t[4].size(0) == t[3].size(0) + 1, "spatial prefix tables inconsistent");
  TORCH_CHECK(t[5].size(0) == t[6].size(0), "u_i/u_val size mismatch");
  TORCH_CHECK(t[7].size(0) == t[13].size(0) + 1 && t[13].size(0) == t[14].size(0), "Q tables inconsistent");
  TORCH_CHECK(t[8].size(0) == t[9].size(0) && t[11].size(0) == t[12].size(0) && t[8].size(0) == t[11].size(0),
              "spin CSR tables inconsistent");
  TORCH_CHECK(t[10].size(0) == 4097, "t_ptr must have 4097 entries");
  TORCH_CHECK(t[16].size(0) == t[13].size(0) && t[18].size(0) == t[13].size(0) && t[15].size(0) >= 1 &&
              t[17].size(0) >= 1, "owner tables inconsistent");
  TORCH_CHECK(t[19].size(0) == (t[13].size(0) + 31) / 32 + 1 && t[22].size(0) == t[13].size(0) &&
              t[20].size(0) == t[21].size(0) && t[20].size(0) % 32 == 0, "SELL tables by Q inconsistent");
  TORCH_CHECK(t[23].size(0) == 4096 / 32 + 1 && t[24].size(0) == t[25].size(0) && t[24].size(0) % 32 == 0 &&
              t[26].size(0) == 4096,
              "SELL tables by triple inconsistent");
  return Tables{I(0), I(1), I(2), I(3), I(4), I(5), D(6), I(7), I(8), D(9), I(10), I(11), D(12), I(13), I(14),
                I(15), I(16), I(17), I(18), I(19), I(20), D(21), I(22), I(23), I(24), D(25), I(26),
                (int)t[15].size(0) - 1, (int)t[17].size(0) - 1};
}

static void check(const torch::Tensor& x, const torch::Tensor& W, const torch::Tensor& species, const torch::Tensor& centre) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat64 && x.is_contiguous() && x.dim() == 4 && x.size(2) == 16 && x.size(3) == 16,
              "x must be contiguous CUDA float64 [B,A,16,16]");
  const auto dev = x.device();
  TORCH_CHECK(W.device() == dev && W.dtype() == torch::kFloat64 && W.is_contiguous() && W.dim() == 4,
              "W must be contiguous float64 [E,K,P,A] on the device of x");
  TORCH_CHECK(species.device() == dev && species.dtype() == torch::kInt64 && species.is_contiguous() && species.dim() == 1 &&
              species.size(0) == x.size(0), "species must be int64 [B] on the device of x");
  TORCH_CHECK(centre.device() == dev && centre.dtype() == torch::kFloat64 && centre.is_contiguous() && centre.dim() == 2 &&
              centre.size(0) == x.size(0), "centre must be float64 [B,NC] on the device of x");
  TORCH_CHECK(W.size(3) == x.size(1), "channel mismatch between W and x");
  TORCH_CHECK(x.size(1) > 0 && W.size(0) > 0 && W.size(1) > 0 && W.size(2) > 0 && centre.size(1) > 0,
              "A, E, K, P and NC must be positive");
  TORCH_CHECK(x.size(0) * x.size(1) * W.size(1) < (int64_t)INT32_MAX, "B*A*K must fit in int32");
}

// returns partial[B, A, K]
torch::Tensor nu3_forward(torch::Tensor x, torch::Tensor W, torch::Tensor species, torch::Tensor centre,
                          std::vector<torch::Tensor> tables) {
  check(x, W, species, centre);
  const c10::cuda::CUDAGuard guard(x.device());
  const int B = x.size(0), A = x.size(1), K = W.size(1), P = W.size(2), NC = centre.size(1);
  const Tables T = make_tables(tables, x.device(), K);
  const int Q = tables[13].size(0);
  TORCH_CHECK(T.ncq <= NC && T.pq <= P, "tables reference more centre columns / weight rows than given");
  const auto Wp = W.permute({0, 1, 3, 2}).contiguous();   // [E,K,A,P]: one contiguous row per (k, channel)
  auto partial = torch::empty({B, A, K}, x.options());
  C10_CUDA_CHECK(nonsoc_nu3_fwd_launch(T, x.data_ptr<double>(), Wp.data_ptr<double>(), species.data_ptr<int64_t>(),
                                       centre.data_ptr<double>(), B, A, K, P, NC, Q, partial.data_ptr<double>(),
                                       c10::cuda::getCurrentCUDAStream().stream()));
  return partial;
}

// Number of k groups in the backward: enough CTAs for about 4 per SM, no more (kg_override > 0 forces it).
static int k_groups(long BA, int K, int kg_override) {
  if (kg_override > 0) return std::min(kg_override, K);
  int dev = 0, sms = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  const long want = 4L * sms;
  const long kg = BA > 0 ? (want + BA - 1) / BA : 1;
  return (int)std::max(1L, std::min<long>(kg, K));
}

// returns {dx_partial[B,A,KG,256], dc_partial[B,A,KG,NC], dw_partial[B,A,K,P] or empty}
std::vector<torch::Tensor> nu3_backward(torch::Tensor x, torch::Tensor W, torch::Tensor species, torch::Tensor centre,
                                        torch::Tensor grad_out, std::vector<torch::Tensor> tables, bool want_w,
                                        int64_t kg_override) {
  check(x, W, species, centre);
  const c10::cuda::CUDAGuard guard(x.device());
  const int B = x.size(0), A = x.size(1), K = W.size(1), P = W.size(2), NC = centre.size(1);
  TORCH_CHECK(grad_out.device() == x.device() && grad_out.dtype() == torch::kFloat64 && grad_out.is_contiguous() &&
              grad_out.dim() == 2 && grad_out.size(0) == B && grad_out.size(1) == A,
              "grad_out must be float64 [B,A] on the device of x");
  const Tables T = make_tables(tables, x.device(), K);
  const int Q = tables[13].size(0);
  TORCH_CHECK(T.ncq <= NC && T.pq <= P, "tables reference more centre columns / weight rows than given");
  const int KG = k_groups((long)B * A, K, (int)kg_override);
  const auto Wp = W.permute({0, 1, 3, 2}).contiguous();   // [E,K,A,P]
  auto dx = torch::empty({B, A, KG, 256}, x.options());
  auto dc = torch::empty({B, A, KG, NC}, x.options());
  auto dw = want_w ? torch::empty({B, A, K, P}, x.options()) : torch::empty({0}, x.options());
  C10_CUDA_CHECK(nonsoc_nu3_bwd_launch(T, x.data_ptr<double>(), Wp.data_ptr<double>(), species.data_ptr<int64_t>(),
                                       centre.data_ptr<double>(), grad_out.data_ptr<double>(), B, A, K, KG, P, NC, Q,
                                       dx.data_ptr<double>(), dc.data_ptr<double>(),
                                       want_w ? dw.data_ptr<double>() : nullptr,
                                       c10::cuda::getCurrentCUDAStream().stream()));
  return {dx, dc, dw};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("nu3_forward", &nu3_forward, "non-SOC nu=3 contraction forward (per-k partials)");
  m.def("nu3_backward", &nu3_backward, "non-SOC nu=3 contraction backward (per-k-group partials)",
        pybind11::arg("x"), pybind11::arg("W"), pybind11::arg("species"), pybind11::arg("centre"),
        pybind11::arg("grad_out"), pybind11::arg("tables"), pybind11::arg("want_w"), pybind11::arg("kg_override") = 0);
}
