// Device tables shared by the kernel (.cu) and the binding (.cpp). Order = mace.modules.nonsoc_cuda.device_tables.
#pragma once

struct Tables {
  // spatial prefixes, sorted by (k, f, j, i)
  const int* kf_ptr;    // [K+1]   -> index into kf_f
  const int* kf_f;      // [nKF]
  const int* kfj_ptr;   // [nKF+1] -> index into kfj_j
  const int* kfj_j;     // [nKFJ]
  const int* kfji_ptr;  // [nKFJ+1] -> index into u_i/u_val
  const int* u_i;       // [nnzU]
  const double* u_val;  // [nnzU]
  // spin projection, CSR by Q
  const int* q_ptr;     // [Q+1]
  const int* q_t;       // [nnzUm]
  const double* q_val;  // [nnzUm]
  // spin projection, CSR by triple (backward)
  const int* t_ptr;     // [4097]
  const int* t_q;       // [nnzUm]
  const double* t_val;  // [nnzUm]
  const int* w_index;   // [Q] -> P
  const int* c_index;   // [Q] -> centre column
  // v3: Q grouped by owner, for destination-owned reductions in the backward (no shared atomics)
  const int* c_ptr;     // [NCQ+1] -> index into c_q (Q with centre column c)
  const int* c_q;       // [Q]
  const int* p_ptr;     // [PQ+1]  -> index into p_q (Q with weight row p)
  const int* p_q;       // [Q]
  // v4: the spin projection again, in sliced ELL (SELL-32): the 32 rows a warp handles are stored interleaved,
  // entry j of row r at ptr[r/32] + 32*j + r%32, padded with (index 0, value 0) to the slice's longest row.
  // By Q (rows sorted by length, longest first; perm maps a sorted row to Q), index = caddr(triple).
  const int* sq_ptr;    // [ceil(Q/32)+1]
  const int* sq_c;      // [32 * sum of slice widths]
  const double* sq_val;
  const int* sq_perm;   // [Q]
  // By triple (rows sorted by length; sorted row r is triple st_perm[r]), index = Q.
  const int* st_ptr;    // [129]
  const int* st_q;
  const double* st_val;
  const int* st_perm;   // [4096]
  int ncq, pq;          // centre columns / weight rows referenced by the tables (set by the binding)
};

#define NONSOC_N_TABLES 27
