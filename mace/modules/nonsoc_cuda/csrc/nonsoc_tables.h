// Device tables shared by the kernel (.cu) and the binding (.cpp). Order = nonsoc_ext.device_tables.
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
};

#define NONSOC_N_TABLES 15
