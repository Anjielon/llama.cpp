#pragma once

// Online Kronecker rotation of the activations, per weight tensor (rotation scheme of arXiv 2606.13054).
//
// GGUF convention (declared by the key "kron_rot.version" = 1):
//   <stem>.weight    weight already rotated and quantized: W_q ~ W (R1 kron R2)^T
//   <stem>.kron_r1   F16/F32 [n1, n1]   (numpy matrix (n1, n1), row i = R1[i, :])
//   <stem>.kron_r2   F16/F32 [n2, n2]
//   <stem>.row_mu    F32 [N] (dense) or [N, n_expert] (experts), optional: per-row shift
// At inference: x' = (R1 kron R2) x on consecutive blocks of n1*n2 (index k = a*n2 + b),
//               y  = W_q x'  [+ mu * sum_k x'_k].
// Additional planes of the same weight (<stem>2, <stem>3, <stem>4) inherit the rotation
// (same rotated activation, a single node in the graph) but not the shift.

#include <cstdint>

struct ggml_tensor;

struct llama_kron_rot {
    ggml_tensor * r1 = nullptr;
    ggml_tensor * r2 = nullptr;
    ggml_tensor * mu = nullptr;   // nullptr = no shift
};

void                    llama_kron_rot_register(const void * owner, const ggml_tensor * w, const llama_kron_rot & t);
void                    llama_kron_rot_unregister(const void * owner);
const llama_kron_rot * llama_kron_rot_find(const ggml_tensor * w);
bool                    llama_kron_rot_empty();

// After the tensor data is loaded: rotations with identical content (e.g. q/k/v, or qkv and gate of the same
// input, stored once per tensor in the GGUF) point to the same pair (r1, r2), so the graph rotates the
// activation ONCE (cache keyed by (x, r1, r2)). Returns the number of distinct pairs.
int                     llama_kron_rot_dedupe(const void * owner);

// always true in this build; kept as functions so that the graph code keeps both paths
// (the unfused path rotates with existing ops: reshape + 2 mul_mat + cont)
bool llama_kron_rot_enabled();
bool llama_kron_rot_fused_op();
bool llama_kron_rot_shift_enabled();
