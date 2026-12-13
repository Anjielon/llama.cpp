# Ternary and multi-plane ternary types (PTQ1_0, TQ1_0R_1024, _X2/_X3/_X4, sparse expert planes)

This branch adds ternary weight types to ggml and kernels for Vulkan, CUDA, ROCm (HIP) and CPU.
The types and the optional tensors below are not tied to one model: any GGUF that contains them can be loaded.

## Types

| type | block | content |
|---|---|---|
| `TQ1_0` | 256 values | one plane of trits (base-3 packed) + one fp16 scale (upstream type, llama.cpp PR #8151) |
| `TQ1_0_X2/_X3/_X4` | 256 values | 2/3/4 `TQ1_0` planes packed together; weight = sum of planes, each with its own scale |
| `TQ1_0R_1024` | 1024 values | one trit plane; the activation is rotated by a fixed Walsh–Hadamard transform with fixed signs per 1024-chunk before the dot product |
| `TQ1_0R_1024_X2/_X3/_X4` | 1024 values | 2/3/4 rotated planes packed together |
| `PTQ1_0` | 128 values | one trit plane packed like `TQ1_0` + one fp16 scale (1.75 bpw); the type of llama.cpp PR #29672 (type id 143). Used with `prism.hadamard` metadata (below): the graph rotates the activation of the listed weights with a block Walsh–Hadamard transform and fixed signs |
| `TQ1_0R_AW` | 1024 values | a `TQ1_0R_1024` block + one 7-byte AWSRC record per 128 rotated values (arXiv 2608.23144): a 32-bit seed regenerates two columns of a signed, permuted Hadamard-128 basis, two 4-bit coefficients and a power-of-two scale give a residual added to `d * t` before the inverse rotation (280 bytes, 2.1875 bpw). CPU and Vulkan mat-vec/dequant; no `get_rows` on Vulkan |

Mixture-of-experts tensors may carry a second, sparse plane: a separate tensor `ffn_*_exps2.weight` holding the
second plane only for some experts, plus an F32 slot map. Experts without a second plane have slot id `-1` and
contribute zero for that plane.

## Optional tensors and metadata

| GGUF key or tensor | meaning |
|---|---|
| `kron_rot.version` = 1, `<stem>.kron_r1`, `<stem>.kron_r2`, `<stem>.row_mu` | online Kronecker rotation of the activations (arXiv 2606.13054): the weight is stored as `W (R1 kron R2)^T`, the input is rotated once per distinct pair; `row_mu` is an optional per-row shift. Works for any architecture (`src/llama-kron-rot.h`) |
| `dequant_on_load.tensors` | array of strings `name\|ne0\|ne1\|mode`: small tensors stored quantized but used by the graph as F32; mode = `copy`, `truncate`, `truncate_negexp` (stores `log(-x)`) or `transposed` |
| `prism.hadamard.*` (`version`, `block_size`, `transform`, `axis`, `sign_mode`, `sign_widths`, `sign_values`, `weight_names`) | Hadamard-rotated weights (llama.cpp PR #29600): every weight in `weight_names` is stored as `W D H`, the graph applies `D` then `H` to its input. Names of the MTP (`nextn`) layer may be listed: they are rotated when the MTP layer is loaded and ignored otherwise, and `nextn.eh_proj` is accepted |
| `<arch>.expert_count2` | number of experts covered by a second expert plane without a map |
| `<arch>.expert_recovery_count`, `<arch>.expert_recovery_used_count` | recovery experts: an additive MoE block with its own router |

The extra planes and low-rank tensors of `qwen35moe` are listed in `tests/ternary-planes/README.md`.

## Requirements

- CMake >= 3.18 and a C++17 compiler (GCC 11+, Clang 14+, MSVC 2022).
- Vulkan: Vulkan SDK or headers + loader >= 1.3, `glslc`, SPIRV-Headers; GPU with `VK_KHR_shader_integer_dot_product` for the int8 paths (tested: Radeon 8060S gfx1151, Mesa 25.3.6).
- CUDA: CUDA Toolkit >= 12.0 (tested: RTX 4060 Laptop, sm_89).
- ROCm: ROCm >= 6.2 (tested: gfx1151).
- CPU: x86-64 with AVX2 (AVX-512 used when available).

## Build

Vulkan (recommended on AMD and Intel GPUs):

    cmake -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
    cmake --build build -j

CUDA:

    cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
    cmake --build build -j

ROCm (HIP):

    cmake -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=<your gfx target> -DCMAKE_BUILD_TYPE=Release
    cmake --build build -j

CPU only: `cmake -B build && cmake --build build -j`.

## Checks

    ./build/bin/test-backend-ops test -o MUL_MAT
    ./build/bin/test-backend-ops test -o MUL_MAT_ID

All ternary types must pass on the backend you built (they are compared against the CPU reference).

## Environment switches (all optional)

Vulkan:
- `GGML_VK_TQ1R_Q8=1` — int8 activations in matrix-vector products for the rotated types (one scale per 256
  rotated values). Off by default. Faster on GPUs with integer dot products; not bit-identical to the float path, so state its value when
  reporting accuracy.
- `GGML_VK_DISABLE_GRAPH_OPTIMIZE=1` — upstream switch; useful in likelihood benchmarks for run-to-run stability.
- `GGML_VK_TQ1_MMQ`, `GGML_VK_TQ1_MMQ_PLANES`, `GGML_VK_TQ1R_MM`, `GGML_VK_TQ1R_B16`, `GGML_VK_TQ1R_BK64_M`,
  `GGML_VK_TQ1R_ROWS`, `GGML_VK_TQ1_ROWS`, `GGML_VK_TQ1R_ID_ROWS`, `GGML_VK_TQ1R_WG_PER_CU`, `GGML_VK_TQ_WG`,
  `GGML_VK_TQ1_MMID_ADD`, `GGML_VK_TQ1_MMID_RES` — kernel selection and tuning knobs (tile sizes, rows per
  workgroup, batched-path selection). Leave unset unless you are tuning kernels.
- `GGML_VK_PTQ1_MMQ=0` — disables the int8 cooperative-matrix path of `PTQ1_0` for batched products (prompt
  processing); the f16 matmul is used instead. Same results up to rounding.
- `GGML_VK_TQ1R_DEBUG=1` — prints which ternary kernel is chosen.

CUDA / ROCm:
- `GGML_CUDA_TQ_VEC=0` — use the previous MMVQ path instead of the ternary matrix-vector kernel.
- `GGML_CUDA_TQ_VEC_ROWS`, `GGML_CUDA_TQ_VEC_WARPS`, `GGML_CUDA_TQ_VEC_GS` — tuning of that kernel.
- `GGML_CUDA_TQ_MMQ=0` — disable the batched int8 (MMQ) path for ternary types.
- `GGML_CUDA_TQ1R_F32=1` — float activations for the rotated types (reference path).

CPU: no switches; AVX2 / AVX-512 kernels are selected at build time.

## Example

    ./build/bin/llama-server -m model-TQ1_0R_1024.gguf -ngl 999 -c 32768 --jinja

On GPUs with little memory, keep some expert layers on the CPU with `-ncmoe N`.
