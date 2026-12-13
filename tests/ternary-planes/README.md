# Tests of the optional ternary-plane tensors (qwen35moe)

A qwen35moe GGUF may carry optional tensors beside the standard ones. Each is added to the graph only when the file has
it; a file without them builds the same graph as before.

| tensors | meaning | test |
|---|---|---|
| `blk.N.<proj>{2,3,4}.weight` | extra planes of a dense projection, `y = (W + W2 + W3 + W4) x` | `test_optional_tensors.py` |
| `blk.N.<proj>_lra{,2}.weight`, `_lrb{,2}.weight` | low-rank residual, `y += (B + B2) ((A + A2) x)` | `test_low_rank.py` |
| `output{2,3,4}.weight`, `token_embd{2,3}.weight` | extra planes of the head and of the embedding | `test_optional_tensors.py` |
| `blk.N.ffn_{gate,up,down}_exps{2,3}.weight` + `_map` | second/third plane of a subset of the experts (F32 map `[1, n_expert]`: slot or -1; no map = the first `ne[2]` experts, the second plane then needs the key `<arch>.expert_count2`) | `test_third_plane.py`, `test_optional_tensors.py` |
| `blk.N.ffn_gate_inp.bias`, `blk.N.ffn_down_exps.bias` | biases of the router logits and of the routed output | `test_optional_tensors.py` |
| `blk.N.ffn_{gate,up}_lrd.weight` + `_lrc.weight` | low-rank expert branch, one basis per projection | `test_optional_tensors.py` |
| `blk.N.ffn_lr_v.weight` + `ffn_{gate,up}_exps_lr.weight` | low-rank expert branch, one basis shared by gate and up | `test_optional_tensors.py` |
| `blk.N.ffn_{gate,up,down}_rexps`, `_rshexp`, `ffn_gate_inp_rexp{,2,3}` | recovery experts (additive MoE block with its own router) | `test_recovery_experts.py` |
| key `dequant_on_load.tensors` (any architecture) | small tensors stored quantized, expanded to F32 while loading | `test_dequant_on_load.py` |

All the tests write tiny synthetic models and run on the CPU by default.

    cmake -B build && cmake --build build --target test-eval-logits test-graph-probe -j
    cd tests/ternary-planes
    python3 test_low_rank.py --bin ../../build/bin/test-eval-logits
    export GRAPH_PROBE=$PWD/../../build/bin/test-graph-probe
    python3 test_recovery_experts.py
    python3 test_third_plane.py
    python3 test_optional_tensors.py
    python3 test_dequant_on_load.py

To run them on a GPU backend: `--ngl 99` for `test_low_rank.py`, `GRAPH_PROBE_NGL=99` for the others.
