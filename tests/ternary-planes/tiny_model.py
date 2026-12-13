#!/usr/bin/env python3
"""Tiny synthetic qwen35moe GGUF with optional recovery experts, for the CPU tests in this directory.

Hybrid topology (gated delta net + one full-attention layer out of 4, routed experts + shared expert, recovery experts
with a 3-plane router, shared recovery expert) with random weights and TQ1_0 experts.

  python tiny_model.py --out DIR --vocab models/ggml-vocab-llama-spm.gguf
writes DIR/base.gguf          (no recovery tensor, no expert_recovery_* key)
       DIR/recovery_zero.gguf (recovery experts with a null output: fp16 scales of down_rexps/down_rshexp set to 0)
       DIR/recovery.gguf      (active recovery experts)
All the files share the SAME trunk weights (same seed).
"""
import argparse
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'gguf-py'))
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType as QT, GGUFValueType as VT, quants

H, NH, NKV, HD = 256, 4, 2, 64
NL, NE, NEU, FF, FFS = 4, 16, 4, 256, 256
SSM_CONV, SSM_STATE, SSM_GROUP, SSM_DT = 4, 32, 2, 4
KEY_DIM, VAL_DIM = SSM_STATE * SSM_GROUP, SSM_STATE * SSM_DT
CONV_DIM = 2 * KEY_DIM + VAL_DIM
N_R, K_R = 8, 2
RECOVERY_LAYERS = (1, 2, 3)


def tq1(w: np.ndarray, zero_scale: bool = False) -> np.ndarray:
    """float32 (..., rows, C) -> TQ1_0 bytes (..., rows, C/256*54). zero_scale: fp16 scale = 0 in every block."""
    sh = w.shape
    b = quants.quantize(np.ascontiguousarray(w.reshape(-1, sh[-1]), dtype=np.float32), QT.TQ1_0)
    b = np.array(b, dtype=np.uint8).reshape(*sh[:-1], -1)
    if zero_scale:
        v = b.reshape(*sh[:-1], -1, 54)
        v[..., 52:54] = 0
        b = v.reshape(*sh[:-1], -1)
    return b


def build(out: Path, vocab: Path, mode: str, seed: int = 7):
    """mode: base | zero | full (recovery experts absent, with a null output, active)."""
    rng = np.random.default_rng(seed)            # trunk: same stream for every mode
    rr = np.random.default_rng(seed + 1000)      # recovery experts
    f32 = lambda *s, sc=0.05: (rng.standard_normal(s) * sc).astype(np.float32)   # noqa: E731
    w = GGUFWriter(path=None, arch='qwen35moe')
    rd = GGUFReader(str(vocab))
    for f in rd.fields.values():
        if f.name.startswith('tokenizer.'):
            w.add_key_value(f.name, f.contents(), f.types[0], sub_type=f.types[-1] if len(f.types) > 1 else None)
    n_vocab = len(rd.fields['tokenizer.ggml.tokens'].contents())
    a = 'qwen35moe.'
    w.add_context_length(512); w.add_embedding_length(H); w.add_block_count(NL); w.add_feed_forward_length(FF)
    w.add_head_count(NH); w.add_head_count_kv(NKV); w.add_key_length(HD); w.add_value_length(HD)
    w.add_layer_norm_rms_eps(1e-6); w.add_rope_freq_base(10000.0); w.add_rope_dimension_count(16)
    w.add_key_value(a + 'rope.dimension_sections', [4, 2, 2, 0], VT.ARRAY, sub_type=VT.INT32)
    w.add_expert_count(NE); w.add_expert_used_count(NEU); w.add_expert_feed_forward_length(FF)
    w.add_expert_shared_feed_forward_length(FFS)
    w.add_key_value(a + 'ssm.conv_kernel', SSM_CONV, VT.UINT32); w.add_key_value(a + 'ssm.inner_size', VAL_DIM, VT.UINT32)
    w.add_key_value(a + 'ssm.state_size', SSM_STATE, VT.UINT32); w.add_key_value(a + 'ssm.time_step_rank', SSM_DT, VT.UINT32)
    w.add_key_value(a + 'ssm.group_count', SSM_GROUP, VT.UINT32); w.add_key_value(a + 'full_attention_interval', 4, VT.UINT32)
    if mode != 'base':
        w.add_key_value(a + 'expert_recovery_count', N_R, VT.UINT32)
        w.add_key_value(a + 'expert_recovery_used_count', K_R, VT.UINT32)
    data = []

    def add(name, arr, dtype=None):
        if dtype is None:
            w.add_tensor_info(name, list(arr.shape), arr.dtype, int(arr.nbytes))
        else:
            w.add_tensor_info(name, list(arr.shape), arr.dtype, int(arr.nbytes), raw_dtype=dtype)
        data.append(arr)

    add('token_embd.weight', f32(n_vocab, H, sc=0.5)); add('output_norm.weight', np.ones(H, np.float32))
    add('output.weight', f32(n_vocab, H, sc=0.1))
    for il in range(NL):
        p = f'blk.{il}.'
        add(p + 'attn_norm.weight', np.ones(H, np.float32)); add(p + 'post_attention_norm.weight', np.ones(H, np.float32))
        if (il + 1) % 4 == 0:
            add(p + 'attn_q.weight', f32(NH * HD * 2, H)); add(p + 'attn_k.weight', f32(NKV * HD, H))
            add(p + 'attn_v.weight', f32(NKV * HD, H)); add(p + 'attn_output.weight', f32(H, NH * HD))
            add(p + 'attn_q_norm.weight', np.ones(HD, np.float32)); add(p + 'attn_k_norm.weight', np.ones(HD, np.float32))
        else:
            add(p + 'attn_qkv.weight', f32(CONV_DIM, H)); add(p + 'attn_gate.weight', f32(VAL_DIM, H))
            add(p + 'ssm_conv1d.weight', f32(CONV_DIM, SSM_CONV, sc=0.3)); add(p + 'ssm_dt.bias', f32(SSM_DT, sc=0.1))
            add(p + 'ssm_a', -np.abs(f32(SSM_DT, sc=1.0)) - 0.1); add(p + 'ssm_beta.weight', f32(SSM_DT, H))
            add(p + 'ssm_alpha.weight', f32(SSM_DT, H)); add(p + 'ssm_norm.weight', np.ones(SSM_STATE, np.float32))
            add(p + 'ssm_out.weight', f32(H, VAL_DIM))
        add(p + 'ffn_gate_inp.weight', f32(NE, H, sc=0.3))
        add(p + 'ffn_gate_exps.weight', tq1(f32(NE, FF, H, sc=1.0)), QT.TQ1_0)
        add(p + 'ffn_up_exps.weight', tq1(f32(NE, FF, H, sc=1.0)), QT.TQ1_0)
        add(p + 'ffn_down_exps.weight', tq1(f32(NE, H, FF, sc=1.0) * 0.1), QT.TQ1_0)
        add(p + 'ffn_gate_inp_shexp.weight', f32(H, sc=0.3)); add(p + 'ffn_gate_shexp.weight', f32(FFS, H))
        add(p + 'ffn_up_shexp.weight', f32(FFS, H)); add(p + 'ffn_down_shexp.weight', f32(H, FFS))
        if mode != 'base' and il in RECOVERY_LAYERS:
            z = mode == 'zero'
            r = lambda *s: rr.standard_normal(s).astype(np.float32)   # noqa: E731
            for suff in ('', '2', '3'):                                 # 3-plane router
                add(p + f'ffn_gate_inp_rexp{suff}.weight', tq1(r(N_R, H) * 0.3), QT.TQ1_0)
            add(p + 'ffn_gate_rexps.weight', tq1(r(N_R, FF, H)), QT.TQ1_0)
            add(p + 'ffn_up_rexps.weight', tq1(r(N_R, FF, H)), QT.TQ1_0)
            add(p + 'ffn_down_rexps.weight', tq1(r(N_R, H, FF) * 0.1, zero_scale=z), QT.TQ1_0)
            add(p + 'ffn_gate_rshexp.weight', tq1(r(FF, H)), QT.TQ1_0)
            add(p + 'ffn_up_rshexp.weight', tq1(r(FF, H)), QT.TQ1_0)
            add(p + 'ffn_down_rshexp.weight', tq1(r(H, FF) * 0.1, zero_scale=z), QT.TQ1_0)
    w.open_output_file(out); w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
    for d in data:
        w.write_tensor_data(np.ascontiguousarray(d))
    w.close()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--vocab', required=True)
    a = ap.parse_args(); d = Path(a.out); d.mkdir(parents=True, exist_ok=True)
    for mode, name in (('base', 'base.gguf'), ('zero', 'recovery_zero.gguf'), ('full', 'recovery.gguf')):
        build(d / name, Path(a.vocab), mode); print('wrote', d / name)
