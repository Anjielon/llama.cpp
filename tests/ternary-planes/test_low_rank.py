#!/usr/bin/env python3
"""Test of the low-rank ternary residuals of the dense projections in the qwen35moe graph.

Tensors:
  blk.L.<proj>_lra.weight  ne = (in, RP)   rows 0..r-1 = ternary A (one scale per group of 256), the rest zero
  blk.L.<proj>_lrb.weight  ne = (RP, out)  columns 0..r-1 = ternary B (one scale per row), the rest zero
  (+ _lra2/_lrb2: second plane; the engine computes (B1+B2)((A1+A2) x), the product of the SUMS)
  proj in attn_q attn_k attn_v attn_output (full-attention layers), attn_qkv attn_gate ssm_out (gated delta net) and
  ffn_{gate,up,down}_shexp.  Output of the engine: y = W x [+ planes] + B (A x).

Tiny synthetic model (4 layers: 0, 2 gated delta net; 1, 3 full attention) with F32 base weights, so the reference is
exact: the FOLDED model, W' = W + B A (float64 -> F32), without extra tensors, evaluated by the same engine.

Checks, each in batch mode (one decode of 16 tokens) and in seq mode (one token at a time):
  1. residuals with a zero scale (B = 0) == base, bit for bit
  2. random residuals, A and B in F32    ~= folded (nmse < 10x the f32 floor of the engine, i.e. the batch/seq
     difference of the SAME base model)
  3. random residuals in TQ1_0 (1 and 2 planes, and shared expert only) ~= folded (nmse far below the effect). On the CPU
     the input x of A and the intermediate A x enter mul_mat quantized to Q8_K (vec_dot_type of TQ1_0); the variants
     A TQ1_0 + B F32/F16 isolate the contribution of the intermediate.

Usage:  python3 test_low_rank.py --bin build/bin/test-eval-logits [--ngl 99] [--dir DIR]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
import gguf  # noqa: E402
from gguf import GGMLQuantizationType as QT, quants  # noqa: E402

ARCH = "qwen35moe"
N_EMBD, N_HEAD, HEAD = 256, 2, 128
N_LAYER, FA_INT = 4, 2
N_VOCAB = 64
N_EXP, N_EXP_USED, N_FF_EXP, N_FF_SH = 4, 2, 64, 256   # N_FF_SH: a multiple of 256 (input of A for down)
SSM_INNER, SSM_STATE, SSM_DT_RANK, SSM_GROUPS, SSM_CONV = 256, 128, 2, 2, 4
RP, RANK = 256, 32
KEY_DIM = SSM_STATE * SSM_GROUPS
VALUE_DIM = SSM_STATE * SSM_DT_RANK
CONV_DIM = KEY_DIM * 2 + VALUE_DIM
N_TOK = 16


def is_recr(il: int) -> bool:
    return (il + 1) % FA_INT != 0


SHEXP = {"ffn_gate_shexp": (N_EMBD, N_FF_SH), "ffn_up_shexp": (N_EMBD, N_FF_SH), "ffn_down_shexp": (N_FF_SH, N_EMBD)}


def projections(il: int, only=None) -> dict:
    """projection -> (in, out) of the projections of the layer that may have a residual; only = subset (None = all)."""
    if is_recr(il):
        p = {"attn_qkv": (N_EMBD, CONV_DIM), "attn_gate": (N_EMBD, VALUE_DIM), "ssm_out": (VALUE_DIM, N_EMBD)}
    else:
        p = {"attn_q": (N_EMBD, HEAD * N_HEAD * 2), "attn_k": (N_EMBD, HEAD * N_HEAD),
             "attn_v": (N_EMBD, HEAD * N_HEAD), "attn_output": (HEAD * N_HEAD, N_EMBD)}
    p.update(SHEXP)
    return {k: v for k, v in p.items() if only is None or k in only}


def base_weights(seed: int = 1) -> dict:
    """{name: F32 numpy array (shape = reversed ne)}"""
    g = np.random.default_rng(seed)

    def n(*shape, s=0.02):
        return (g.standard_normal(shape) * s).astype(np.float32)

    t = {"token_embd.weight": n(N_VOCAB, N_EMBD, s=0.5), "output_norm.weight": 1 + n(N_EMBD, s=0.1),
         "output.weight": n(N_VOCAB, N_EMBD, s=0.1)}
    for il in range(N_LAYER):
        p = f"blk.{il}."
        t[p + "attn_norm.weight"] = 1 + n(N_EMBD, s=0.1)
        t[p + "post_attention_norm.weight"] = 1 + n(N_EMBD, s=0.1)
        for proj, (i, o) in projections(il).items():
            t[p + proj + ".weight"] = n(o, i, s=1.0 / np.sqrt(i))
        if is_recr(il):
            t[p + "ssm_conv1d.weight"] = n(CONV_DIM, SSM_CONV, s=0.3)
            t[p + "ssm_dt.bias"] = n(SSM_DT_RANK, s=0.1)
            t[p + "ssm_a"] = -np.abs(1 + n(SSM_DT_RANK, s=0.1))
            t[p + "ssm_beta.weight"] = n(SSM_DT_RANK, N_EMBD, s=0.05)
            t[p + "ssm_alpha.weight"] = n(SSM_DT_RANK, N_EMBD, s=0.05)
            t[p + "ssm_norm.weight"] = 1 + n(SSM_STATE, s=0.1)
        else:
            t[p + "attn_q_norm.weight"] = 1 + n(HEAD, s=0.1)
            t[p + "attn_k_norm.weight"] = 1 + n(HEAD, s=0.1)
        t[p + "ffn_gate_inp.weight"] = n(N_EXP, N_EMBD, s=0.1)
        t[p + "ffn_gate_exps.weight"] = n(N_EXP, N_FF_EXP, N_EMBD, s=0.06)
        t[p + "ffn_up_exps.weight"] = n(N_EXP, N_FF_EXP, N_EMBD, s=0.06)
        t[p + "ffn_down_exps.weight"] = n(N_EXP, N_EMBD, N_FF_EXP, s=0.12)
        t[p + "ffn_gate_inp_shexp.weight"] = n(N_EMBD, s=0.1)
        t[p + "ffn_gate_shexp.weight"] = n(N_FF_SH, N_EMBD, s=0.06)
        t[p + "ffn_up_shexp.weight"] = n(N_FF_SH, N_EMBD, s=0.06)
        t[p + "ffn_down_shexp.weight"] = n(N_EMBD, N_FF_SH, s=0.12)
    return t


def tq1(W: np.ndarray) -> np.ndarray:
    return quants.quantize(np.ascontiguousarray(W, dtype=np.float32), QT.TQ1_0)


def dequantize(b: np.ndarray, cols: int) -> np.ndarray:
    return quants.dequantize(np.ascontiguousarray(b), QT.TQ1_0).reshape(-1, cols).astype(np.float32)


def residual(g, i: int, o: int, W: np.ndarray, ratio: float, zero: bool) -> tuple:
    """Ternary (A (RP, in), B (out, RP)) with the fp16 scales of the format, already passed through TQ1_0 (exact values)."""
    Ta = g.integers(-1, 2, size=(RANK, i)).astype(np.float32)
    sa = np.float16(1.0 / np.sqrt(i)).astype(np.float32)          # one scale per group of 256 (all equal here)
    A = np.zeros((RP, i), np.float32)
    A[:RANK] = Ta * sa
    Tb = g.integers(-1, 2, size=(o, RANK)).astype(np.float32)
    B = np.zeros((o, RP), np.float32)
    B[:, :RANK] = Tb
    BA = B.astype(np.float64) @ A.astype(np.float64)
    sb = 0.0 if zero else ratio * np.linalg.norm(W) / max(np.linalg.norm(BA), 1e-30)
    row_scale = (sb * np.exp(g.uniform(-0.5, 0.5, size=(o, 1)))).astype(np.float16).astype(np.float32)  # per-row scale
    B = B * row_scale
    return dequantize(tq1(A), i), dequantize(tq1(B), RP)


def write_gguf(path: Path, tens: dict, extra: dict | None = None) -> None:
    w = gguf.GGUFWriter(str(path), ARCH)
    k = ARCH + "."
    w.add_uint32(k + "context_length", 128)
    w.add_uint32(k + "embedding_length", N_EMBD)
    w.add_uint32(k + "block_count", N_LAYER)
    w.add_uint32(k + "feed_forward_length", N_FF_EXP)
    w.add_uint32(k + "attention.head_count", N_HEAD)
    w.add_uint32(k + "attention.head_count_kv", N_HEAD)
    w.add_uint32(k + "attention.key_length", HEAD)
    w.add_uint32(k + "attention.value_length", HEAD)
    w.add_float32(k + "attention.layer_norm_rms_epsilon", 1e-6)
    w.add_uint32(k + "rope.dimension_count", 64)
    w.add_float32(k + "rope.freq_base", 10000.0)
    w.add_array(k + "rope.dimension_sections", [11, 11, 10, 0])
    w.add_uint32(k + "expert_count", N_EXP)
    w.add_uint32(k + "expert_used_count", N_EXP_USED)
    w.add_uint32(k + "expert_feed_forward_length", N_FF_EXP)
    w.add_uint32(k + "expert_shared_feed_forward_length", N_FF_SH)
    w.add_uint32(k + "ssm.conv_kernel", SSM_CONV)
    w.add_uint32(k + "ssm.inner_size", SSM_INNER)
    w.add_uint32(k + "ssm.state_size", SSM_STATE)
    w.add_uint32(k + "ssm.time_step_rank", SSM_DT_RANK)
    w.add_uint32(k + "ssm.group_count", SSM_GROUPS)
    w.add_uint32(k + "full_attention_interval", FA_INT)
    w.add_uint32(k + "vocab_size", N_VOCAB)
    w.add_string("tokenizer.ggml.model", "no_vocab")
    for n, a in tens.items():
        w.add_tensor(n, np.ascontiguousarray(a))
    for n, (a, qt) in (extra or {}).items():
        if qt == QT.TQ1_0:
            w.add_tensor(n, a, raw_dtype=QT.TQ1_0)
        else:
            w.add_tensor(n, np.ascontiguousarray(a.astype(np.float16 if qt == QT.F16 else np.float32)))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def build(d: Path) -> dict:
    """Writes the GGUF files of the checks; returns {name: path}."""
    base = base_weights()
    out = {"base": d / "base.gguf"}
    write_gguf(out["base"], base)
    for planes in (1, 2, "sh"):               # "sh": residuals on the shared expert ONLY, 1 plane
        only = set(SHEXP) if planes == "sh" else None
        n_planes = 1 if planes == "sh" else planes
        g = np.random.default_rng(100 + (9 if planes == "sh" else planes))
        res = {}                              # (il, proj) -> [(A, B) per plane]
        for il in range(N_LAYER):
            for proj, (i, o) in projections(il, only).items():
                res[(il, proj)] = [residual(g, i, o, base[f"blk.{il}.{proj}.weight"], 0.3 / n_planes, False)
                                  for _ in range(n_planes)]
        folded = dict(base)
        for (il, proj), pp in res.items():
            A = sum(a.astype(np.float64) for a, _ in pp)
            B = sum(b.astype(np.float64) for _, b in pp)
            n = f"blk.{il}.{proj}.weight"
            folded[n] = (base[n].astype(np.float64) + B @ A).astype(np.float32)
        out[f"folded{planes}"] = d / f"folded{planes}.gguf"
        write_gguf(out[f"folded{planes}"], folded)
        for var, (qa, qb) in {"tq1": (QT.TQ1_0, QT.TQ1_0), "f32": (QT.F32, QT.F32), "mix": (QT.TQ1_0, QT.F32),
                              "f16b": (QT.TQ1_0, QT.F16)}.items():
            if planes != 1 and var in ("mix", "f16b"):
                continue
            extra = {}
            for (il, proj), pp in res.items():
                for p, (A, B) in enumerate(pp, 1):
                    s = "" if p == 1 else str(p)
                    extra[f"blk.{il}.{proj}_lra{s}.weight"] = (tq1(A) if qa == QT.TQ1_0 else A, qa)
                    extra[f"blk.{il}.{proj}_lrb{s}.weight"] = (tq1(B) if qb == QT.TQ1_0 else B, qb)
            out[f"{var}{planes}"] = d / f"{var}{planes}.gguf"
            write_gguf(out[f"{var}{planes}"], base, extra)
    # zero scale: same A, B = 0 (row scale 0 -> TQ1_0 d = 0)
    g = np.random.default_rng(7)
    extra = {}
    for il in range(N_LAYER):
        for proj, (i, o) in projections(il).items():
            A, B = residual(g, i, o, base[f"blk.{il}.{proj}.weight"], 0.3, True)
            assert not B.any()
            extra[f"blk.{il}.{proj}_lra.weight"] = (tq1(A), QT.TQ1_0)
            extra[f"blk.{il}.{proj}_lrb.weight"] = (tq1(B), QT.TQ1_0)
    out["zero"] = d / "zero.gguf"
    write_gguf(out["zero"], base, extra)
    return out


def run(binary: str, model: Path, mode: str, ngl: int) -> np.ndarray:
    out = model.with_suffix(f".{mode}.bin")
    r = subprocess.run([binary, str(model), str(out), str(N_TOK), mode, str(ngl)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{model.name} {mode}: {r.stderr[-2000:]}")
    return np.fromfile(out, dtype=np.float32).reshape(N_TOK, N_VOCAB)


def nmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(((a.astype(np.float64) - b) ** 2).sum() / max((b.astype(np.float64) ** 2).sum(), 1e-300))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True, help="test-eval-logits")
    ap.add_argument("--dir", help="directory of the generated files (default: a new temporary one)")
    ap.add_argument("--ngl", type=int, default=0, help="layers on the GPU; 0 = CPU")
    a = ap.parse_args()
    d = Path(a.dir or tempfile.mkdtemp(prefix="low-rank-"))
    d.mkdir(parents=True, exist_ok=True)
    m = build(d)
    failed = []

    def check(ok: bool, msg: str):
        print(("OK   " if ok else "FAIL ") + msg)
        if not ok:
            failed.append(msg)

    def logits(name: str, mode: str) -> np.ndarray:
        return run(a.bin, m[name], mode, a.ngl)

    # noise floor of the engine itself: the same model in batch and in seq mode differs only by the summation order
    floor = nmse(logits("base", "batch"), logits("base", "seq"))
    print(f"     f32 floor of the engine, nmse(base batch, base seq) = {floor:.2e}")
    tol32 = max(10 * floor, 1e-9)
    for mode in ("batch", "seq"):
        base = logits("base", mode)
        check(bool(np.isfinite(base).all() and np.abs(base).max() > 0), f"[{mode}] base finite and non-null")
        check(np.array_equal(logits("zero", mode), base), f"[{mode}] residuals with a zero scale == base, bit for bit")
        for planes in (1, 2, "sh"):
            folded = logits(f"folded{planes}", mode)
            effect = nmse(base, folded)
            check(effect > 1e-3, f"[{mode}] planes={planes} the residual changes the output: nmse(base, folded) {effect:.2e}")
            e32 = nmse(logits(f"f32{planes}", mode), folded)
            check(e32 < tol32, f"[{mode}] planes={planes} A, B F32 vs folded: nmse {e32:.2e} < {tol32:.1e}")
            etq = nmse(logits(f"tq1{planes}", mode), folded)
            check(etq < 1e-3 and etq < 1e-2 * effect,
                  f"[{mode}] planes={planes} A, B TQ1_0 vs folded: nmse {etq:.2e} (< 1e-3 and < 1% of the effect)")
            if planes == 1:
                # emix = only x -> Q8_K at the input of A, as for every ternary plane; what B TQ1_0 adds is the
                # quantization of the intermediate A x
                emix, ef16 = nmse(logits("mix1", mode), folded), nmse(logits("f16b1", mode), folded)
                check(emix < 1e-3 and ef16 < 1.5 * emix and etq < 3 * emix,
                      f"[{mode}] intermediate A x: B F32 {emix:.2e}, B F16 {ef16:.2e} (< 1.5x), B TQ1_0 {etq:.2e} (< 3x)")
    print(f"files in {d}")
    print("ALL OK" if not failed else f"{len(failed)} FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
