#!/usr/bin/env python3
"""CPU test of the optional recovery experts (tiny synthetic models).

  GRAPH_PROBE=build/bin/test-graph-probe python3 tests/ternary-planes/test_recovery_experts.py

Checks:
 1  a GGUF with recovery experts loads and decodes;
 2  null output (fp16 scales of the down projections set to 0) => logits BIT-IDENTICAL to the GGUF without them;
 3  active => the logits change, and router / recovery experts / shared recovery expert match a numpy reference
    computed from the DEQUANTIZED weights of the file (same input captured in the engine, same routing).
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'gguf-py'))
sys.path.insert(0, str(HERE))
from gguf import GGUFReader, quants  # noqa: E402
import tiny_model as G  # noqa: E402

PROBE = os.environ.get('GRAPH_PROBE', str(ROOT / 'build' / 'bin' / 'test-graph-probe'))
N_TOK = 24


def run(gguf, out):
    out.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([PROBE, str(gguf), str(out), str(N_TOK)], capture_output=True, text=True)
    assert r.returncode == 0, f'{gguf.name}: rc={r.returncode}\n{(r.stdout + r.stderr)[-1500:]}'
    return out


def read_rows(path):
    raw = open(path, 'rb').read()
    ne = np.frombuffer(raw[:32], dtype=np.int64)
    return np.frombuffer(raw[32:], dtype=np.float32).reshape(-1, int(ne[0]))


def dequantized(reader, name):
    t = next(t for t in reader.tensors if t.name == name)
    return np.asarray(quants.dequantize(np.asarray(t.data), t.tensor_type), dtype=np.float32)


def silu(x):
    return x / (1.0 + np.exp(-x))


def reference(reader, il, x, engine_logits):
    """x (N, H): input of the FFN block; engine_logits (N, n_r): router logits of the engine.
    Returns (router logits, recovery experts, shared recovery expert)."""
    p = f'blk.{il}.'
    router = sum(dequantized(reader, p + f'ffn_gate_inp_rexp{s}.weight') for s in ('', '2', '3'))
    logits = x @ router.T
    gate, up, down = (dequantized(reader, p + f'ffn_{n}_rexps.weight') for n in ('gate', 'up', 'down'))
    prob = np.exp(engine_logits - engine_logits.max(-1, keepdims=True))
    prob /= prob.sum(-1, keepdims=True)
    idx = np.argsort(-prob, axis=-1)[:, :G.K_R]
    w = np.take_along_axis(prob, idx, -1)
    w /= w.sum(-1, keepdims=True)
    y = np.zeros_like(x)
    for t in range(x.shape[0]):
        for s in range(G.K_R):
            e = idx[t, s]
            y[t] += w[t, s] * (down[e] @ (silu(gate[e] @ x[t]) * (up[e] @ x[t])))
    gs, us, ds = (dequantized(reader, p + f'ffn_{n}_rshexp.weight') for n in ('gate', 'up', 'down'))
    return logits, y, (silu(x @ gs.T) * (x @ us.T)) @ ds.T


def rel_err(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


def main():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        vocab = ROOT / 'models' / 'ggml-vocab-llama-spm.gguf'
        out = {}
        for mode in ('base', 'zero', 'full'):
            G.build(td / f'{mode}.gguf', vocab, mode)
            out[mode] = run(td / f'{mode}.gguf', td / f'o_{mode}')
        print('OK 1: the three files load and decode')
        base, zero, full = (open(out[m] / 'logits.f32', 'rb').read() for m in ('base', 'zero', 'full'))
        assert base == zero, 'recovery experts with a null output are NOT bit-identical to the model without them'
        print('OK 2: null output -> logits bit-identical to the base model')
        assert base != full, 'the recovery experts do not change the logits'
        a, b = np.frombuffer(base[16:], np.float32), np.frombuffer(full[16:], np.float32)
        print(f'OK 3a: the recovery experts move the logits (relative change {rel_err(b, a):.4f})')
        reader = GGUFReader(str(td / 'full.gguf'))
        worst = 0.0
        for il in G.RECOVERY_LAYERS:
            x, lm, ym, sm = (read_rows(out['full'] / f'{n}-{il}.f32')
                             for n in ('attn_post_norm', 'ffn_rexp_logits', 'ffn_rexp_out', 'ffn_rshexp_out'))
            lr, yr, sr = reference(reader, il, x, lm)
            e = (rel_err(lm, lr), rel_err(ym, yr), rel_err(sm, sr))
            worst = max(worst, *e)
            print(f'   layer {il}: relative error router {e[0]:.4f}  experts {e[1]:.4f}  shared {e[2]:.4f}')
        # tolerance: the TQ1_0 CPU mat-vec quantizes the activation to Q8_K (~1 % error), the reference is fp32
        assert worst < 0.06, f'recovery experts differ from the numpy reference: {worst:.4f}'
        print(f'OK 3b: router / experts / shared expert match the numpy reference (worst error {worst:.4f} < 0.06)')


def test_recovery_experts():
    main()


if __name__ == '__main__':
    main()
