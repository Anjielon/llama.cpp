#!/usr/bin/env python3
"""CPU test of the optional qwen35moe tensors on a tiny synthetic model.

  GRAPH_PROBE=build/bin/test-graph-probe python3 tests/ternary-planes/test_optional_tensors.py

For each family: null contribution -> logits BIT-IDENTICAL to the base model; non-null -> the logits change.
Families: head planes output2/3/4, embedding planes token_embd2/3, dense planes 2/3/4 (attn_qkv, attn_gate, ssm_out,
attn_q/k/v/output, shared expert), router and expert biases, low-rank expert branches (a basis per projection, or one
shared by gate and up), second expert plane without a map (prefix).
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import tiny_model as G  # noqa: E402
import tiny_planes as P  # noqa: E402

PROBE = os.environ.get('GRAPH_PROBE', str(ROOT / 'build' / 'bin' / 'test-graph-probe'))
N_TOK = 16
RANK = 8
rng = np.random.default_rng(11)


def run(gguf, out, must_load=True):
    out.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([PROBE, str(gguf), str(out), str(N_TOK), 'none'], capture_output=True, text=True)
    if not must_load:
        return r.returncode
    assert r.returncode == 0, f'{Path(gguf).name}: rc={r.returncode}\n{(r.stdout + r.stderr)[-1500:]}'
    return open(out / 'logits.f32', 'rb').read()


def values(shape, scale, null):
    return np.zeros(shape, np.float32) if null else (rng.standard_normal(shape) * scale).astype(np.float32)


def table(names, n_vocab, scale):
    """Planes of the head or of the embedding: one tensor per name."""
    def add_all(add, null):
        for n in names:
            add(f'{n}.weight', values((n_vocab, G.H), scale, null))
    return add_all


def per_layer(fn):
    def add_all(add, null):
        for il in range(G.NL):
            fn(add, il, f'blk.{il}.', null)
    return add_all


def dense_plane(p):
    def fn(add, il, prefix, null):
        if (il + 1) % 4 != 0:
            shapes = {'attn_qkv': (G.CONV_DIM, G.H), 'attn_gate': (G.VAL_DIM, G.H), 'ssm_out': (G.H, G.VAL_DIM)}
        else:
            shapes = {'attn_q': (G.NH * G.HD * 2, G.H), 'attn_k': (G.NKV * G.HD, G.H),
                      'attn_v': (G.NKV * G.HD, G.H), 'attn_output': (G.H, G.NH * G.HD)}
        shapes.update({'ffn_gate_shexp': (G.FFS, G.H), 'ffn_up_shexp': (G.FFS, G.H), 'ffn_down_shexp': (G.H, G.FFS)})
        for n, s in shapes.items():
            add(prefix + f'{n}{p}.weight', values(s, 0.02, null))
    return per_layer(fn)


def biases(add, il, prefix, null):
    add(prefix + 'ffn_gate_inp.bias', values((G.NE,), 1.0, null))
    add(prefix + 'ffn_down_exps.bias', values((G.NE, G.H), 0.2, null))


def low_rank_own_basis(add, il, prefix, null):
    for proj in ('gate', 'up'):
        add(prefix + f'ffn_{proj}_lrd.weight', values((RANK, G.H), 0.1, False))
        add(prefix + f'ffn_{proj}_lrc.weight', values((G.NE, G.FF, RANK), 0.5, null))


def low_rank_shared_basis(add, il, prefix, null):
    add(prefix + 'ffn_lr_v.weight', values((RANK, G.H), 0.1, False))
    for proj in ('gate', 'up'):
        add(prefix + f'ffn_{proj}_exps_lr.weight', values((G.NE, G.FF, RANK), 0.5, null))


def check_prefix_plane(td, base, l0):
    """Second expert plane WITHOUT a map, ne[2] = k < n_expert: first k experts == identity map on 0..k-1."""
    subset = list(range(5))

    def unmapped(add):
        for il in range(G.NL):
            for name, shape in P.PROJ:
                add(f'blk.{il}.ffn_{name}_exps2.weight', P.plane_bytes('X', il, name, shape, subset), G.QT.TQ1_0)

    P.build(td / 'mapped.gguf', base, ('X', subset))
    P.build(td / 'no_key.gguf', base, extra=unmapped)
    P.build(td / 'prefix.gguf', base, extra=unmapped, kv={'qwen35moe.expert_count2': len(subset)})
    assert run(td / 'no_key.gguf', td / 'o_no_key', must_load=False) != 0, \
        'partial plane without a map and without expert_count2: must be rejected'
    mapped, prefix = run(td / 'mapped.gguf', td / 'o_mapped'), run(td / 'prefix.gguf', td / 'o_prefix')
    assert mapped != l0 and prefix == mapped, 'second plane without a map != identity map on the first k experts'
    print(f'OK second plane without a map (k={len(subset)} < {G.NE}) == identity map, bit for bit; rejected without the key')


def main():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        base = td / 'base.gguf'
        G.build(base, ROOT / 'models' / 'ggml-vocab-llama-spm.gguf', 'base')
        l0 = run(base, td / 'o_base')
        n_vocab = int(np.frombuffer(l0[:8], np.int64)[0])
        families = {
            'head planes 2-4':        table(['output2', 'output3', 'output4'], n_vocab, 0.05),
            'head plane 4 alone':     table(['output4'], n_vocab, 0.05),
            'embedding planes 2-3':   table(['token_embd2', 'token_embd3'], n_vocab, 0.5),
            'dense plane 2':          dense_plane(2),
            'dense plane 3':          dense_plane(3),
            'dense plane 4':          dense_plane(4),
            'biases':                 per_layer(biases),
            'low rank, own basis':    per_layer(low_rank_own_basis),
            'low rank, shared basis': per_layer(low_rank_shared_basis),
        }
        a0 = np.frombuffer(l0[16:], np.float32)
        for i, (name, add_all) in enumerate(families.items()):
            P.build(td / f'null{i}.gguf', base, extra=lambda add: add_all(add, True))
            P.build(td / f'full{i}.gguf', base, extra=lambda add: add_all(add, False))
            assert run(td / f'null{i}.gguf', td / f'o_null{i}') == l0, f'{name}: null contribution NOT bit-identical'
            a = np.frombuffer(run(td / f'full{i}.gguf', td / f'o_full{i}')[16:], np.float32)
            rel = float(np.linalg.norm(a - a0) / np.linalg.norm(a0))
            assert rel > 1e-4, f'{name}: no effect on the logits ({rel})'
            print(f'OK {name}: null == base bit for bit; active moves the logits by {rel:.3e}')
        check_prefix_plane(td, base, l0)
        print(f'ALL OK ({len(families) + 1} families)')


def test_optional_tensors():
    main()


if __name__ == '__main__':
    main()
