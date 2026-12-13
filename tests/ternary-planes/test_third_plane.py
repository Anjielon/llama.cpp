#!/usr/bin/env python3
"""CPU test of the third expert plane (ffn_X_exps3 [+ map]) on tiny synthetic models.

  GRAPH_PROBE=build/bin/test-graph-probe python3 tests/ternary-planes/test_third_plane.py

Checks (same trunk and same plane bytes everywhere):
 1  LOADS: a GGUF with exps2 + exps3 loads and decodes;
 2  NULL PLANE: a third plane of zeros (fp16 scales = 0) == the file with the second plane only, bit for bit;
 3  CONTRIBUTES: the third plane moves the logits, and its graph nodes exist only when the file has it;
 4  SAME SEMANTICS as the second plane: swapping the roles (X second, Y third <-> Y second, X third, with DIFFERENT
    subsets and slot orders) gives the same logits up to fp32 summation noise;
 5  PREFIX: a third plane without a map (first k experts) == the same plane with the identity map, bit for bit;
 6  REJECTED: a map without its tensor, and a plane with more slots than experts.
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
N_TOK = 24
S_X = [3, 0, 9, 14, 5, 7]          # second plane: 6 experts, slots in this order
S_Y = [12, 3, 1, 6, 15]            # third plane: 5 experts, another order, overlapping S_X in {3}


def run(gguf, out, must_load=True):
    out.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([PROBE, str(gguf), str(out), str(N_TOK), 'ffn_moe'], capture_output=True, text=True)
    if must_load:
        assert r.returncode == 0, f'{Path(gguf).name}: rc={r.returncode}\n{(r.stdout + r.stderr)[-1500:]}'
    return r.returncode


def logits(d):
    return open(Path(d) / 'logits.f32', 'rb').read()


def as_array(b):
    return np.frombuffer(b[16:], np.float32)


def zero_third_plane(add):
    shapes = dict(P.PROJ)
    for il in range(G.NL):
        for name, shape in shapes.items():
            plane = G.tq1(np.ones((len(S_Y),) + shape, np.float32), zero_scale=True)
            add(f'blk.{il}.ffn_{name}_exps3.weight', plane, G.QT.TQ1_0)
            add(f'blk.{il}.ffn_{name}_exps3_map', P.slot_map(S_Y))


def main():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        base = td / 'base.gguf'
        G.build(base, ROOT / 'models' / 'ggml-vocab-llama-spm.gguf', 'base')
        k = list(range(4))
        files = {
            'p2':     dict(plane2=('X', S_X)),
            'p2null': dict(plane2=('X', S_X), extra=zero_third_plane),
            'p23':    dict(plane2=('X', S_X), plane3=('Y', S_Y)),
            'swap':   dict(plane2=('Y', S_Y), plane3=('X', S_X)),
            'prefix': dict(plane2=('X', S_X), plane3=('Y', k), map3=False),
            'map':    dict(plane2=('X', S_X), plane3=('Y', k), map3=True),
        }
        out = {}
        for n, args in files.items():
            P.build(td / f'{n}.gguf', base, **args)
            out[n] = td / f'o_{n}'
            run(td / f'{n}.gguf', out[n])
        print('OK 1: files with a second and a third plane (map and prefix) load and decode')

        l2, l23 = logits(out['p2']), logits(out['p23'])
        assert logits(out['p2null']) == l2, 'a null third plane is NOT bit-identical to the file without it'
        print('OK 2: null third plane == file with the second plane only, bit for bit')

        a2, a23 = as_array(l2), as_array(l23)
        rel = float(np.linalg.norm(a2 - a23) / np.linalg.norm(a2))
        assert rel > 1e-3, f'the third plane has too small an effect ({rel})'
        for node in ('ffn_moe_up_p3-0', 'ffn_moe_gate_p3-1', 'ffn_moe_down_p3-3'):
            assert (out['p23'] / f'{node}.f32').exists(), f'{node} missing from the graph'
            assert not (out['p2'] / f'{node}.f32').exists(), f'{node} in the graph of a file without a third plane'
        print(f'OK 3: the third plane contributes (relative change of the logits {rel:.4f})')

        e = float(np.linalg.norm(as_array(logits(out['swap'])) - a23) / np.linalg.norm(a23))
        assert e < 2e-3 and e < rel * 0.05, f'swapping the second and third plane: relative error {e}'
        print(f'OK 4: second and third plane swapped: relative error {e:.2e} against an effect of {rel:.2e}')

        assert logits(out['prefix']) == logits(out['map']), 'prefix without a map != identity map on the first k'
        print('OK 5: third plane without a map == identity map on the first k experts, bit for bit')

        P.build(td / 'bad1.gguf', base, ('X', S_X), extra=lambda add: add('blk.1.ffn_up_exps3_map', P.slot_map([0, 1])))
        assert run(td / 'bad1.gguf', td / 'o_bad1', must_load=False) != 0, 'map without its tensor: must be rejected'
        too_many = G.tq1(np.zeros((G.NE + 1, G.FF, G.H), np.float32))
        P.build(td / 'bad2.gguf', base, ('X', S_X), extra=lambda add: add('blk.0.ffn_up_exps3.weight', too_many, G.QT.TQ1_0))
        assert run(td / 'bad2.gguf', td / 'o_bad2', must_load=False) != 0, 'more slots than experts: must be rejected'
        print('OK 6: a map without its tensor and a plane with more slots than experts are rejected')


def test_third_plane():
    main()


if __name__ == '__main__':
    main()
