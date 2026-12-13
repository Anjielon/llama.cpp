#!/usr/bin/env python3
"""CPU test of the GGUF key dequant_on_load.tensors (small tensors stored quantized, used by the graph as F32).

  GRAPH_PROBE=build/bin/test-graph-probe python3 tests/ternary-planes/test_dequant_on_load.py

A tiny model whose norms, ssm_a and ssm_conv1d are stored as TQ1_0 (one mode each: copy, truncate, truncate_negexp,
transposed) must give logits BIT-IDENTICAL to the same model with the dequantized values stored as F32. Malformed entries
must be rejected.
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
from gguf import GGUFReader, GGUFWriter, quants, GGMLQuantizationType as QT  # noqa: E402
import tiny_model as G  # noqa: E402

PROBE = os.environ.get('GRAPH_PROBE', str(ROOT / 'build' / 'bin' / 'test-graph-probe'))
KEY = 'dequant_on_load.tensors'


def rewrite(base, out, replace, entries):
    """Copy of `base` with the tensors in `replace` ({name: (array, type or None)}) and the key `entries`."""
    rd = GGUFReader(str(base))
    w = GGUFWriter(str(out), 'qwen35moe')
    for f in rd.fields.values():
        if not f.name.startswith('GGUF.') and f.name != 'general.architecture':
            w.add_key_value(f.name, f.contents(), f.types[0], sub_type=f.types[-1] if len(f.types) > 1 else None)
    if entries:
        w.add_array(KEY, entries)
    for t in rd.tensors:
        kind = None if t.tensor_type in (QT.F32, QT.F16) else t.tensor_type
        data, kind = replace.get(t.name, (np.array(t.data), kind))
        w.add_tensor(t.name, np.ascontiguousarray(data), raw_dtype=kind)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def run(gguf, out):
    out.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([PROBE, str(gguf), str(out), '16', 'none'], capture_output=True, text=True)
    return r, (open(out / 'logits.f32', 'rb').read() if r.returncode == 0 else None)


def main():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        base = td / 'base.gguf'
        G.build(base, ROOT / 'models' / 'ggml-vocab-llama-spm.gguf', 'base')
        rng = np.random.default_rng(3)
        stored, plain, entries = {}, {}, []

        def add(name, values, ne, mode, expand):
            """values: array to store as TQ1_0; expand: dequantized array -> F32 array seen by the graph."""
            q = G.tq1(values)
            stored[name] = (q, QT.TQ1_0)
            plain[name] = (expand(quants.dequantize(q, QT.TQ1_0)).astype(np.float32), None)
            entries.append(f'{name}|{ne[0]}|{ne[1]}|{mode}')

        for il in range(G.NL):
            p = f'blk.{il}.'
            norm = rng.choice([0.9, 0.0, -0.9], size=(1, G.H), p=[0.8, 0.1, 0.1]).astype(np.float32)
            add(p + 'attn_norm.weight', norm, (G.H, 1), 'copy', lambda d: d.reshape(-1))
            if (il + 1) % 4 == 0:
                wide = np.full((1, 256), 1.1, np.float32)
                add(p + 'attn_q_norm.weight', wide, (G.HD, 1), 'truncate', lambda d: d.reshape(-1)[:G.HD])
                continue
            logs = np.resize(np.float32([0.3, -0.3, 0.0, 0.3]), (1, 256))
            add(p + 'ssm_a', logs, (G.SSM_DT, 1), 'truncate_negexp',
                lambda d: -np.exp(d.reshape(-1)[:G.SSM_DT].astype(np.float64)))
            conv = (rng.standard_normal((G.SSM_CONV, G.CONV_DIM)) * 0.3).astype(np.float32)
            add(p + 'ssm_conv1d.weight', conv, (G.SSM_CONV, G.CONV_DIM), 'transposed', lambda d: d.T)

        rewrite(base, td / 'stored.gguf', stored, entries)
        rewrite(base, td / 'plain.gguf', plain, None)
        (rs, ls), (rp, lp) = run(td / 'stored.gguf', td / 'o_stored'), run(td / 'plain.gguf', td / 'o_plain')
        assert rs.returncode == 0 and rp.returncode == 0, (rs.stderr + rp.stderr)[-1500:]
        assert ls == lp, 'dequantized on load != the same values stored as F32'
        assert lp != run(base, td / 'o_base')[1], 'the replaced tensors have no effect'
        print(f'OK {len(entries)} tensors dequantized on load == the same values stored as F32, bit for bit')

        malformed = ('blk.0.attn_norm.weight|256|1|unknown', 'missing.weight|256|1|copy', 'blk.0.attn_norm.weight')
        for i, bad in enumerate(malformed):
            rewrite(base, td / f'bad{i}.gguf', stored, entries[1:] + [bad])
            r, _ = run(td / f'bad{i}.gguf', td / f'o_bad{i}')
            assert r.returncode != 0 and KEY in r.stdout + r.stderr, f'{bad!r} must be rejected'
        print('OK unknown mode, missing tensor and malformed entry are rejected')


def test_dequant_on_load():
    main()


if __name__ == '__main__':
    main()
