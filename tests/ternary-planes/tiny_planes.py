#!/usr/bin/env python3
"""Tiny qwen35moe GGUF with a second and a third expert plane (ffn_X_exps2/exps3 + maps), for the CPU tests.

Starts from the trunk written by tiny_model.py (mode 'base') and ADDS, for every layer and projection:
  ffn_X_exps2 [K2, ...] + ffn_X_exps2_map   (subset S2 of the experts, slots in the given order)
  ffn_X_exps3 [K3, ...] + ffn_X_exps3_map   (subset S3)
The planes are random TQ1_0 tensors with a smaller scale than the first ones.
"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'gguf-py')); sys.path.insert(0, str(HERE))
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType as QT  # noqa: E402
import tiny_model as G  # noqa: E402

PROJ = (('gate', (G.FF, G.H)), ('up', (G.FF, G.H)), ('down', (G.H, G.FF)))


_CACHE = {}


def plane_bytes(tag, il, name, shape, subset):
    """Plane `tag` ('X' or 'Y') of (layer, projection): the same bytes in every file, rows in the slot order of
    `subset` (so the roles of the second and third plane can be SWAPPED)."""
    k = (tag, il, name)
    if k not in _CACHE:
        r = np.random.default_rng(ord(tag) * 1000 + il * 10 + len(name))
        sc = 0.5 if tag == 'X' else 0.25
        _CACHE[k] = G.tq1((r.standard_normal((G.NE,) + shape) * sc).astype(np.float32))
    return np.ascontiguousarray(_CACHE[k][list(subset)])


def slot_map(subset, n=G.NE):
    m = np.full((n, 1), -1.0, np.float32)
    for slot, e in enumerate(subset):
        m[e, 0] = float(slot)
    return m


def build(out: Path, base: Path, plane2=None, plane3=None, map3=True, extra=None, kv=None):
    """plane2/plane3: (tag, list of experts): the tag 'X'|'Y' selects the bytes of the plane, the list the slot order;
    the same for every projection and layer; None = no plane.
    map3=False: the third plane is a PREFIX (the first experts, in the order 0..k-1), without a map tensor.
    extra: callable(add) for further tensors; kv: further uint32 keys."""
    rd = GGUFReader(str(base))
    w = GGUFWriter(path=None, arch='qwen35moe')
    for f in rd.fields.values():
        if f.name.startswith('GGUF.') or f.name in ('general.architecture',):
            continue
        w.add_key_value(f.name, f.contents(), f.types[0], sub_type=f.types[-1] if len(f.types) > 1 else None)
    for kk, vv in (kv or {}).items():  # extra uint32 keys (e.g. <arch>.expert_count2)
        w.add_uint32(kk, int(vv))
    data = []

    def add(name, arr, dtype=None):
        if dtype is None:
            w.add_tensor_info(name, list(arr.shape), arr.dtype, int(arr.nbytes))
        else:
            w.add_tensor_info(name, list(arr.shape), arr.dtype, int(arr.nbytes), raw_dtype=dtype)
        data.append(arr)

    for t in rd.tensors:
        arr = np.array(t.data)
        add(t.name, arr, None if t.tensor_type in (QT.F32, QT.F16) else t.tensor_type)
    for il in range(G.NL):
        p = f'blk.{il}.'
        for name, shape in PROJ:
            if plane2 is not None:
                add(p + f'ffn_{name}_exps2.weight', plane_bytes(plane2[0], il, name, shape, plane2[1]), QT.TQ1_0)
                add(p + f'ffn_{name}_exps2_map', slot_map(plane2[1]))
            if plane3 is not None:
                add(p + f'ffn_{name}_exps3.weight', plane_bytes(plane3[0], il, name, shape, plane3[1]), QT.TQ1_0)
                if map3:
                    add(p + f'ffn_{name}_exps3_map', slot_map(plane3[1]))
    if extra:
        extra(add)
    w.open_output_file(out); w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
    for d in data:
        w.write_tensor_data(np.ascontiguousarray(d))
    w.close()
