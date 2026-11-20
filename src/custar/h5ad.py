"""STARsolo matrices as .h5ad files (``--soloOutFormat h5ad``), their counts compressed on the GPU.

Ported from GATAC 0.2.0 (``gatac.io.write_h5ad`` and ``CSRWriter``, BSD-3-Clause, Louis Faure). The CSR arrays of
``X`` and of the layers are stored with HDF5's shuffle + deflate filters: each chunk is byte-shuffled, compressed by
nvCOMP's Deflate (through cubam), framed as a zlib stream (header, Deflate body, Adler-32) and written as it is with
h5py's ``write_direct_chunk``, so h5py, anndata and any HDF5 reader read the file as usual. A chunk holds 64 KiB (the
most nvCOMP's batched Deflate takes in one stream; GATAC's are 4 MiB). anndata writes ``obs``, ``var`` and ``uns``
(gzip on the CPU). The file replaces an existing one only once it is complete.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

CHUNK_BYTES = 1 << 16
LEVEL = 2  # nvCOMP's Deflate algorithm (cubam: 7 GB/s on an A100, 17% larger than zlib's level 6)


def _write_dataset(group, key: str, values) -> None:
    """``group[key]`` = the cupy 1-D array ``values``, shuffle + deflate, chunks compressed on the GPU."""
    import cupy as cp
    from cubam.bgzf import _adler32_spans, _deflate_spans

    dt = np.dtype(values.dtype)
    n = int(values.size)
    if n == 0:
        group.create_dataset(key, shape=(0,), dtype=dt)
        return
    elems = CHUNK_BYTES // dt.itemsize
    # (resizable: a chunk may then be larger than the data, as for a small matrix)
    d = group.create_dataset(key, shape=(n,), maxshape=(None,), dtype=dt, chunks=(elems,), compression="gzip",
                             compression_opts=1, shuffle=True)
    k = -(-n // elems)
    padded = cp.zeros(k * elems, dt)  # (the edge chunk is stored full size, as HDF5 does)
    padded[:n] = values
    raw = padded.view(cp.uint8)
    if dt.itemsize > 1:  # HDF5's shuffle: byte b of every element of a chunk together
        raw = cp.ascontiguousarray(raw.reshape(k, elems, dt.itemsize).transpose(0, 2, 1)).reshape(-1)
    off = cp.arange(k, dtype=cp.int64) * CHUNK_BYTES
    size = cp.full(k, CHUNK_BYTES, dtype=cp.int64)
    body, boff, bsize = _deflate_spans(raw, off, size, LEVEL)
    adler = _adler32_spans(raw, off, size).get()
    host, boff, bsize = body.get(), boff.get(), bsize.get()
    for i in range(k):
        a = int(adler[i])
        stream = b"\x78\x01" + host[boff[i] : boff[i] + bsize[i]].tobytes() + a.to_bytes(4, "big")
        d.id.write_direct_chunk((i * elems,), stream)


def _write_csr(parent, key: str, indptr: np.ndarray, indices, data, shape) -> None:
    """anndata's csr_matrix encoding at ``parent[key]``; indices and data (cupy) compressed on the GPU."""
    g = parent.create_group(key)
    g.attrs.update({"encoding-type": "csr_matrix", "encoding-version": "0.1.0", "shape": np.array(shape)})
    _write_dataset(g, "data", data)
    _write_dataset(g, "indices", indices)
    g.create_dataset("indptr", data=indptr.astype(np.int32 if indptr[-1] <= np.iinfo(np.int32).max else np.int64))


def write_h5ad(path, indptr: np.ndarray, indices, values: dict, obs, var, uns=None) -> None:
    """An .h5ad of a CSR count matrix: ``values`` maps the name of each count to its values (cupy, the entries of
    ``indices``): the first is X, the others are layers. obs and var: pandas DataFrames."""
    import anndata as ad
    import h5py

    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp.h5ad")
    meta = path.with_name(f".{path.name}.{os.getpid()}.meta.h5ad")
    shape = (len(obs), len(var))
    names = list(values)
    try:
        ad.AnnData(obs=obs, var=var, uns=uns or {}).write_h5ad(str(meta), compression="gzip")
        with h5py.File(meta, "r") as src, h5py.File(tmp, "w") as dst:
            for k in src:
                src.copy(src[k], dst, k)
            dst.attrs.update(src.attrs)
            _write_csr(dst, "X", indptr, indices, values[names[0]], shape)
            if len(names) > 1:
                layers = dst["layers"] if "layers" in dst else dst.create_group("layers")
                layers.attrs.update({"encoding-type": "dict", "encoding-version": "0.1.0"})
                for name in names[1:]:
                    _write_csr(layers, name, indptr, indices, values[name], shape)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
        meta.unlink(missing_ok=True)
