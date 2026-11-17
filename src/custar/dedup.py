"""--runMode inputAlignmentsFromBAM --bamRemoveDuplicatesType UniqueIdentical|UniqueIdenticalNotMulti: STAR 2.7.2a's
bamRemoveDuplicates on a coordinate-sorted BAM file of pairs: Processed.out.bam, the same records with 0x400 on the
duplicates (pairs of unique mappers with the same starts, flags and CIGARs, all but the best AS), and on the
multimappers with UniqueIdentical."""

from __future__ import annotations

import struct
from functools import cmp_to_key
from pathlib import Path

from .signal import _read_bam_raw

M32 = 0xFFFFFFFF


def _u32(b, o) -> int:
    return struct.unpack_from("<I", b, o)[0]


def _cmp(a, b) -> int:
    return (a > b) - (a < b)


def _aux_int(b, o, tag: bytes):
    """bam_aux2i of a tag (None when absent)."""
    bs = _u32(b, o)
    lname = b[o + 12]
    fl = _u32(b, o + 16)
    ncig = fl & 0xFFFF
    lseq = _u32(b, o + 20)
    p = o + 36 + lname + 4 * ncig + (lseq + 1) // 2 + lseq
    end = o + 4 + bs
    fmt = {ord("c"): "<b", ord("C"): "<B", ord("s"): "<h", ord("S"): "<H", ord("i"): "<i", ord("I"): "<I"}
    size = {ord("A"): 1, ord("c"): 1, ord("C"): 1, ord("s"): 2, ord("S"): 2, ord("i"): 4, ord("I"): 4, ord("f"): 4}
    while p + 3 <= end:
        t, ty = bytes(b[p : p + 2]), b[p + 2]
        v = p + 3
        if t == tag:
            return struct.unpack_from(fmt[ty], b, v)[0] if ty in fmt else 0
        if ty in size:
            p = v + size[ty]
        elif ty in (ord("Z"), ord("H")):
            while b[v]:
                v += 1
            p = v + 1
        elif ty == ord("B"):
            st = b[v]
            cnt = _u32(b, v + 1)
            p = v + 5 + cnt * (1 if st in b"cC" else 2 if st in b"sS" else 4)
        else:
            return None
    return None


class _Rec:
    """The fields of a record that the comparisons read (STAR's uint32 views of it)."""

    __slots__ = ("o", "lname", "name", "flag_off", "pos", "ncig", "cig", "lseq", "seq_off")

    def __init__(self, b, o):
        self.o = o
        self.lname = b[o + 12]
        self.name = bytes(b[o + 36 : o + 36 + self.lname])
        self.flag_off = o + 16
        self.pos = _u32(b, o + 8)
        self.ncig = _u32(b, o + 16) & 0xFFFF
        self.cig = [_u32(b, o + 36 + self.lname + 4 * i) for i in range(self.ncig)]
        self.lseq = _u32(b, o + 20)
        self.seq_off = o + 36 + self.lname + 4 * self.ncig


def _flag(b, r: _Rec) -> int:
    return _u32(b, r.flag_off) >> 16


def _start_ext(r: _Rec) -> int:  # funStartExtendS
    return (r.pos - (r.cig[0] >> 4)) & M32 if r.cig and (r.cig[0] & 15) == 4 else r.pos


def _cig_ext(r: _Rec) -> list:  # funCigarExtendS (as STAR: the S lengths added to the encoded neighbours)
    c = r.cig
    n = len(c)
    if c and (c[0] & 15) == 4:
        out = list(c[1:])
        out[0] = (out[0] + ((c[0] >> 4) << 4)) & M32
    else:
        out = list(c)
    if c and (c[n - 1] & 15) == 4:
        out = out[:-1]
        out[-1] = (out[-1] + ((c[n - 1] >> 4) << 4)) & M32
    return out


def remove_duplicates(bam_in, bam_out, opt, level: int = 1) -> None:
    from .bamout import BamWriter

    mark_multi = {"UniqueIdentical": True, "UniqueIdenticalNotMulti": False}.get(opt.bamRemoveDuplicatesType)
    if mark_multi is None:
        raise ValueError("--bamRemoveDuplicatesType: UniqueIdentical or UniqueIdenticalNotMulti")
    nb = opt.bamRemoveDuplicatesMate2basesN
    header, recs, offs = _read_bam_raw(bam_in)
    b = bytearray(recs)

    def names_cmp(x, y):  # funCompareNames
        c = _cmp(x.lname, y.lname)
        if c:
            return c
        c = _cmp(x.name, y.name)
        if c:
            return c
        return _cmp(_flag(b, x) & 0x80, _flag(b, y) & 0x80)

    def seq_cmp(a2, b2):
        sa, sb = a2.seq_off, b2.seq_off
        if (_flag(b, a2) & 0x10) == 0:
            ii = 1
            while ii < nb:
                c = _cmp(b[sa + ii // 2], b[sb + ii // 2])
                if c:
                    return c
                ii += 2
            if nb % 2 > 0:
                return _cmp(b[sa + ii // 2] >> 4, b[sb + ii // 2] >> 4)
        else:
            ii = (a2.lseq - nb) & M32
            if ii % 2 > 0:
                c = _cmp(b[sa + ii // 2] & 15, b[sb + ii // 2] & 15)
                if c:
                    return c
                ii += 1
            while ii < a2.lseq:
                c = _cmp(b[sa + ii // 2], b[sb + ii // 2])
                if c:
                    return c
                ii += 2
        return 0

    def pair_cmp(p, q):  # funCompareCoordFlagCigarSeq
        a1, a2 = p
        b1, b2 = q
        for x, y in ((_start_ext(a1), _start_ext(b1)), (_start_ext(a2), _start_ext(b2)),
                     (_flag(b, a1), _flag(b, b1)), (_flag(b, a2), _flag(b, b2))):
            c = _cmp(x, y)
            if c:
                return c
        for x, y in ((a1, b1), (a2, b2)):
            ca, cb = _cig_ext(x), _cig_ext(y)
            c = _cmp(len(ca), len(cb))
            if c:
                return c
            for u, v in zip(ca, cb, strict=False):
                c = _cmp(u, v)
                if c:
                    return c
        return seq_cmp(a2, b2)

    def toggle(r: _Rec):
        v = _u32(b, r.flag_off) ^ (0x400 << 16)
        struct.pack_into("<I", b, r.flag_off, v)

    def collapse(group):
        group.sort(key=cmp_to_key(names_cmp))
        pairs = [(group[2 * i], group[2 * i + 1]) for i in range(len(group) // 2)]
        pairs.sort(key=cmp_to_key(pair_cmp))
        b_score, b_p = -999, 0
        for pp, (r1, _r2) in enumerate(pairs):
            s1 = _aux_int(b, r1.o, b"AS")
            if s1 > b_score:
                b_score, b_p = s1, pp
            if pp == len(pairs) - 1 or pair_cmp(pairs[pp], pairs[pp + 1]) != 0:
                toggle(pairs[b_p][1])
                toggle(pairs[b_p][0])
                b_score = -999

    group: list = []
    right_max = 0
    chr_s = None
    for o in offs.tolist():
        n_mult = _aux_int(b, o, b"NH") or 0
        if n_mult == 1 or (n_mult > 1 and mark_multi):
            struct.pack_into("<I", b, o + 16, _u32(b, o + 16) | (0x400 << 16))
        chr_e = _u32(b, o + 4)
        left_e = _u32(b, o + 8)
        right_e = _u32(b, o + 28)
        if chr_s is None:
            chr_s = chr_e
        if chr_e != chr_s or (right_max > 0 and left_e > right_max):
            collapse(group)
            right_max = 0
            chr_s = chr_e
            group = []
        if n_mult == 1:
            group.append(_Rec(b, o))
            if right_e > left_e:
                right_max = max(right_max, right_e)
    collapse(group)
    with BamWriter(Path(bam_out), level=level) as w:
        w.write(header + bytes(b))
