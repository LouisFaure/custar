from __future__ import annotations

from pathlib import Path

import pytest

DATA = Path(__file__).parent / "data"


def has_ref(ref: Path) -> bool:
    """The reference file is there, as itself or as its MD5 (ref.md5: the large ones, see make_test_data.sh)."""
    return ref.exists() or ref.with_name(ref.name + ".md5").exists()


def same_file(mine: Path, ref: Path) -> bool:
    """mine has the bytes of the reference file, or the MD5 that stands for it."""
    if ref.exists():
        return mine.read_bytes() == ref.read_bytes()
    import hashlib

    with open(mine, "rb") as f:
        digest = hashlib.file_digest(f, "md5").hexdigest()
    return digest == ref.with_name(ref.name + ".md5").read_text().split()[0]


def need(*paths: str) -> list[Path]:
    out = [DATA / p for p in paths]
    missing = [str(p) for p in out if not p.exists()]
    if missing:
        pytest.skip(f"test data missing (scripts/make_test_data.sh): {missing[0]}")
    return out


@pytest.fixture(scope="session")
def chr19_dense():
    from custar.genome import Genome

    (d,) = need("star_chr19_dense")
    return Genome.load(d)


@pytest.fixture(scope="session")
def chr19_sparse():
    from custar.genome import Genome

    (d,) = need("star_chr19_sparse2")
    return Genome.load(d)
