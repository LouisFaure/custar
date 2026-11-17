from __future__ import annotations

from pathlib import Path

import pytest

DATA = Path(__file__).parent / "data"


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
