"""Each stage against the STAR oracle (tests/oracle): seeds, windows, and the final transcripts of every read."""

from __future__ import annotations

from conftest import DATA, need


def test_seeds_and_windows(capsys):
    from oracle_stages import main

    need("star_chr19_dense", "reads_se.fq", "oracle_se_dense/windows.tsv")
    main(DATA / "star_chr19_dense", DATA / "reads_se.fq", DATA / "oracle_se_dense", 3000)
    out = capsys.readouterr().out
    assert "seeds: 3000/3000 identical" in out
    assert "windows: 3000/3000 identical" in out


def test_final_single_end():
    from oracle_compare import run

    need("star_chr19_dense", "reads_se.fq", "oracle_se_dense/final.tsv")
    assert run(DATA / "star_chr19_dense", DATA / "reads_se.fq", DATA / "oracle_se_dense") == 0


def test_final_pairs():
    from oracle_compare import run

    need("star_chr19_dense", "pe_1.fq", "pe_2.fq", "oracle_pe_dense/final.tsv")
    assert run(DATA / "star_chr19_dense", DATA / "pe_1.fq", DATA / "oracle_pe_dense", None, DATA / "pe_2.fq") == 0
