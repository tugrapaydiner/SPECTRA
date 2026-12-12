from __future__ import annotations

from contextlib import contextmanager
import gzip
import hashlib
import lzma
import tempfile

import pytest

from benchmarks.sat.competition_input import admit_and_load_cnf


TEXT = "c identity\np cnf 4 4\n1 -2 0\n3\n4 0\n-1 -3 -4 0\n0\n"


def test_plain_gzip_and_xz_replay_the_same_admitted_formula(tmp_path):
    plain = tmp_path / "sample.cnf"
    zipped = tmp_path / "sample.cnf.gz"
    xz = tmp_path / "sample.cnf.xz"
    plain.write_bytes(TEXT.encode("ascii"))
    with gzip.GzipFile(filename=str(zipped), mode="wb", mtime=0) as stream:
        stream.write(TEXT.encode("ascii"))
    with lzma.open(xz, "wb", format=lzma.FORMAT_XZ) as stream:
        stream.write(TEXT.encode("ascii"))

    rows = [admit_and_load_cnf(path) for path in (plain, zipped, xz)]
    assert rows[0].clauses == rows[1].clauses == rows[2].clauses
    assert rows[0].clauses == ((1, -2), (3, 4), (-1, -3, -4), ())
    assert rows[0].receipt.semantic_sha256 == rows[1].receipt.semantic_sha256
    assert rows[0].receipt.semantic_sha256 == rows[2].receipt.semantic_sha256
    assert rows[0].receipt.dimacs_sha256 == rows[1].receipt.dimacs_sha256
    assert rows[0].receipt.dimacs_sha256 == rows[2].receipt.dimacs_sha256
    assert {row.receipt.compression for row in rows} == {"none", "gzip", "xz"}
    assert len({row.receipt.source_sha256 for row in rows}) == 3


def test_deferred_replay_checks_original_source_each_time(tmp_path):
    count = 32_769
    content = f"p cnf 3 {count}\n".encode() + (b"3 -2 1 0" + b" " * 24 + b"\n") * count
    source = tmp_path / "large.cnf.gz"
    source.write_bytes(gzip.compress(content, mtime=0))
    admitted = admit_and_load_cnf(source, defer_large=True)

    assert not isinstance(admitted.clauses, tuple)
    assert len(admitted.clauses) == count
    assert sum(row == (3, -2, 1) for row in admitted.clauses) == count
    source.write_bytes(gzip.compress(content, mtime=1))
    with pytest.raises(ValueError, match="source identity changed"):
        tuple(admitted.clauses)


def test_dense_replay_shares_repeated_signed_literals(tmp_path):
    pattern = tuple((value, -value) for value in range(1, 513))
    clauses = pattern * 32
    path = tmp_path / "dense.cnf"
    with path.open("w", encoding="ascii", newline="\n") as stream:
        stream.write(f"p cnf 512 {len(clauses)}\n")
        for a, b in clauses:
            stream.write(f"{a} {b} 0\n")

    admitted = admit_and_load_cnf(path)
    assert admitted.clauses == clauses
    assert len({id(value) for row in admitted.clauses for value in row}) <= 2 * 512


@pytest.mark.parametrize("padding", [0, 4, 65540])
def test_xz_admission_and_replay_without_temporary_storage(tmp_path, monkeypatch, padding):
    from spectra.sat.admission import admit_cnf

    source = tmp_path / "input.cnf.xz"
    content = TEXT.encode("ascii")
    compressed = lzma.compress(content[:5]) + bytes(padding) + lzma.compress(content[5:]) + bytes(padding)
    source.write_bytes(compressed)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "unavailable"))
    loaded = admit_and_load_cnf(source)
    receipt = admit_cnf(source, max_source_bytes=len(compressed), max_dimacs_bytes=len(content))
    assert loaded.receipt == receipt
    assert receipt.source_sha256 == hashlib.sha256(compressed).hexdigest()
    assert receipt.dimacs_sha256 == hashlib.sha256(content).hexdigest()
    with pytest.raises(MemoryError, match="source"):
        admit_cnf(source, max_source_bytes=len(compressed) - 1)


def test_xz_limits_and_malformed_data_fail_closed(tmp_path):
    xz = tmp_path / "sample.cnf.xz"
    with lzma.open(xz, "wb", format=lzma.FORMAT_XZ) as stream:
        stream.write(TEXT.encode("ascii"))
    with pytest.raises(MemoryError, match="source"):
        admit_and_load_cnf(xz, max_source_bytes=4)
    with pytest.raises(MemoryError, match="DIMACS"):
        admit_and_load_cnf(xz, max_dimacs_bytes=4)

    broken = tmp_path / "broken.cnf.xz"
    broken.write_bytes(b"not xz")
    with pytest.raises(lzma.LZMAError):
        admit_and_load_cnf(broken)

    truncated = xz.read_bytes()[:-8]
    xz.write_bytes(truncated)
    with pytest.raises(EOFError):
        admit_and_load_cnf(xz)
    assert xz.read_bytes() == truncated

    xz.write_bytes(lzma.compress(TEXT.encode("ascii")) + b"\x00")
    with pytest.raises(lzma.LZMAError, match="padding"):
        admit_and_load_cnf(xz)


@pytest.mark.parametrize("compression", ["none", "gzip", "xz"])
@pytest.mark.parametrize("change", ["same-size-comment", "shorter-whitespace", "growth"])
def test_replay_rejects_changed_decoded_bytes_even_when_semantics_match(
    tmp_path, monkeypatch, compression, change,
):
    from benchmarks.sat import competition_input

    content = TEXT.encode("ascii")
    suffix = {"none": ".cnf", "gzip": ".cnf.gz", "xz": ".cnf.xz"}[compression]
    source = tmp_path / ("source" + suffix)
    compress = {"none": lambda data: data, "gzip": lambda data: gzip.compress(data, mtime=0),
                "xz": lzma.compress}[compression]
    source.write_bytes(compress(content))
    changed = {"same-size-comment": content.replace(b"identity", b"IDENTITY"),
               "shorter-whitespace": content[:-1],
               "growth": content + b" " * (1 << 20)}[change]
    open_replay = competition_input._open_dimacs
    opened = []

    @contextmanager
    def mutate_before_replay(path, source_limit, decoded_limit):
        path.write_bytes(compress(changed))
        with open_replay(path, source_limit, decoded_limit) as readers:
            opened.append(readers[0]._stream)
            yield readers

    monkeypatch.setattr(competition_input, "_open_dimacs", mutate_before_replay)
    expected_error = MemoryError if change == "growth" else ValueError
    with pytest.raises(expected_error, match="DIMACS|decoded identity"):
        admit_and_load_cnf(source)
    assert opened[0].closed


@pytest.mark.parametrize("compression", ["gzip", "xz"])
def test_replay_rejects_changed_compressed_source_with_identical_decoded_bytes(
    tmp_path, monkeypatch, compression,
):
    from benchmarks.sat import competition_input

    content = TEXT.encode("ascii")
    source = tmp_path / ("source.cnf." + {"gzip": "gz", "xz": "xz"}[compression])
    if compression == "gzip":
        original = gzip.compress(content, mtime=0)
        changed = gzip.compress(content, mtime=1)
        assert len(original) == len(changed)
        assert gzip.decompress(original) == gzip.decompress(changed)
    else:
        original = lzma.compress(content)
        changed = lzma.compress(content, check=lzma.CHECK_CRC32)
        assert lzma.decompress(original) == lzma.decompress(changed)
    source.write_bytes(original)
    replay = competition_input._replay_clauses

    def mutate_source_before_replay(path, receipt, source_limit):
        source.write_bytes(changed)
        return replay(path, receipt, source_limit)

    monkeypatch.setattr(competition_input, "_replay_clauses", mutate_source_before_replay)
    with pytest.raises(ValueError, match="source identity changed"):
        admit_and_load_cnf(source)


@pytest.mark.parametrize("counts", ["1_0 1", "10 0_1"])
@pytest.mark.parametrize("compression", ["none", "gzip", "xz"])
def test_loader_rejects_header_digit_separators(tmp_path, counts, compression):
    content = f"p cnf {counts}\n1 0\n".encode("ascii")
    suffix = {"none": ".cnf", "gzip": ".cnf.gz", "xz": ".cnf.xz"}[compression]
    source = tmp_path / ("counts" + suffix)
    source.write_bytes({"none": lambda data: data,
                        "gzip": lambda data: gzip.compress(data, mtime=0),
                        "xz": lzma.compress}[compression](content))
    with pytest.raises(ValueError, match="header counts"):
        admit_and_load_cnf(source)


@pytest.mark.parametrize("counts", ["1_0 1", "10 0_1"])
def test_replay_checks_header_tokens_even_with_matching_identity(tmp_path, counts):
    from dataclasses import replace
    from benchmarks.sat import competition_input

    source = tmp_path / "counts.cnf"
    source.write_bytes(b"p cnf 10 1\n1 0\n")
    receipt = admit_and_load_cnf(source).receipt
    content = f"p cnf {counts}\n1 0\n".encode("ascii")
    source.write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    # A matching byte/semantic receipt does not make Python-only syntax DIMACS.
    receipt = replace(receipt, source_bytes=len(content), source_sha256=digest,
                      dimacs_bytes=len(content), dimacs_sha256=digest)
    with pytest.raises(ValueError, match="header counts"):
        competition_input._replay_clauses(source, receipt)


@pytest.mark.parametrize("token", [
    "+1", "-1", "01", "+01", "-01", "0", "+0", "-0", "00",
    "1_0", "++1", "+-1", "--1", "-+1", "+", "-", "1.0", "1e0",
    "١", "１", "²", "−1", "\x00", "9223372036854775808",
])
@pytest.mark.parametrize("position", ["variables", "clauses", "literal"])
def test_replay_integer_grammar_matches_admission(tmp_path, token, position):
    from dataclasses import replace
    import hashlib
    from benchmarks.sat import competition_input

    source = tmp_path / "tokens.cnf"
    source.write_bytes(b"p cnf 1 1\n1 0\n")
    original = admit_and_load_cnf(source).receipt
    if position == "variables":
        content = f"p cnf {token} 1\n1 0\n".encode("utf-8")
    elif position == "clauses":
        content = f"p cnf 1 {token}\n1 0\n".encode("utf-8")
    else:
        content = f"p cnf 1 1\n{token} 0\n".encode("utf-8")
    source.write_bytes(content)
    try:
        admitted = admit_and_load_cnf(source, max_variable_bitmap_bytes=1024)
    except (ValueError, MemoryError):
        # Byte identity alone cannot bypass the replay parser's grammar/range
        # checks. Huge variable headers are bounded by admission, while replay
        # only checks the supplied dimensions against the trusted receipt.
        digest = hashlib.sha256(content).hexdigest()
        receipt = replace(original, source_bytes=len(content), dimacs_bytes=len(content),
                          source_sha256=digest, dimacs_sha256=digest)
        with pytest.raises(ValueError):
            competition_input._replay_clauses(source, receipt)
    else:
        assert competition_input._replay_clauses(source, admitted.receipt) == admitted.clauses


@pytest.mark.parametrize(("token", "message"), [
    ("+", "non-integer"), ("-", "non-integer"),
    ("1+2", "non-integer"), ("1-2", "non-integer"),
    ("0+0", "non-integer"), ("1+-2", "non-integer"),
    ("++1", "non-integer"), ("--1", "non-integer"),
    ("+-1", "non-integer"), ("-+1", "non-integer"),
    ("1_0", "malformed integer"), ("1.0", "malformed integer"),
    ("1e0", "malformed integer"),
])
def test_replay_preserves_numeric_error_messages(tmp_path, token, message):
    from dataclasses import replace
    import hashlib
    from benchmarks.sat import competition_input

    source = tmp_path / "tokens.cnf"
    source.write_bytes(b"p cnf 2 1\n1 0\n")
    receipt = admit_and_load_cnf(source).receipt
    content = f"p cnf 2 1\n{token} 0\n".encode("ascii")
    source.write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    receipt = replace(receipt, source_bytes=len(content), dimacs_bytes=len(content),
                      source_sha256=digest, dimacs_sha256=digest)
    with pytest.raises(ValueError) as caught:
        competition_input._replay_clauses(source, receipt)
    suffix = "non-integer DIMACS token" if message == "non-integer" else "malformed integer token"
    assert str(caught.value) == f"line 2: {suffix}"
    if message == "malformed integer":
        assert caught.value.__cause__ is None
