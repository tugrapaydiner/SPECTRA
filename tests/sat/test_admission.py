from __future__ import annotations

from contextlib import contextmanager
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys

import pytest

from spectra.sat.admission import _BoundedReader, admit_cnf, main


def write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="ascii")
    return path


def test_general_cnf_receipt_is_deterministic_and_preserves_irregular_clauses(
    tmp_path,
):
    path = write(
        tmp_path / "mixed.cnf",
        """c retained identity
p cnf 5 6
1 0
-1 2 0
3 -4 5 0
2 2 -3 0
4 -4 0
0
""",
    )
    first = admit_cnf(path)
    second = admit_cnf(path)
    assert first == second
    assert first.schema == "spectra.general_cnf_admission.v1"
    assert first.problem_class == "GENERAL_CNF"
    assert first.spectra_role == "hybrid_solver_required"
    assert first.declared_variables == 5
    assert first.declared_clauses == 6
    assert first.used_variables == 5
    assert first.literal_occurrences == 11
    assert first.empty_clauses == 1
    assert first.unit_clauses == 1
    assert first.binary_clauses == 2
    assert first.long_clauses == 2
    assert first.maximum_clause_length == 3
    assert first.clauses_with_duplicate_literals == 1
    assert first.tautological_clauses == 1
    assert len(first.source_sha256) == len(first.dimacs_sha256) == 64
    assert len(first.semantic_sha256) == 64


def test_clause_polarity_counts_repeated_literals_and_resets_at_each_terminator(tmp_path):
    source = tmp_path / "signs.cnf"
    source.write_bytes(
        b"p cnf 3 7\n0 1\n1 0 -2 -2 0\n"
        b"1 -1 0\n2 3 -2 -3 0\n-3\n0\n+1 +2 -3 0\n"
    )
    receipt = admit_cnf(source)
    assert receipt.horn_clauses == 4
    assert receipt.dual_horn_clauses == 5
    assert receipt.clauses_with_duplicate_literals == 2
    assert receipt.tautological_clauses == 2


def test_clauses_can_span_lines_and_gzip_has_separate_source_identity(tmp_path):
    plain = write(tmp_path / "binary.cnf", "p cnf 3 2\n1\n-2 0\n3 0\n")
    zipped = tmp_path / "binary.cnf.gz"
    with gzip.GzipFile(filename=str(zipped), mode="wb", mtime=0) as stream:
        stream.write(plain.read_bytes())

    direct = admit_cnf(plain)
    compressed = admit_cnf(zipped)
    assert direct.problem_class == compressed.problem_class == "BINARY_CNF"
    assert direct.spectra_role == compressed.spectra_role == "binary_core_candidate"
    assert direct.semantic_sha256 == compressed.semantic_sha256
    assert direct.dimacs_sha256 == compressed.dimacs_sha256
    assert direct.source_sha256 != compressed.source_sha256
    assert compressed.compression == "gzip"


@pytest.mark.parametrize("compressed", [False, True])
def test_source_identity_describes_the_bytes_that_were_parsed(tmp_path, monkeypatch, compressed):
    content = b"p cnf 2 1\n1 -2 0\n"
    replacement = b"p cnf 1 1\n-1 0\n"
    original = gzip.compress(content, mtime=0) if compressed else content
    changed = gzip.compress(replacement, mtime=0) if compressed else replacement
    path = tmp_path / ("changing.cnf.gz" if compressed else "changing.cnf")
    path.write_bytes(original)
    original_open = Path.open
    replaced = False

    class ReplacingReader:
        def __init__(self, stream):
            self.stream = stream

        def __getattr__(self, name):
            return getattr(self.stream, name)

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            self.close()

        def close(self):
            nonlocal replaced
            self.stream.close()
            if not replaced:
                replaced = True
                with original_open(path, "wb") as stream:
                    stream.write(changed)

    def replace_after_read(self, mode="r", *args, **kwargs):
        stream = original_open(self, mode, *args, **kwargs)
        return ReplacingReader(stream) if self == path and mode == "rb" else stream

    monkeypatch.setattr(Path, "open", replace_after_read)
    receipt = admit_cnf(path)
    assert replaced
    assert receipt.source_bytes == len(original)
    assert receipt.source_sha256 == hashlib.sha256(original).hexdigest()
    assert receipt.dimacs_bytes == len(content)
    assert receipt.dimacs_sha256 == hashlib.sha256(content).hexdigest()
    assert receipt.declared_variables == receipt.used_variables == 2


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("1 0\n", "precedes header"),
        ("p cnf 1 1\n2 0\n", "exceeds declared"),
        ("p cnf 1 1\n1\n", "unterminated"),
        ("p cnf 1 2\n1 0\n", "declared 2 clauses"),
        ("p cnf 1 1\n1 0\n0\n", "more clauses"),
        ("p cnf 1 1\n1\nc no\n0\n", "unfinished clause"),
        ("p sat 1 1\n1 0\n", "expected 'p cnf"),
        ("p cnf -1 0\n", "non-negative"),
        ("p cnf 0 -1\n", "non-negative"),
        ("p cnf 1 1\n1x 0\n", "non-integer"),
    ],
)
def test_malformed_dimacs_is_rejected(tmp_path, text, message):
    path = write(tmp_path / "bad.cnf", text)
    with pytest.raises(ValueError, match=message):
        admit_cnf(path)


def test_byte_and_index_limits_fail_closed(tmp_path):
    path = write(tmp_path / "small.cnf", "p cnf 9 1\n9 0\n")
    with pytest.raises(MemoryError, match="source"):
        admit_cnf(path, max_source_bytes=4)
    with pytest.raises(MemoryError, match="DIMACS"):
        admit_cnf(path, max_dimacs_bytes=4)
    with pytest.raises(MemoryError, match="variable bitmap"):
        admit_cnf(path, max_variable_bitmap_bytes=1)


@pytest.mark.parametrize("compressed", [False, True])
def test_source_read_is_bounded_and_closed_on_failure(tmp_path, monkeypatch, compressed):
    content = b"c " + b" " * 5000 + b"\np cnf 0 0\n"
    raw = gzip.compress(content, mtime=0) if compressed else content
    path = tmp_path / ("bounded.cnf.gz" if compressed else "bounded.cnf")
    path.write_bytes(raw)
    original_open = Path.open

    class GuardedStream(io.BytesIO):
        def read(self, size=-1):
            assert 0 <= size <= 17 - self.tell()
            return super().read(size)

        def readline(self, size=-1):
            assert 0 < size <= 17 - self.tell()
            return super().readline(size)

        def close(self):
            self.consumed = self.tell()
            super().close()

    stream = GuardedStream(raw)
    monkeypatch.setattr(Path, "open", lambda self, *args, **kwargs:
                        stream if self == path else original_open(self, *args, **kwargs))
    with pytest.raises(MemoryError, match="source file exceeds max_source_bytes"):
        admit_cnf(path, max_source_bytes=16)
    assert stream.closed
    assert stream.consumed == 17


def test_gzip_source_identity_includes_all_members_and_padding(tmp_path):
    header, body = b"p cnf 2 1\n", b"1 -2 0\n"
    raw = gzip.compress(header, mtime=0) + gzip.compress(body, mtime=0) + b"\0" * 9
    path = tmp_path / "members.cnf.gz"
    path.write_bytes(raw)
    receipt = admit_cnf(path, max_source_bytes=len(raw), max_dimacs_bytes=len(header + body))
    assert receipt.source_bytes == len(raw)
    assert receipt.source_sha256 == hashlib.sha256(raw).hexdigest()
    assert receipt.dimacs_sha256 == hashlib.sha256(header + body).hexdigest()
    assert receipt.used_variables == 2
    with pytest.raises(MemoryError, match="source"):
        admit_cnf(path, max_source_bytes=len(raw) - 1)


def test_decompressed_read_is_bounded_before_allocating_the_next_line():
    class GuardedStream(io.BytesIO):
        def readline(self, size=-1):
            # A small synthetic stream exposes the allocation contract without
            # actually expanding a huge gzip member in the test process.
            assert 0 < size <= 17 - self.tell()
            return super().readline(size)

    stream = GuardedStream(b"p cnf 1 1\n" + b"1 " * 1000)
    reader = _BoundedReader(stream, 16)
    assert reader.readline() == b"p cnf 1 1\n"
    with pytest.raises(MemoryError, match="DIMACS"):
        reader.readline()
    assert stream.tell() == 17


@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("trailing_newline", [False, True])
def test_exact_decoded_byte_limit_accepts_eof_without_changing_identity(
    tmp_path, compressed, trailing_newline,
):
    content = b"p cnf 1 1\n1 0" + (b"\n" if trailing_newline else b"")
    path = tmp_path / ("limit.cnf.gz" if compressed else "limit.cnf")
    path.write_bytes(gzip.compress(content, mtime=0) if compressed else content)
    original = admit_cnf(path)
    assert admit_cnf(path, max_dimacs_bytes=len(content)) == original
    assert admit_cnf(path, max_dimacs_bytes=sys.maxsize) == original
    assert admit_cnf(path, max_dimacs_bytes=sys.maxsize + 1) == original
    with pytest.raises(MemoryError, match="DIMACS"):
        admit_cnf(path, max_dimacs_bytes=len(content) - 1)


@pytest.mark.parametrize("prefix", [b"c ", b" ", b"p cnf 1 1\n1 "])
def test_gzip_long_physical_line_stops_at_decoded_budget(tmp_path, monkeypatch, prefix):
    from spectra.sat import admission

    path = tmp_path / "long-line.cnf.gz"
    path.write_bytes(gzip.compress(prefix + b" " * (1 << 20), mtime=0))
    opened = []
    original_gzip = gzip.GzipFile

    class GuardedGzip:
        def __init__(self, stream):
            self.stream = stream
            self.decoded = 0

        def readline(self, size=-1):
            assert 0 < size <= 65 - self.decoded
            line = self.stream.readline(size)
            self.decoded += len(line)
            return line

        def close(self):
            self.stream.close()

    @contextmanager
    def guarded_gzip(*args, **kwargs):
        with original_gzip(*args, **kwargs) as stream:
            guarded = GuardedGzip(stream)
            opened.append(guarded)
            yield guarded

    monkeypatch.setattr(admission.gzip, "GzipFile", guarded_gzip)
    with pytest.raises(MemoryError, match="DIMACS"):
        admit_cnf(path, max_dimacs_bytes=64)
    assert opened[0].decoded == 65
    assert opened[0].stream.closed


@pytest.mark.parametrize("compressed", [False, True])
def test_bounded_read_still_rejects_non_ascii_dimacs(tmp_path, compressed):
    content = b"p cnf 1 1\n1 0\nc " + "\u00e9".encode("utf-8")
    path = tmp_path / ("non-ascii.cnf.gz" if compressed else "non-ascii.cnf")
    path.write_bytes(gzip.compress(content, mtime=0) if compressed else content)
    with pytest.raises(ValueError, match="DIMACS must be ASCII"):
        admit_cnf(path, max_dimacs_bytes=len(content))


def test_comments_and_whitespace_do_not_change_semantic_identity(tmp_path):
    canonical = b"p cnf 2 3\n1 -2 0\n0\n2 0\n"
    first = tmp_path / "a.cnf"
    first.write_bytes(canonical)
    second = tmp_path / "b.cnf"
    second.write_bytes(
        b"c comment\r\n\n  p cnf 2 3\n  +01\n-2 0\n0   +02   -0\r\n c final comment\n"
    )
    windows = tmp_path / "windows.cnf"
    windows.write_bytes(canonical.replace(b" ", b"\t").replace(b"\n", b"\r\n"))
    assert admit_cnf(windows).semantic_sha256 == hashlib.sha256(canonical).hexdigest()
    a = admit_cnf(first)
    b = admit_cnf(second)
    assert a.semantic_sha256 == b.semantic_sha256 == hashlib.sha256(canonical).hexdigest()
    assert a.dimacs_sha256 != b.dimacs_sha256


def test_cli_refuses_to_overwrite_receipt(tmp_path, capsys):
    path = write(tmp_path / "small.cnf", "p cnf 1 1\n1 0\n")
    output = tmp_path / "receipt.json"
    main((str(path), "--out", str(output)))
    printed = json.loads(capsys.readouterr().out)
    retained = json.loads(output.read_text())
    assert printed == retained
    with pytest.raises(FileExistsError):
        main((str(path), "--out", str(output)))


@pytest.mark.parametrize("counts", ["1_0 1", "10 0_1", "\u0661 1", "1 \u0661"])
@pytest.mark.parametrize("compressed", [False, True])
def test_header_counts_reject_python_separators_and_non_ascii_digits(
    tmp_path, counts, compressed,
):
    content = f"p cnf {counts}\n1 0\n".encode("utf-8")
    path = tmp_path / ("counts.cnf.gz" if compressed else "counts.cnf")
    path.write_bytes(gzip.compress(content, mtime=0) if compressed else content)
    with pytest.raises(ValueError, match="header counts|ASCII"):
        admit_cnf(path)


@pytest.mark.parametrize(
    ("counts", "body", "expected"),
    [("+1 01", "1 0\n", (1, 1)), ("01 +1", "1 0\n", (1, 1)),
     ("-0 +0", "", (0, 0))],
)
@pytest.mark.parametrize("compressed", [False, True])
def test_header_counts_preserve_supported_signed_and_zero_padded_integers(
    tmp_path, counts, body, expected, compressed,
):
    content = f"p cnf {counts}\n{body}".encode("ascii")
    path = tmp_path / ("counts.cnf.gz" if compressed else "counts.cnf")
    path.write_bytes(gzip.compress(content, mtime=0) if compressed else content)
    receipt = admit_cnf(path)
    assert (receipt.declared_variables, receipt.declared_clauses) == expected


def test_numeric_token_fast_path_matches_strict_reference_byte_space():
    from itertools import chain, product
    from spectra.sat.admission import _parse_int

    def reference(token):
        try:
            value = int(token.decode("ascii"), 10)
        except (UnicodeDecodeError, ValueError) as error:
            raise ValueError("line 7: non-integer DIMACS token") from error
        if any(byte not in b"+-0123456789" for byte in token):
            raise ValueError("line 7: malformed integer token")
        return value

    def outcome(parse, token):
        try:
            return ("value", parse(token))
        except ValueError as error:
            return ("error", str(error), type(error.__cause__).__name__)

    # Every one/two-byte token includes non-ASCII, ASCII whitespace, NUL,
    # signs, and separators. Longer combinations cover repeated signs and
    # Python's accepted underscore syntax without broadening DIMACS grammar.
    samples = chain(
        (b"",),
        (bytes((a,)) for a in range(256)),
        (bytes((a, b)) for a in range(256) for b in range(256)),
        (bytes(row) for width in (3, 4) for row in product(b"+-01_ \t", repeat=width)),
        (str(value).encode("ascii") for value in (-(1 << 64), 1 << 64, 10 ** 200)),
        (text.encode("utf-8") for text in ("١", "１", "²", "−1", "\u00a01")),
        (b"9" * 5000,),
    )
    for token in samples:
        assert outcome(lambda value: _parse_int(value, line_number=7), token) == outcome(reference, token), token
