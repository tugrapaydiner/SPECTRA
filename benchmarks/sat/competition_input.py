"""Admit and load official SAT Competition CNF files without bypassing receipts.

Admission records the source and decoded identities for plain, gzip and XZ
inputs. Replay binds the original clause order to those identities.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import hashlib
from pathlib import Path

from spectra.sat.binary_core import Clause
from spectra.sat.admission import (
    _open_dimacs,
    CNFAdmission,
    DEFAULT_MAX_DIMACS_BYTES,
    DEFAULT_MAX_SOURCE_BYTES,
    DEFAULT_MAX_VARIABLE_BITMAP_BYTES,
    admit_cnf,
)

_READ_CHUNK = 1 << 20


@dataclass(frozen=True)
class _ReplayedClauses:
    """Each complete pass verifies the decoded rows and original bytes."""

    source: Path
    receipt: CNFAdmission
    source_limit: int

    def __len__(self) -> int:
        return self.receipt.declared_clauses

    def __iter__(self) -> Iterator[Clause]:
        return _iter_clauses(self.source, self.receipt, self.source_limit)


@dataclass(frozen=True)
class AdmittedCNF:
    receipt: CNFAdmission
    clauses: tuple[Clause, ...] | _ReplayedClauses

    @property
    def nvars(self) -> int:
        return self.receipt.declared_variables


def _positive(value: int, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive exact integer")
    return value


def _source_identity(path: Path, limit: int) -> tuple[int, str]:
    total = 0
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(_READ_CHUNK):
            total += len(chunk)
            if total > limit:
                raise MemoryError("source file exceeds max_source_bytes")
            digest.update(chunk)
    return total, digest.hexdigest()


def _iter_clauses(path: Path, receipt: CNFAdmission, max_source_bytes: int) -> Iterator[Clause]:
    clauses_seen = 0
    current: list[int] = []
    shared_literals = None
    header_seen = False
    declared_variables = declared_clauses = 0
    semantic = hashlib.sha256()
    line_number = 0

    with _open_dimacs(path, max_source_bytes, receipt.dimacs_bytes) as (reader, compression, _):
        if compression != receipt.compression:
            raise ValueError("replay compression differs from admission receipt")
        while raw_line := reader.readline():
            line_number += 1
            try:
                stripped = raw_line.decode("ascii").strip()
            except UnicodeDecodeError as error:
                raise ValueError(f"line {line_number}: DIMACS must be ASCII") from error
            if not stripped:
                continue
            if stripped.startswith("c"):
                if current:
                    raise ValueError(
                        f"line {line_number}: comment inside an unfinished clause"
                    )
                continue
            if stripped.startswith("p"):
                if header_seen:
                    raise ValueError(f"line {line_number}: duplicate DIMACS header")
                fields = stripped.split()
                if len(fields) != 4 or fields[:2] != ["p", "cnf"]:
                    raise ValueError(f"line {line_number}: expected 'p cnf N M'")
                try:
                    if any(character not in "+-0123456789"
                           for token in fields[2:] for character in token):
                        raise ValueError("malformed integer token")
                    declared_variables = int(fields[2], 10)
                    declared_clauses = int(fields[3], 10)
                except ValueError as error:
                    raise ValueError(
                        f"line {line_number}: invalid DIMACS header counts"
                    ) from error
                if declared_variables < 0 or declared_clauses < 0:
                    raise ValueError(
                        f"line {line_number}: header counts must be non-negative"
                    )
                semantic.update(
                    f"p cnf {declared_variables} {declared_clauses}\n".encode("ascii")
                )
                if (0 < declared_variables <= 131_072
                        and declared_variables <= 2 * receipt.used_variables
                        and receipt.literal_occurrences >= max(32_768, 8 * declared_variables)):
                    # A dense signed lookup shares repeated integer objects across clause tuples.
                    shared_literals = list(range(-declared_variables, declared_variables + 1))
                header_seen = True
                continue
            if not header_seen:
                raise ValueError(f"line {line_number}: clause data precedes header")

            for token in stripped.split():
                # Valid tokens take the C-level digit scan. Preserve the original
                # error classification for malformed sign sequences on the cold path.
                if not token.lstrip("+-").isdigit() and any(
                    character not in "+-0123456789" for character in token
                ):
                    raise ValueError(f"line {line_number}: malformed integer token")
                try:
                    literal = int(token, 10)
                except ValueError as error:
                    raise ValueError(
                        f"line {line_number}: non-integer DIMACS token"
                    ) from error
                if literal:
                    if abs(literal) > declared_variables:
                        raise ValueError(
                            f"line {line_number}: literal exceeds declared variables"
                        )
                    if shared_literals is not None:
                        literal = shared_literals[literal + declared_variables]
                    current.append(literal)
                    continue
                row = tuple(current)
                clauses_seen += 1
                semantic.update(b" ".join(str(value).encode("ascii") for value in row))
                if row:
                    semantic.update(b" ")
                semantic.update(b"0\n")
                current = []
                yield row

    if reader.count != receipt.dimacs_bytes or reader.hash.hexdigest() != receipt.dimacs_sha256:
        raise ValueError("replay decoded identity differs from admission receipt")
    if not header_seen:
        raise ValueError("missing DIMACS header")
    if current:
        raise ValueError("unterminated final clause")
    if declared_variables != receipt.declared_variables:
        raise ValueError("replay variable count differs from admission receipt")
    if declared_clauses != receipt.declared_clauses or clauses_seen != declared_clauses:
        raise ValueError("replay clause count differs from admission receipt")
    if semantic.hexdigest() != receipt.semantic_sha256:
        raise ValueError("replay semantic identity differs from admission receipt")
    if _source_identity(path, max_source_bytes) != (receipt.source_bytes, receipt.source_sha256):
        raise ValueError("source identity changed during admission or replay")


def _replay_clauses(path: Path, receipt: CNFAdmission,
                    max_source_bytes: int = DEFAULT_MAX_SOURCE_BYTES) -> tuple[Clause, ...]:
    return tuple(_iter_clauses(path, receipt, max_source_bytes))


def admit_and_load_cnf(
    path: str | Path,
    *,
    max_source_bytes: int = DEFAULT_MAX_SOURCE_BYTES,
    max_dimacs_bytes: int = DEFAULT_MAX_DIMACS_BYTES,
    max_variable_bitmap_bytes: int = DEFAULT_MAX_VARIABLE_BITMAP_BYTES,
    defer_large: bool = False,
) -> AdmittedCNF:
    """Return clauses bound to the decoded bytes and rechecked source receipt.

    Large deferred inputs recheck both identities on each complete iteration.
    The final source recheck detects persistent changes during admission/replay;
    it is not a filesystem lock or an atomic snapshot against hostile writers.
    """
    max_source_bytes = _positive(max_source_bytes, "max_source_bytes")
    max_dimacs_bytes = _positive(max_dimacs_bytes, "max_dimacs_bytes")
    max_variable_bitmap_bytes = _positive(
        max_variable_bitmap_bytes, "max_variable_bitmap_bytes"
    )
    source = Path(path).resolve(strict=True)
    if not source.is_file():
        raise ValueError("CNF source must be a regular file")

    receipt = admit_cnf(
        source,
        max_source_bytes=max_source_bytes,
        max_dimacs_bytes=max_dimacs_bytes,
        max_variable_bitmap_bytes=max_variable_bitmap_bytes,
    )
    # Larger inputs bypass the specialized proof and model searches.
    if (defer_large and receipt.dimacs_bytes > 1 << 20 and receipt.declared_clauses > 32_768
            and not receipt.empty_clauses):
        return AdmittedCNF(receipt, _ReplayedClauses(source, receipt, max_source_bytes))
    return AdmittedCNF(receipt, _replay_clauses(source, receipt, max_source_bytes))
