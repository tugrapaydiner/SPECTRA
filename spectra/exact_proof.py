"""Public standard-library SBP1 verifier, independent of the native solver.

No compiler imports, native index, saved feasibility result, SCC certificate or
answer bank. Literal 2*v denotes the lower available colour; 2*v+1 the higher
(or the unavailable alternative for a singleton). All integers are little endian.
"""
from __future__ import annotations

from itertools import islice, pairwise
import struct

HEADER = struct.Struct('<4sIII')


def _proof_header(payload: bytes, n: int, offset: int, size: int) -> tuple[int, int, int]:
    """Check SBP1 inside a byte range already bounded by the caller."""
    if not HEADER.size <= size <= 20 + 16*n:
        raise ValueError('invalid bounded proof buffer')
    magic, kind, left, right = HEADER.unpack_from(payload, offset)
    if magic != b'SBP1' or size != HEADER.size + 4*(left+right):
        raise ValueError('proof header/length differs')
    if kind == 1:
        if left != 1 or right != 0:
            raise ValueError('empty-domain proof needs one original vertex')
    elif kind in (2, 3):
        if not 1 <= left <= 2*n or not 1 <= right <= 2*n:
            raise ValueError('path size outside original literal count')
    else:
        raise ValueError('unsupported proof kind')
    return kind, left, right


def decode_proof(payload: bytes, n: int) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    if type(n) is not int or not 0 <= n <= 100_000:
        raise ValueError('invalid original variable count')
    if type(payload) is not bytes:
        raise ValueError('invalid bounded proof buffer')
    kind, left, right = _proof_header(payload, n, 0, len(payload))
    first = struct.unpack_from(f'<{left}I', payload, HEADER.size)
    second = struct.unpack_from(f'<{right}I', payload, HEADER.size + 4 * left)
    return kind, first, second


def _counted(values, limit):
    for index, value in enumerate(values):
        if index == limit:
            raise ValueError('input limit exceeded')
        yield value


def _bounded(values, limit):
    """Only a plain tuple has a fixed count that we can trust here."""
    if type(values) is tuple:
        if len(values) > limit:
            raise ValueError('input limit exceeded')
        return values
    return _counted(values, limit)


def _colour_bit(masks: tuple[int, ...], literal: int) -> int:
    domain = masks[literal // 2]
    low = domain & -domain
    return domain ^ low if literal & 1 else low


def _proof_requirements(masks: tuple[int, ...], certificate: bytes):
    """Return the original edges and restricted root domains required by SBP1."""
    kind, left, right = decode_proof(certificate, len(masks))
    needed = set()
    if kind == 1:
        if left[0] >= len(masks):
            return None
        return needed, ((left[0], 0),)

    bound = 2 * len(masks)
    for path in (left, right):
        if any(x >= bound for x in path) or len(set(path)) != len(path):
            return None
        for before, after in pairwise(path):
            u, v = before // 2, after // 2
            if u == v:
                if before != 2*u+1 or after != 2*u or masks[u].bit_count() != 1:
                    return None
                continue
            bit = _colour_bit(masks, before)
            if not bit or bit != _colour_bit(masks, after ^ 1):
                return None
            needed.add((u, v) if u < v else (v, u))
    if kind == 3:
        if left[0] != right[-1] or left[-1] != right[0] or left[-1] != (left[0] ^ 1):
            return None
        return needed, ()

    if left[-1] != (right[-1] ^ 1):
        return None
    roots = tuple((x // 2, _colour_bit(masks, x)) for x in (left[0], right[0]))
    if any(not bit for _, bit in roots):
        return None
    return needed, roots


def verify_answer(problem, query, status: str, labels: bytes, certificate: bytes) -> bool:
    """Reject invalid input/evidence; check truth only from original constraints.

    `visited`/timing counters are not evidence and are intentionally not inputs.
    A valid proof can remain valid under stronger restrictions; mere difference
    from a previous byte string does not make a proof fresh or stale.
    """
    try:
        n, k = problem.n, problem.palette
        if type(n) is not int or not 0 <= n <= 100_000 or type(k) is not int or not 1 <= k <= 64:
            return False
        if type(labels) is not bytes or type(certificate) is not bytes:
            return False
        masks = problem.masks
        if type(masks) is not tuple:
            masks = tuple(islice(masks, n + 1))
        if len(masks) != n or any(
            type(d) is not int or d <= 0 or d >> k or d.bit_count() > 2 for d in masks
        ):
            return False

        if status == 'SAT_VERIFIED':
            sat = True
            needed, roots = set(), ()
            if certificate or len(labels) != n:
                return False
        elif status == 'UNSAT_VERIFIED' and not labels:
            sat = False
            required = _proof_requirements(masks, certificate)
            if required is None:
                return False
            needed, roots = required
        else:
            return False

        for u, v in _bounded(problem.edges, 2_000_000):
            if (type(u) is not int or type(v) is not int
                    or not 0 <= u < n or not 0 <= v < n or u == v):
                return False
            if sat:
                if labels[u] == labels[v]:
                    return False
            elif needed:
                needed.discard((u, v) if u < v else (v, u))
        if needed:
            return False

        allowed = list(masks)
        for vertex, domain in _bounded(query, 1_000_000):
            if (type(vertex) is not int or not 0 <= vertex < n or
                    type(domain) is not int or not 0 <= domain < 1 << 64):
                return False
            allowed[vertex] &= domain
        if sat:
            return all((mask >> c) & 1 for mask, c in zip(allowed, labels))
        return all(allowed[v] == bit for v, bit in roots)
    except (ValueError, TypeError, AttributeError, OverflowError, struct.error):
        return False
