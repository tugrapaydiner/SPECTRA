"""Canonical SBC1 packing remains byte-stable and fails closed."""
from __future__ import annotations

from itertools import repeat
import struct

import pytest

from spectra.exact import (
    ExactProblem,
    pack_frozen_query_bank,
    pack_query_bank,
    pack_session_packet,
    pack_validated_session_packet,
    unpack_session_packet,
    verify_certified_output,
)

_HEADER = struct.Struct('<4s7I')
_PROOF_HEADER = struct.Struct('<4sIII')
_OUTPUT_HEADER = struct.Struct('<4sIQ')


def _scalar_reference(problem: ExactProblem,
                      rows: tuple[tuple[tuple[int, int], ...], ...]) -> bytes:
    pins = sum(map(len, rows))
    size = (_HEADER.size + 8 * problem.n + 8 * len(problem.edges)
            + 4 * (len(rows) + 1) + 12 * pins)
    payload = bytearray(size)
    _HEADER.pack_into(payload, 0, b'SBC1', problem.n, problem.palette,
                      len(problem.edges), len(rows), pins, 0, 0)
    masks_at = _HEADER.size
    edges_at = masks_at + 8 * problem.n
    offsets_at = edges_at + 8 * len(problem.edges)
    vertices_at = offsets_at + 4 * (len(rows) + 1)
    allowed_at = vertices_at + 4 * pins
    for index, mask in enumerate(problem.masks):
        struct.pack_into('<Q', payload, masks_at + 8 * index, mask)
    for index, (left, right) in enumerate(problem.edges):
        struct.pack_into('<II', payload, edges_at + 8 * index, left, right)
    cursor = 0
    struct.pack_into('<I', payload, offsets_at, 0)
    for row_index, row in enumerate(rows):
        for vertex, mask in row:
            struct.pack_into('<I', payload, vertices_at + 4 * cursor, vertex)
            struct.pack_into('<Q', payload, allowed_at + 8 * cursor, mask)
            cursor += 1
        struct.pack_into('<I', payload, offsets_at + 4 * (row_index + 1), cursor)
    return bytes(payload)


def test_problem_construction_owns_canonical_fixed_bytes():
    edges = ((0, 1), (0, 2), (1, 2))
    problem = ExactProblem.create(3, 3, edges, (0b011, 0b110, 0b101))
    assert problem.edges is edges
    assert len(problem._sbc1_fixed) == 8 * problem.n + 8 * len(problem.edges)

    direct = ExactProblem(3, 3, ((2, 1), [0, 2], (1, 2)),
                          (0b011, 0b110, 0b101))
    assert direct.edges == ((0, 2), (1, 2))
    with pytest.raises(ValueError, match='distinct'):
        ExactProblem(2, 2, ((0, 0),), (0b11, 0b11))


def test_graph_keeps_each_edge_when_a_generator_reuses_its_buffer():
    def edges():
        pair = [0, 1]
        yield pair
        pair[:] = [2, 1]
        yield pair

    problem = ExactProblem.create(3, 2, edges(), repeat(3, 3))
    assert problem.edges == ((0, 1), (1, 2))
    assert not problem.check(bytes((0, 0, 1)))
    assert problem.check(bytes((0, 1, 0)))
    assert pack_session_packet(problem, ((),)) == _scalar_reference(problem, ((),))


def test_graph_rejects_excess_masks_and_edge_fields_without_reading_on():
    def extra():
        yield from (1, 2, 1)
        raise AssertionError('consumed input after the first excess value')

    with pytest.raises(ValueError, match='mask count'):
        ExactProblem.create(2, 2, (), extra())
    with pytest.raises(ValueError, match='distinct'):
        ExactProblem.create(3, 2, (extra(),), (1, 1, 1))


def test_graph_counts_duplicate_edges_toward_the_input_limit():
    def edges():
        yield from repeat((1, 0), 2_000_001)
        raise AssertionError('consumed input after the first excess edge')

    with pytest.raises(ValueError, match='edge count'):
        ExactProblem.create(2, 2, edges(), (1, 1))


def test_bulk_session_packet_is_byte_identical_to_scalar_reference():
    problem = ExactProblem.create(
        5, 4,
        ((0, 1), (0, 4), (1, 3), (2, 4)),
        (0b0011, 0b0110, 0b1100, 0b1001, 0b0101),
    )
    rows = (
        (),
        ((4, 0b0101), (0, 0b0001), (4, 0b0001)),
        ((2, (1 << 63) | 0b0100),),
        ((1, 0),),
    )
    expected = _scalar_reference(problem, rows)
    assert pack_validated_session_packet(problem, rows) == expected
    assert pack_session_packet(problem, rows) == expected
    assert pack_session_packet(problem, (iter(row) for row in rows)) == expected
    decoded, decoded_rows = unpack_session_packet(expected)
    assert decoded == problem
    assert decoded_rows == rows


def test_validated_packer_rechecks_even_a_forged_problem_object():
    malformed = object.__new__(ExactProblem)
    for name, value in (
        ('n', 2), ('palette', 2), ('edges', ((1, 0),)),
        ('masks', (0b11, 0b11)), ('_sbc1_fixed', b''),
    ):
        object.__setattr__(malformed, name, value)
    with pytest.raises(ValueError, match='sorted unique'):
        pack_validated_session_packet(malformed, ((),))


def test_validated_packet_rejects_stale_masks_or_edges():
    source = ExactProblem.create(3, 2, ((0, 1),), (1, 2, 1))
    for changed in (
        ExactProblem.create(3, 2, ((0, 1),), (1, 1, 1)),
        ExactProblem.create(3, 2, ((0, 2),), (1, 2, 1)),
    ):
        object.__setattr__(changed, '_sbc1_fixed', source._sbc1_fixed)
        with pytest.raises(ValueError, match='fixed graph'):
            pack_validated_session_packet(changed, ((),))


def test_validated_packet_uses_the_graph_checked_before_reading_queries():
    problem = ExactProblem.create(2, 2, ((0, 1),), (1, 2))
    expected = _scalar_reference(problem, ((),))

    def rows():
        other = ExactProblem.create(2, 2, ((0, 1),), (1, 1))
        object.__setattr__(problem, '_sbc1_fixed', other._sbc1_fixed)
        yield ()

    assert pack_validated_session_packet(problem, rows()) == expected


def test_packet_limits_fail_before_iterating_large_rows_or_pins():
    problem = ExactProblem.create(1, 1, (), (1,))

    class TooManyRows:
        def __len__(self):
            return 1_000_001

        def __iter__(self):
            raise AssertionError('row iterator should not be opened')

    class TooManyPins:
        def __len__(self):
            return 1_000_001

        def __iter__(self):
            raise AssertionError('pin iterator should not be opened')

    for pack in (pack_session_packet, pack_validated_session_packet, pack_query_bank):
        with pytest.raises(ValueError, match='supported bound'):
            pack(problem, TooManyRows())
        with pytest.raises(ValueError, match='supported bound'):
            pack(problem, (TooManyPins(),))
    with pytest.raises(ValueError, match='exceeds'):
        pack_frozen_query_bank(problem.n, TooManyRows())


def test_frozen_bank_stops_at_the_first_excess_row():
    def rows():
        yield from repeat((), 1_000_001)
        raise AssertionError('read past the first excess row')

    with pytest.raises(ValueError, match='exceeds'):
        pack_frozen_query_bank(1, rows())


def test_query_bank_counts_pins_across_unsized_rows():
    problem = ExactProblem.create(1, 1, (), (1,))

    def pins():
        yield from repeat((0, 1), 1_000_000)
        raise AssertionError('read past the first excess pin')

    with pytest.raises(ValueError, match='exceeds'):
        pack_query_bank(problem, (((0, 1),), pins()))


def test_query_writers_preserve_frozen_and_iterable_contracts():
    problem = ExactProblem.create(2, 2, ((0, 1),), (3, 3))
    rows = ((), ((1, 1 << 63), (1, 3)), ())
    expected = struct.pack('<4s9I2Q', b'SBQ1', 3, 2, 0, 0, 0, 2, 2, 1, 1, 1 << 63, 3)
    assert pack_query_bank(problem, (iter(row) for row in rows)) == expected
    assert pack_frozen_query_bank(problem.n, iter(rows)) == expected
    for bad in (([(1, 3)],), (([1, 3],),), (((True, 3),),), (((1, True),),)):
        with pytest.raises(ValueError):
            pack_frozen_query_bank(problem.n, bad)
        with pytest.raises(ValueError):
            pack_validated_session_packet(problem, bad)


def test_empty_domain_proof_with_out_of_range_vertex_fails_cleanly():
    problem = ExactProblem.create(1, 1, (), (1,))
    proof = _PROOF_HEADER.pack(b'SBP1', 1, 1, 0) + struct.pack('<I', 1)
    output = (_OUTPUT_HEADER.pack(b'SCQ2', 1, 1) + b'\x00\x00'
              + struct.pack('<I', len(proof)) + proof)
    assert verify_certified_output(problem, ((),), output) is False
