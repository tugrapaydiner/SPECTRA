"""SBQ1 query-bank codec and shared SBC1 restriction columns."""
from __future__ import annotations

from array import array
from itertools import pairwise, repeat
import struct
import sys
from typing import Iterable, Iterator, Sequence

QUERY_BANK_HEADER = struct.Struct('<4sIII')
QUERY_BANK_MAGIC = b'SBQ1'
_BANK_LIMIT = 1_000_000
_BOUND_ERROR = 'query bank exceeds supported bound of one million rows or pins'
_PIN_ERROR = 'query must contain in-range vertex/uint64-mask pairs'


def _query_columns(n: int, rows: Iterable[Iterable[Sequence[int]]], *,
                   frozen: bool) -> tuple[array, array, array]:
    """Build the little-endian restriction columns shared by SBQ1 and SBC1."""
    try:
        if len(rows) > _BANK_LIMIT:  # type: ignore[arg-type]
            raise ValueError(_BOUND_ERROR)
    except TypeError:
        pass  # Unsized inputs are checked as they arrive.
    except OverflowError:
        raise ValueError(_BOUND_ERROR) from None

    offsets = array('I', [0])
    vertices = array('I')
    masks = array('Q')
    if offsets.itemsize != 4 or masks.itemsize != 8:
        raise RuntimeError('platform integer arrays cannot encode query columns')

    for row in rows:
        if len(offsets) > _BANK_LIMIT:
            raise ValueError(_BOUND_ERROR)
        try:
            if len(row) > _BANK_LIMIT - len(vertices):  # type: ignore[arg-type]
                raise ValueError(_BOUND_ERROR)
        except TypeError:
            pass
        except OverflowError:
            raise ValueError(_BOUND_ERROR) from None
        if frozen and type(row) is not tuple:
            raise ValueError('frozen query rows must be exact tuples')
        for pin in row:
            if len(vertices) == _BANK_LIMIT:
                raise ValueError(_BOUND_ERROR)
            if frozen and (type(pin) is not tuple or len(pin) != 2):
                raise ValueError('frozen query pins must be exact pairs')
            try:
                vertex, mask = pin
            except ValueError:
                raise ValueError(_PIN_ERROR) from None
            if (type(vertex) is not int or not 0 <= vertex < n or
                    type(mask) is not int or not 0 <= mask < 1 << 64):
                raise ValueError('invalid frozen query pin' if frozen else _PIN_ERROR)
            vertices.append(vertex)
            masks.append(mask)
        offsets.append(len(vertices))

    if sys.byteorder != 'little':
        offsets.byteswap()
        vertices.byteswap()
        masks.byteswap()
    return offsets, vertices, masks


def _pack_query_bank(n: int, rows: Iterable[Iterable[Sequence[int]]], *,
                     frozen: bool) -> bytes:
    if type(n) is not int or not 0 <= n <= 1_000_000:
        raise ValueError('n must be an exact bounded nonnegative integer')
    offsets, vertices, masks = _query_columns(n, rows, frozen=frozen)
    header = QUERY_BANK_HEADER.pack(QUERY_BANK_MAGIC, len(offsets) - 1, len(vertices), 0)
    return b''.join((header, offsets, vertices, masks))


def pack_frozen_query_bank(n: int,
                           rows: Iterable[tuple[tuple[int, int], ...]]) -> bytes:
    """Pack SBQ1 from exact tuple rows, checking every pin against the vertex count."""
    return _pack_query_bank(n, rows, frozen=True)


def unpack_query_bank(payload: bytes, n: int) -> tuple[tuple[tuple[int, int], ...], ...]:
    """Strict Python reference decoder used by tests and artifact inspection."""
    if type(payload) is not bytes or type(n) is not int or n < 0:
        raise ValueError('query bank requires immutable bytes and nonnegative n')
    if len(payload) < QUERY_BANK_HEADER.size + 4:
        raise ValueError('truncated query bank')
    magic, count, pins, reserved = QUERY_BANK_HEADER.unpack_from(payload)
    expected = QUERY_BANK_HEADER.size + 4 * (count + 1) + 12 * pins
    if magic != QUERY_BANK_MAGIC or reserved != 0 or expected != len(payload):
        raise ValueError('query bank header or length differs')
    if count > _BANK_LIMIT or pins > _BANK_LIMIT:
        raise ValueError('query bank count exceeds supported bound')
    return _QueryRows(payload, n, count, pins, QUERY_BANK_HEADER.size, session=False).unpack()


def _column(data: memoryview, code: str) -> memoryview:
    if sys.byteorder == 'little':
        return data.cast(code)
    values = array(code)
    values.frombytes(data)
    values.byteswap()
    return memoryview(values)


class _QueryRows:
    """Validate both wire formats up front and read pins from the original bytes."""

    def __init__(self, payload: bytes, n: int, count: int, pins: int, offset_at: int,
                 *, session: bool) -> None:
        self.count = count
        vertex_at = offset_at + 4 * (count + 1)
        mask_at = vertex_at + 4 * pins
        offset_error = 'session packet offsets differ' if session else 'query bank offsets differ'
        if not pins:
            if payload.count(0, offset_at) != vertex_at - offset_at:
                raise ValueError(offset_error)
            self.offsets: Sequence[int] = ()
            return

        view = memoryview(payload)
        offsets = _column(view[offset_at:vertex_at], 'I')
        if offsets[0] != 0 or offsets[-1] != pins or any(a > b for a, b in pairwise(offsets)):
            raise ValueError(offset_error)
        vertices = _column(view[vertex_at:mask_at], 'I')
        if max(vertices) >= n:
            raise ValueError(_PIN_ERROR if session else 'query bank vertex outside graph')
        self.offsets = offsets
        self.vertices = vertices
        self.masks = _column(view[mask_at:], 'Q')

    def __iter__(self) -> Iterator[Iterable[tuple[int, int]]]:
        return self._rows() if self.offsets else repeat((), self.count)

    def _rows(self) -> Iterator[Iterable[tuple[int, int]]]:
        vertices, masks = self.vertices, self.masks
        for begin, end in pairwise(self.offsets):
            if begin == end:
                yield ()
            elif end == begin + 1:
                yield ((vertices[begin], masks[begin]),)
            else:
                yield zip(vertices[begin:end], masks[begin:end])

    def unpack(self) -> tuple[tuple[tuple[int, int], ...], ...]:
        return tuple(map(tuple, self)) if self.offsets else ((),) * self.count
