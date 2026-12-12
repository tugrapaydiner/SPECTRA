"""Immutable original-address inputs for SPECTRA's exact-query API."""
from __future__ import annotations

from array import array
from dataclasses import dataclass, field
from itertools import chain, islice
import sys
from typing import Iterable, Sequence

from ._exact_wire import _BANK_LIMIT


_EDGE_LIMIT = 2_000_000
_EDGE_ERROR = 'edge must contain two distinct in-range exact integers'


def _freeze_edges(n: int, edges: Iterable[Sequence[int]]) -> tuple[tuple[int, int], ...]:
    if type(edges) is tuple or type(edges) is list:
        if len(edges) > _EDGE_LIMIT:
            raise ValueError('edge count exceeds native bound')
        edges = tuple(edges)
        previous = None
        for edge in edges:
            if type(edge) is not tuple or len(edge) != 2:
                break
            left, right = edge
            if (type(left) is not int or type(right) is not int
                    or not 0 <= left < right < n
                    or (previous is not None and edge <= previous)):
                break
            previous = edge
        else:
            return edges

    ordered: list[tuple[int, int]] = []
    unique: set[tuple[int, int]] | None = None
    for index, edge in enumerate(edges):
        if index == _EDGE_LIMIT:
            raise ValueError('edge count exceeds native bound')
        try:
            left, right = edge  # A generator may reuse its buffer on the next step.
        except ValueError:
            raise ValueError(_EDGE_ERROR) from None
        if (type(left) is not int or type(right) is not int
                or not 0 <= left < n or not 0 <= right < n or left == right):
            raise ValueError(_EDGE_ERROR)
        if left > right:
            pair = (right, left)
        else:
            pair = edge if type(edge) is tuple else (left, right)
        if unique is not None:
            unique.add(pair)
        elif not ordered or pair > ordered[-1]:
            ordered.append(pair)
        elif pair != ordered[-1]:  # Allocate a set only when the order breaks.
            unique = set(ordered)
            ordered.clear()
            unique.add(pair)
    return tuple(ordered) if unique is None else tuple(sorted(unique))


@dataclass(frozen=True, slots=True)
class ExactProblem:
    """A fixed simple conflict graph with one or two colours per vertex.

    Construction owns and canonicalizes the inputs. The immutable graph portion
    of SBC1 is encoded once with the admitted problem, so later request banks do
    not serialize the same fixed graph again.
    """

    n: int
    palette: int
    edges: tuple[tuple[int, int], ...]
    masks: tuple[int, ...]
    _sbc1_fixed: bytes = field(default=b'', init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        n, palette = self.n, self.palette
        if type(n) is not int or not 0 <= n <= 100_000:
            raise ValueError('n must be an exact integer in [0, 100000]')
        if type(palette) is not int or not 1 <= palette <= 64:
            raise ValueError('palette must be an exact integer in [1, 64]')

        snapshot = self.masks if type(self.masks) is tuple else tuple(islice(self.masks, n + 1))
        if len(snapshot) != n:
            raise ValueError('mask count differs from vertex count')
        palette_mask = (1 << palette) - 1 if palette < 64 else (1 << 64) - 1
        for mask in snapshot:
            if (type(mask) is not int or mask <= 0 or mask & ~palette_mask
                    or mask.bit_count() not in (1, 2)):
                raise ValueError(
                    'each original domain must contain one or two palette colours'
                )

        edge_snapshot = _freeze_edges(n, self.edges)
        masks_array = array('Q', snapshot)
        edges_array = array('I', chain.from_iterable(edge_snapshot))
        if masks_array.itemsize != 8 or edges_array.itemsize != 4:
            raise RuntimeError('platform integer arrays cannot encode SBC1')
        if sys.byteorder != 'little':
            masks_array.byteswap()
            edges_array.byteswap()

        object.__setattr__(self, 'edges', edge_snapshot)
        object.__setattr__(self, 'masks', snapshot)
        object.__setattr__(self, '_sbc1_fixed', b''.join((masks_array, edges_array)))

    @classmethod
    def create(cls, n: int, palette: int, edges: Iterable[Sequence[int]],
               masks: Iterable[int]) -> 'ExactProblem':
        return cls(n, palette, edges, masks)  # type: ignore[arg-type]

    def colors(self) -> tuple[tuple[int, ...], ...]:
        return tuple(tuple(c for c in range(self.palette) if mask >> c & 1)
                     for mask in self.masks)

    def freeze_query(self, restrictions: Iterable[Sequence[int]]) -> tuple[tuple[int, int], ...]:
        return self._freeze_query(restrictions, _BANK_LIMIT)

    def _freeze_query(self, restrictions: Iterable[Sequence[int]],
                      remaining: int) -> tuple[tuple[int, int], ...]:
        copied = []
        for item in restrictions:
            if len(copied) == remaining:
                raise ValueError('query exceeds one million pins')
            if type(item) is tuple:
                row = item
            else:
                vertex, mask = item
                row = (vertex, mask)
            if (len(row) != 2 or type(row[0]) is not int or not 0 <= row[0] < self.n
                    or type(row[1]) is not int or not 0 <= row[1] < 1 << 64):
                raise ValueError('query must contain in-range vertex/uint64-mask pairs')
            copied.append(row)
        return tuple(copied)

    def check(self, labels: bytes, query: Iterable[Sequence[int]] = ()) -> bool:
        """Check a complete label vector against original inputs only."""
        try:
            frozen = self.freeze_query(query)
            if type(labels) is not bytes or len(labels) != self.n:
                return False
            allowed = list(self.masks)
            for vertex, mask in frozen:
                allowed[vertex] &= mask
            if any(color >= self.palette or not ((allowed[v] >> color) & 1)
                   for v, color in enumerate(labels)):
                return False
            return all(labels[left] != labels[right] for left, right in self.edges)
        except (TypeError, ValueError, OverflowError):
            return False
