"""Bounded LRAT refutations of binary and direct pigeonhole encodings."""
from __future__ import annotations

from collections import defaultdict
from io import BytesIO
from itertools import combinations
from pathlib import Path
from typing import NamedTuple

from benchmarks.sat.competition_input import admit_and_load_cnf
from benchmarks.sat.lrat import LRATWriter, ProofLimit


def _find_core(nvars, clauses):
    if nvars > 4096 or len(clauses) > 20_000:
        return None
    occurrences = defaultdict(list)
    literal_count = 0
    for index, clause in enumerate(clauses):
        variables = [abs(literal) for literal in clause]
        literal_count += len(clause)
        if (not clause or len(clause) > 12 or literal_count > 200_000
                or len(set(variables)) != len(variables)):
            return None
        for variable in variables:
            occurrences[variable].append(index)

    # Bits in the same block occur together in every clause that mentions them.
    by_occurrences = defaultdict(list)
    for variable in sorted(occurrences):
        by_occurrences[tuple(occurrences[variable])].append(variable)
    blocks = list(by_occurrences.values())
    if not 3 <= len(blocks) <= 128 or any(len(block) > 6 for block in blocks):
        return None
    position = {v: (g, bit) for g, block in enumerate(blocks) for bit, v in enumerate(block)}
    domains = [set(range(1 << len(block))) for block in blocks]
    forbidden = defaultdict(set)
    for clause in clauses:
        values = {}
        for literal in clause:
            group, bit = position[abs(literal)]
            values[group] = values.get(group, 0) | ((literal < 0) << bit)
        if len(values) == 1:
            (group, value), = values.items()
            domains[group].discard(value)
        elif len(values) == 2:
            left, right = sorted(values)
            forbidden[left, right].add((values[left], values[right]))
        else:
            return None

    def incompatible(left, a, right, b):
        if left > right:
            left, a, right, b = right, b, left, a
        return (a, b) in forbidden.get((left, right), ())

    remaining = 1_000_000
    for anchor, domain in enumerate(domains):
        size = len(domain)
        if not 2 <= size <= 24 or size >= len(blocks):
            continue
        slots = sorted(domain)
        aligned = [(anchor, slots)]
        for group, values in enumerate(domains):
            if group == anchor or len(values) != size:
                continue
            images = []
            for a in slots:
                remaining -= size
                if remaining < 0:
                    return None
                partners = [b for b in values if incompatible(anchor, a, group, b)]
                if len(partners) != 1:
                    break
                images.append(partners[0])
            if len(set(images)) != size:
                continue
            remaining -= size * len(aligned)
            if remaining < 0:
                return None
            if all(incompatible(other, a, group, b)
                   for other, prior in aligned for a, b in zip(prior, images)):
                aligned.append((group, images))
                if len(aligned) == size + 1:
                    return [(blocks[g], choices) for g, choices in aligned]
    return None


def _find_direct_core(admitted):
    receipt = admitted.receipt
    if (admitted.nvars > 4096 or not 4 <= receipt.long_clauses <= 1024
            or not 18 <= receipt.binary_clauses <= 65_536):
        return None
    rows = defaultdict(list)
    conflicts = defaultdict(dict)
    for number, clause in enumerate(admitted.clauses, 1):
        if len(clause) == 2:
            a, b = -clause[0], -clause[1]
            conflicts[a][b] = conflicts[b][a] = number
        elif 3 <= len(clause) <= 24 and len(set(map(abs, clause))) == len(clause):
            rows[len(clause)].append((number, clause))

    remaining = 1_000_000
    for width, choices in rows.items():
        if width > 16:
            continue
        for index in range(len(choices) - width):
            cover, anchor = choices[index]
            cells, covers, used = [anchor], [cover], set(map(abs, anchor))
            for number, row in choices[index + 1:]:
                remaining -= width * (width + len(cells))
                if remaining < 0:
                    return None
                if not used.isdisjoint(map(abs, row)):
                    continue
                # Align each row with the anchor using original binary exclusions.
                aligned = []
                for literal in anchor:
                    neighbors = conflicts.get(literal, {})
                    partners = [v for v in row if v in neighbors]
                    if len(partners) != 1:
                        break
                    aligned.append(partners[0])
                if len(set(aligned)) != width:
                    continue
                if any(b not in conflicts[a] for prior in cells[1:] for a, b in zip(prior, aligned)):
                    continue
                cells.append(aligned)
                covers.append(number)
                used.update(map(abs, row))
                if len(cells) == width + 1:
                    mutex = {(p, q, h): conflicts[a][b] for p, q in combinations(range(len(cells)), 2)
                             for h, (a, b) in enumerate(zip(cells[p], cells[q]))}
                    return cells, covers, mutex

    remaining = min(remaining, 100_000)
    for width, choices in rows.items():
        for index in range(len(choices) - width):
            group = choices[index:index + width + 1]
            cells = [row for _, row in group]
            remaining -= width * len(cells)
            if remaining < 0:
                return None
            if len({abs(v) for row in cells for v in row}) != width * len(cells):
                continue
            # Encoders often keep the same hole order even when auxiliaries link the choices.
            mutex, remaining = _chained_mutex(cells, conflicts, remaining)
            if mutex is not None:
                return cells, [number for number, _ in group], mutex
    return None


def _chained_mutex(cells, conflicts, remaining):
    mutex = {}
    for h, column in enumerate(zip(*cells)):
        for p, first in enumerate(column[:-1]):
            others = column[p + 1:]
            direct = conflicts.get(first, {})
            missing = {-v for v in others if v not in direct}
            remaining -= len(others)
            if remaining < 0:
                return None, remaining
            if missing:
                parents, remaining = _implication_parents(first, missing, conflicts, remaining)
                if parents is None:
                    return None, remaining
            for q, other in enumerate(others, p + 1):
                if other in direct:
                    mutex[p, q, h] = direct[other]
                else:
                    hints, literal = [], -other
                    while literal != first:
                        literal, reason = parents[literal]
                        hints.append(reason)
                    remaining -= len(hints)
                    if remaining < 0:
                        return None, remaining
                    hints.reverse()
                    mutex[p, q, h] = hints
    return mutex, remaining


def _implication_parents(first, missing, conflicts, remaining):
    queue, parents = [first], {first: None}
    for source in queue:
        for blocked, reason in conflicts.get(source, {}).items():
            remaining -= 1
            if remaining < 0:
                return None, remaining
            implied = -blocked
            if implied in parents or blocked in parents:
                continue  # A consistent trail gives unit hints up to the final conflict.
            parents[implied] = (source, reason)
            missing.discard(implied)
            if not missing:
                return parents, remaining
            queue.append(implied)
    return None, remaining


def _clique_coloring(admitted):
    receipt = admitted.receipt
    vertices = receipt.maximum_clause_length
    if (not 4 <= vertices <= 64 or admitted.nvars > 4096 or len(admitted.clauses) > 20_000
            or receipt.binary_clauses < 2 * vertices * (vertices - 1)
            or receipt.long_clauses < vertices * (vertices - 1)
            or receipt.tautological_clauses or receipt.clauses_with_duplicate_literals):
        return None
    source = {tuple(sorted(row)): number for number, row in enumerate(admitted.clauses, 1)}
    positions = [row for row in source if len(row) == vertices]
    if not 4 <= len(positions) <= 16:
        return None
    choices = {v for row in positions for v in row}
    if len({abs(v) for v in choices}) != vertices * len(positions):
        return None

    # A clique edge is implied by picking its two endpoints in different positions.
    edges = {}
    for row in source:
        if len(row) == 3:
            endpoints = [-v for v in row if -v in choices]
            if len(endpoints) == 2:
                edge = next(v for v in row if -v not in choices)
                edges[tuple(sorted(endpoints))] = edge
    edge_vars = {abs(edge) for edge in edges.values()}
    reserved = edge_vars | {abs(v) for v in choices}
    domains = [row for row in source if 3 <= len(row) < len(positions)
               and all(abs(v) not in reserved for v in row)]
    if len(domains) != vertices or len({len(row) for row in domains}) != 1:
        return None
    colors = len(domains[0])
    if len({abs(v) for row in domains for v in row}) != vertices * colors:
        return None
    positions = positions[:colors + 1]

    def align(anchor, row, prefix=()):
        ordered = []
        for a in anchor:
            matches = [b for b in row if tuple(sorted((*prefix, -a, -b))) in source]
            if len(matches) != 1:
                return None
            ordered.append(matches[0])
        return ordered if len(set(ordered)) == len(ordered) else None

    # Binary exclusions align the same vertex across the position rows.
    aligned = [positions[0]]
    for row in positions[1:]:
        ordered = align(aligned[0], row)
        if ordered is None:
            return None
        aligned.append(ordered)

    owner = {v: i for i, row in enumerate(domains) for v in row}
    incident = {}
    for row in source:
        if len(row) != 3:
            continue
        ends = [owner[-v] for v in row if -v in owner]
        if len(ends) == 2 and ends[0] != ends[1]:
            edge = -next(v for v in row if -v not in owner)
            incident.setdefault(edge, set()).update(ends)

    # The edges incident to a vertex share its color domain.
    vertices_to_domains = [set(range(vertices)) for _ in range(vertices)]
    for u, v in combinations(range(vertices), 2):
        pair = tuple(sorted((aligned[0][u], aligned[1][v])))
        link = edges.get(pair)
        if link is None:
            return None
        endpoints = incident.get(link, ())
        if len(endpoints) != 2:
            return None
        vertices_to_domains[u].intersection_update(endpoints)
        vertices_to_domains[v].intersection_update(endpoints)
    if any(len(item) != 1 for item in vertices_to_domains):
        return None
    order = [next(iter(item)) for item in vertices_to_domains]
    if len(set(order)) != vertices:
        return None
    palette = [domains[order[0]]]
    for v in range(1, vertices):
        edge = edges[tuple(sorted((aligned[0][0], aligned[1][v])))]
        ordered = align(palette[0], domains[order[v]], (-edge,))
        if ordered is None:
            return None
        palette.append(ordered)
    return source, aligned, palette, edges


class _Conjunction(NamedTuple):
    literal: int
    introduce: int
    implies_left: int
    implies_right: int


class _Disjunction(NamedTuple):
    literal: int
    expand: int
    from_member: list[int]


def _write_clique_coloring(writer, fresh, core):
    source, positions, palette, edges = core
    vertices, colors = len(palette), len(palette[0])
    if vertices * (vertices - 1) // 2 * (len(positions) + colors + 1) > writer.remaining_rows:
        raise ProofLimit
    add = writer.add

    def conjunction(a, b):
        nonlocal fresh
        fresh += 1
        intro = add([fresh, -a, -b])
        return _Conjunction(fresh, intro, add([-fresh, a], [-intro]), add([-fresh, b], [-intro]))

    def disjunction(members):
        nonlocal fresh
        fresh += 1
        cover = add([-fresh, *members])
        return _Disjunction(fresh, cover, [add([fresh, -v], [-cover]) for v in members])

    def reason(*literals):
        return source[tuple(sorted(literals))]

    # A selected vertex has a color. Each witness identifies one such vertex and color.
    chosen = [disjunction(column) for column in zip(*positions)]
    witness = [[conjunction(chosen[v].literal, r) for r in row] for v, row in enumerate(palette)]
    vertex_has_color = [add([-chosen[v].literal, *(w.literal for w in row)],
                   [*(w.introduce for w in row), reason(*palette[v])]) for v, row in enumerate(witness)]
    incompatible = {}
    for u, v in combinations(range(vertices), 2):
        edge = edges[tuple(sorted((positions[0][u], positions[1][v])))]
        by_position = []
        for i, row in enumerate(positions):
            q = row[u]
            hints = [reason(-q, -other[v]) if i == j else reason(edge, -q, -other[v])
                     for j, other in enumerate(positions)]
            by_position.append(add([-q, -chosen[v].literal, edge], [*hints, chosen[v].expand]))
        adjacent = add([-chosen[u].literal, -chosen[v].literal, edge], [*by_position, chosen[u].expand])
        for h, (left, right) in enumerate(zip(witness[u], witness[v])):
            forbid = reason(-edge, -palette[u][h], -palette[v][h])
            incompatible[u, v, h] = add([-left.literal, -right.literal], [
                left.implies_left, right.implies_left, adjacent, left.implies_right, right.implies_right, forbid])

    cells, covers, locations, color_has_witness = [], [], [], []
    for i, row in enumerate(positions):
        cell, at_vertex, uses_witness, membership = [], [], [], []
        for h in range(colors):
            terms = [conjunction(q, witness[v][h].literal) for v, q in enumerate(row)]
            colored = disjunction([t.literal for t in terms])
            cell.append(colored.literal)
            membership.append((colored, terms))
            uses_witness.append(add([-colored.literal, *(w[h].literal for w in witness)],
                                    [*(t.implies_right for t in terms), colored.expand]))
            locations_for_color = []
            for v, q in enumerate(row):
                # Once this color's witness is fixed, every other vertex is excluded.
                hints = []
                for u, t in enumerate(terms):
                    if u == v:
                        hints.append(t.implies_left)
                    else:
                        hints.extend((incompatible[min(u, v), max(u, v), h], t.implies_right))
                locations_for_color.append(add([-colored.literal, -witness[v][h].literal, q],
                                               [*hints, colored.expand]))
            at_vertex.append(locations_for_color)
        by_vertex = []
        for v, q in enumerate(row):
            hints = [chosen[v].from_member[i]]
            for colored, terms in membership:
                hints.extend((colored.from_member[v], terms[v].introduce))
            by_vertex.append(add([-q, *cell], [*hints, vertex_has_color[v]]))
        covers.append(add(cell, [*by_vertex, reason(*row)]))
        cells.append(cell)
        locations.append(at_vertex)
        color_has_witness.append(uses_witness)

    mutex = {}
    for i, j in combinations(range(len(positions)), 2):
        for h, (a, b) in enumerate(zip(cells[i], cells[j])):
            by_vertex = [add([-a, -b, -witness[v][h].literal],
                             [locations[i][h][v], locations[j][h][v], reason(-positions[i][v], -positions[j][v])])
                         for v in range(vertices)]
            mutex[i, j, h] = add([-a, -b], [*by_vertex, color_has_witness[i][h]])
    _reduce_pigeonhole(writer, fresh, cells, covers, mutex)


def _pattern(bits, value):
    return [v if value & (1 << bit) else -v for bit, v in enumerate(bits)]


def _write_lrat(writer, nvars, clauses, core):
    source = {tuple(sorted(clause)): i for i, clause in enumerate(clauses, 1)}
    add = writer.add

    fresh = nvars
    cells, covers, bit_hints, exclusions = [], [], [], []
    for bits, slots in core:
        row, implications, patterns, branches = [], [], [], {}
        for value in slots:
            fresh += 1
            row.append(fresh)
            pattern = _pattern(bits, value)
            excluded = [-v for v in pattern]
            definition = add([fresh, *excluded])
            branches[value] = definition
            implications.append([add([-fresh, v], [-definition]) for v in pattern])
            patterns.append(excluded)
        for value in range(1 << len(bits)):
            if value not in branches:
                branches[value] = source[tuple(sorted(-v for v in _pattern(bits, value)))]
        # Resolve the two possible settings of each bit to prove the row covers its domain.
        for depth in reversed(range(len(bits))):
            branches = {prefix: add(row + [-v for v in _pattern(bits[:depth], prefix)],
                                    [branches[prefix], branches[prefix | (1 << depth)]])
                        for prefix in range(1 << depth)}
        cells.append(row)
        covers.append(branches[0])
        bit_hints.append(implications)
        exclusions.append(patterns)

    mutex = {}
    for p, q in combinations(range(len(cells)), 2):
        for h, (a, b) in enumerate(zip(cells[p], cells[q])):
            original = source[tuple(sorted(exclusions[p][h] + exclusions[q][h]))]
            mutex[p, q, h] = add([-a, -b], bit_hints[p][h] + bit_hints[q][h] + [original])

    _reduce_pigeonhole(writer, fresh, cells, covers, mutex)


def _reduce_pigeonhole(writer, fresh, cells, covers, mutex):
    add = writer.add
    while len(cells[0]) > 1:
        last_p, last_h = len(cells) - 1, len(cells[0]) - 1
        next_cells, next_covers, reverse = [], [], []
        for p, pigeon in enumerate(cells[:-1]):
            row, keep, move, backward = [], [], [], []
            for a, b in zip(pigeon[:-1], cells[last_p][:-1]):
                # Cook's reduction gives the last pigeon's hole to the occupant of the last hole.
                fresh += 1
                row.append(fresh)
                kept = add([fresh, -a])
                moved = add([fresh, -pigeon[last_h], -b])
                keep.append(kept)
                move.append(moved)
                backward.append((add([-fresh, a, pigeon[last_h]], [-kept, -moved]),
                                 add([-fresh, a, b], [-kept, -moved])))
            hints = keep + [covers[p]] + move + [covers[last_p], mutex[p, last_p, last_h]]
            next_covers.append(add(row, hints))
            next_cells.append(row)
            reverse.append(backward)
        next_mutex = {}
        for p, q in combinations(range(len(next_cells)), 2):
            for h, (left, right) in enumerate(zip(next_cells[p], next_cells[q])):
                bridge = add([-left, -cells[q][h]],
                             [mutex[p, q, h], mutex[q, last_p, h], reverse[p][h][1]])
                next_mutex[p, q, h] = add([-left, -right], [
                    bridge, *reverse[q][h], mutex[p, q, last_h], mutex[p, last_p, h], reverse[p][h][0]])
        cells, covers, mutex = next_cells, next_covers, next_mutex
    add([], [covers[0], covers[1], mutex[0, 1, 0]])


def write_pigeonhole_proof(cnf: Path, proof: Path, max_bytes: int) -> bool:
    """Write a complete ASCII LRAT proof for an admitted core that fits the budget."""
    if type(max_bytes) is not int or max_bytes < 0:
        raise ValueError("max_proof_bytes must be a nonnegative integer")
    if max_bytes == 0:
        return False
    try:
        admitted = admit_and_load_cnf(cnf, max_source_bytes=1 << 20, max_dimacs_bytes=1 << 20,
                                      max_variable_bitmap_bytes=513)
    except MemoryError:
        return False
    return write_admitted_pigeonhole_proof(admitted, proof, 100_000, 1_000_000, max_bytes)


def write_admitted_pigeonhole_proof(admitted, proof, max_rows, max_literals, max_bytes):
    if admitted.receipt.dimacs_bytes > 1 << 20 or not max_bytes or not max_rows:
        return False
    core = _find_core(admitted.nvars, admitted.clauses)
    direct = _find_direct_core(admitted) if core is None else None
    coloring = _clique_coloring(admitted) if core is None and direct is None else None
    if core is None and direct is None and coloring is None:
        return False
    with BytesIO() as buffer:
        writer = LRATWriter(buffer, len(admitted.clauses), min(max_rows, 100_000),
                            min(max_literals, 1_000_000), min(max_bytes, 8 << 20))
        try:
            if coloring is not None:
                try:
                    _write_clique_coloring(writer, admitted.nvars, coloring)
                except KeyError:
                    return False  # A partial encoding may omit a required original clause.
            elif core is None:
                cells, covers, mutex = direct
                for (p, q, h), reason in mutex.items():
                    if isinstance(reason, list):
                        mutex[p, q, h] = writer.add([-cells[p][h], -cells[q][h]], reason)
                _reduce_pigeonhole(writer, admitted.nvars, cells, covers, mutex)
            else:
                _write_lrat(writer, admitted.nvars, admitted.clauses, core)
        except ProofLimit:
            return False
        with buffer.getbuffer() as view, proof.open("xb") as destination:
            destination.write(view)
    return True

