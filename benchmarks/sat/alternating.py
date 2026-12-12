"""Project guarded alternating paths to a smaller, independently checkable SAT proof."""
from collections import defaultdict
from itertools import combinations
from shutil import copyfileobj
from tempfile import SpooledTemporaryFile
from time import perf_counter

from benchmarks.sat.lrat import LRATWriter, ProofLimit, _UnitReasons


def _paths(rows):
    triples = {tuple(sorted(row, key=abs)) for row in rows
               if len(row) == 3 and len(set(map(abs, row))) == 3}
    graph = defaultdict(list)
    # A false guard makes the two other signed literals take opposite values.
    for row in triples:
        for i, guard in enumerate(row):
            a, b = row[(i + 1) % 3], row[(i + 2) % 3]
            if a < 0 or tuple(sorted((guard, -a, -b), key=abs)) not in triples:
                continue
            flip = (a > 0) == (b > 0)
            graph[abs(a)].append((abs(b), guard, flip))
            graph[abs(b)].append((abs(a), guard, flip))
    paths, where, seen = [], {}, set()
    for root in sorted(graph):
        if root in seen or len(graph[root]) != 1:
            continue
        nodes, guards = [], []
        prev, node, flip = 0, root, False
        while node not in seen and len(graph[node]) <= 2:
            seen.add(node)
            nodes.append(-node if flip else node)
            exits = [edge for edge in graph[node] if edge[0] != prev]
            if not exits:
                break
            other, guard, step = exits[0]
            guards.append(guard)
            prev, node, flip = node, other, flip ^ step
        if not 2 <= len(nodes) <= 64 or len(guards) + 1 != len(nodes):
            continue
        route = len(paths)
        for i, lit in enumerate(nodes):
            where[abs(lit)] = (route, i, lit < 0)
        paths.append((nodes, guards))
    return paths, where


def _relation(clause, forces, where):
    """Find the parity required by every alternative between two path intervals."""
    pair = parity = None
    bounds = None
    for lit in clause:
        ends = forces.get(lit, ())
        if len(ends) != 2:
            return
        (u, i, a), (v, j, b) = sorted(
            (where[abs(e)][0], where[abs(e)][1], (e > 0) ^ where[abs(e)][2]) for e in ends)
        if u == v:
            return
        if pair is None:
            pair, parity, bounds = (u, v), a ^ b, [i, i, j, j]
        elif pair != (u, v) or parity != a ^ b:
            return
        else:
            bounds = [min(bounds[0], i), max(bounds[1], i), min(bounds[2], j), max(bounds[3], j)]
    lo, hi, start, end = bounds
    if lo < hi and start < end:
        return (pair[0], lo, hi), (pair[1], start, end), parity


def _triangles(rows, where):
    forces = defaultdict(set)
    for row in rows:
        if len(row) == 2:
            a, b = row
            if abs(a) in where:
                forces[-b].add(a)
            if abs(b) in where:
                forces[-a].add(b)
    edges = {}
    for row in rows:
        if 3 <= len(row) <= 64:
            edge = _relation(row, forces, where)
            if edge is not None:
                u, v, parity = edge
                if edges.setdefault((u, v), parity) != parity:
                    return (), {}
    windows = {w for pair in edges for w in pair}
    if len(windows) > 64:
        return (), {}
    # A shorter interval already supplies a condition on a subset of the guards.
    minimal = sorted(w for w in windows if not any(
        z != w and z[0] == w[0] and w[1] <= z[1] <= z[2] <= w[2] for z in windows))
    triples = []
    # An inconsistent triangle forces a break in at least one interval.
    for u, v, w in combinations(minimal, 3):
        if (u, v) in edges and (v, w) in edges and (u, w) in edges:
            if edges[u, v] ^ edges[v, w] ^ edges[u, w]:
                triples.append((u, v, w))
    return triples, edges


def _connected_rows(rows, guards, terminals):
    by_var = defaultdict(list)
    for i, row in enumerate(rows):
        if any(abs(lit) in terminals for lit in row):
            continue
        for lit in row:
            by_var[abs(lit)].append(i)
    pending = list(guards)
    selected = set()
    while pending:
        for i in by_var.pop(pending.pop(), ()):
            if i not in selected:
                selected.add(i)
                pending.extend(abs(lit) for lit in rows[i])
    return sorted(selected)


def try_alternating_proof(admitted, path, limits, runtime, conflicts, literals):
    """Return (proved, native stats, native seconds) when a projected search ran."""
    rec = admitted.receipt
    if (not rec.unit_clauses or rec.binary_clauses < 6 or rec.maximum_clause_length < 3
            or rec.declared_clauses > 20_000 or rec.literal_occurrences > 75_000
            or admitted.nvars > 4096 or rec.tautological_clauses or rec.clauses_with_duplicate_literals
            or not all(limits) or conflicts < 4 or literals < 16):
        return
    rows = admitted.clauses
    paths, where = _paths(rows)
    if not 3 <= len(paths) <= 32:
        return
    triples, edges = _triangles(rows, where)
    if not 1 <= len(triples) <= 128:
        return
    windows = sorted({w for triple in triples for w in triple})
    guards = {abs(v) for route, lo, hi in windows for v in paths[route][1][lo:hi]}
    if guards & where.keys():
        return
    selected = _connected_rows(rows, guards, where)
    if not any(len(rows[i]) == 1 for i in selected):
        return

    source, residual = _UnitReasons(), _UnitReasons()
    reduced = []
    for n, row in enumerate(rows, 1):
        source.add(n, row)
    for i in selected:
        residual.add(i + 1, rows[i])
        reduced.append(rows[i])
    with SpooledTemporaryFile(max_size=1 << 20, dir=path.parent) as stream:
        writer = LRATWriter(stream, len(rows), *limits)

        def add(row, hints=None, *, keep=False):
            n = writer.add(row, source.explain(row) if hints is None else hints)
            source.add(n, row)
            if keep:
                reduced.append(row)
                residual.add(n, row)
            return n

        try:
            group, phase = {}, {}
            # Each fresh variable is the disjunction of the guards in its interval.
            for fresh, window in enumerate(windows, admitted.nvars + 1):
                route, lo, hi = window
                nodes, flags = paths[route]
                members = flags[lo:hi]
                group[window], phase[window] = fresh, nodes[lo]
                cover = add((-fresh, *members), (), keep=True)
                for flag in members:
                    add((fresh, -flag), (-cover,), keep=True)
            for u, v in sorted({pair for tri in triples for pair in combinations(tri, 2)}):
                a, b = phase[u], phase[v] if edges[u, v] else -phase[v]
                add((group[u], group[v], a, b))
                add((group[u], group[v], -a, -b))
            for u, v, w in triples:
                clause = (group[u], group[v], group[w])
                add((*clause, phase[u]))
                add((*clause, -phase[u]))
                add(clause, keep=True)

        except (ProofLimit, ValueError):
            return

        started = perf_counter()
        # The native solver counts the conflict that stops a budgeted search.
        status, _, proof, stats, _ = runtime.solve_residual(
            admitted.nvars + len(windows), reduced, max_conflicts=min(2048, conflicts // 4) - 1,
            max_learned_literals=min(16_384, literals // 4))
        elapsed = perf_counter() - started
        if status != 20:
            return False, stats, elapsed
        if not proof.additions or proof.additions[-1] != ():
            raise ValueError("incomplete projected refutation")
        try:
            for row in proof.additions:
                number = writer.add(row, residual.explain(row))
                residual.add(number, row)
        except ProofLimit:
            return False, stats, elapsed
        stream.seek(0)
        with path.open("xb") as dest:
            copyfileobj(stream, dest, 65536)
    return True, stats, elapsed
