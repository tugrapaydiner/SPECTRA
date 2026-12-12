"""Find checked models of small unsigned multiplication circuits encoded in CNF."""
from collections import defaultdict
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from itertools import combinations
from math import isqrt

_EVEN = sum(1 << bits for bits in range(16) if bits.bit_count() % 2 == 0)


def _partial_products(binary, triples):
    products = {}
    signs = {}
    neighbors = defaultdict(set)
    for row in triples:
        for pos, output in enumerate(row):
            a, b = -row[(pos + 1) % 3], -row[(pos + 2) % 3]
            if a not in binary.get(-output, ()) or b not in binary.get(-output, ()):
                continue
            i, j = abs(a), abs(b)
            edge = (min(i, j), max(i, j))
            if products.setdefault(edge, output) != output:
                return
            if signs.setdefault(i, a) != a or signs.setdefault(j, b) != b:
                return
            neighbors[i].add(j)
            neighbors[j].add(i)
    # Each partial product is an AND of one bit from each operand.
    if not neighbors:
        return
    right = neighbors[next(iter(neighbors))]
    left = neighbors.keys() - right
    if not (2 <= len(left) <= 32 and 2 <= len(right) <= 32):
        return
    if len(products) != len(left) * len(right) or any(neighbors[i] != right for i in left):
        return
    outputs = {abs(out) for out in products.values()}
    if len(outputs) != len(products) or outputs & neighbors.keys():
        return
    return products, signs, left, right


def _full_adders(triples, four):
    majority = {}
    neighbors = defaultdict(set)
    for row in triples:
        if row[0] < 0 or tuple(-lit for lit in row) not in triples:
            continue
        key = tuple(map(abs, row))
        if key in majority:
            return
        majority[key] = row
        for i, j, k in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
            neighbors[key[i], key[j]].add(key[k])
    gates = []
    for group, mask in four.items():
        if mask not in (_EVEN, 0xffff ^ _EVEN):
            continue
        matches = []
        # A sum is an XOR of three inputs. Their three majority pairs identify its carry.
        for total in group:
            inputs = [v for v in group if v != total]
            pairs = tuple(combinations(inputs, 2))
            choices = [neighbors.get(pair, set()) for pair in pairs]
            if any(len(choice) > 32 for choice in choices):
                return
            for carry in set.intersection(*choices).difference(group):
                signed = set()
                for pair in pairs:
                    row = majority[tuple(sorted((*pair, carry)))]
                    orientation = -1 if carry in row else 1
                    signed.update(orientation * lit for lit in row if abs(lit) != carry)
                if len(signed) == 3:
                    invert = (mask == _EVEN) ^ (sum(v < 0 for v in signed) % 2)
                    bits = tuple(sorted(signed, key=abs))
                    matches.append((bits, -total if invert else total, carry))
        if len(matches) != 1:
            return
        gates.append(matches[0])
    return gates


def _columns(products, left, right, gates, constants):
    # Inputs and sum share a column. A carry belongs to the next column.
    graph = defaultdict(list)
    for inputs, total, carry in gates:
        wires = [abs(lit) for lit in inputs if abs(lit) not in constants] + [abs(total)]
        root = wires[0]
        for other in wires[1:]:
            graph[root].append((other, 0))
            graph[other].append((root, 0))
        graph[root].append((carry, 1))
        graph[carry].append((root, -1))
    depth, component = {}, {}
    for output in products.values():
        root = abs(output)
        if root in depth:
            continue
        depth[root], component[root] = 0, root
        pending = [root]
        while pending:
            wire = pending.pop()
            for other, delta in graph[wire]:
                target = depth[wire] + delta
                if other not in depth:
                    depth[other], component[other] = target, root
                    pending.append(other)
                elif depth[other] != target:
                    return

    def bit_order(side, partners):
        for partner in partners:
            wires = [(abs(products[min(v, partner), max(v, partner)]), v) for v in side]
            if len({component[w] for w, _ in wires}) != 1:
                continue
            levels = {depth[w] for w, _ in wires}
            if len(levels) == len(wires) and max(levels) - min(levels) + 1 == len(wires):
                return [v for w, v in sorted(wires, key=lambda item: depth[item[0]])]

    a, b = bit_order(left, right), bit_order(right, left)
    if not a or not b:
        return
    offsets = {}
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            wire = abs(products[min(x, y), max(x, y)])
            shift = i + j - depth[wire]
            if offsets.setdefault(component[wire], shift) != shift:
                return
    return a, b, {w: d + offsets[component[w]] for w, d in depth.items()}


def _circuit(rows):
    bins = defaultdict(set)
    triples, four, units = set(), {}, {}
    for row in rows:
        if len(row) == 1:
            lit = row[0]
            if units.setdefault(abs(lit), lit > 0) != (lit > 0):
                return
        elif len(row) == 2:
            x, y = row
            bins[x].add(y)
            bins[y].add(x)
        elif len(row) in (3, 4):
            sorted_row = tuple(sorted(row, key=abs))
            key = tuple(map(abs, sorted_row))
            if len(set(key)) != len(key):
                continue
            if len(row) == 3:
                triples.add(sorted_row)
            else:
                pattern = sum(1 << i for i, lit in enumerate(sorted_row) if lit < 0)
                four[key] = four.get(key, 0) | (1 << pattern)
    parts = _partial_products(bins, triples)
    if not parts or not four:
        return
    products, signs, left, right = parts
    gates = _full_adders(triples, four)
    if not gates:
        return
    partial = {abs(out) for out in products.values()}
    producers = {abs(out): i for i, (_, total, carry) in enumerate(gates)
                 for out in (total, carry)}
    if len(producers) != 2 * len(gates) or producers.keys() & (partial | signs.keys()):
        return
    used = {abs(lit) for inputs, _, _ in gates for lit in inputs}
    constants = used - producers.keys() - partial
    if constants & signs.keys() or not constants <= units.keys():
        return
    try:
        sorter = TopologicalSorter()
        for i, (inputs, _, _) in enumerate(gates):
            sorter.add(i, *(producers[abs(lit)] for lit in inputs if abs(lit) in producers))
        gates = [gates[i] for i in sorter.static_order()]
    except CycleError:
        return
    columns = _columns(products, left, right, gates, constants)
    if not columns:
        return
    a, b, weights = columns
    output = (partial | producers.keys()) - used
    if not output <= units.keys() or not output <= weights.keys():
        return
    width = len(a) + len(b)
    if len(output) != width or {weights[v] for v in output} != set(range(width)):
        return
    return _Multiplier(
        [signs[v] for v in a], [signs[v] for v in b],
        [(signs[x], signs[y], out) for (x, y), out in products.items()],
        gates, units, {v: weights[v] for v in output},
    )


@dataclass
class _Multiplier:
    left: list[int]
    right: list[int]
    products: list[tuple[int, int, int]]
    adders: list[tuple[tuple[int, ...], int, int]]
    units: dict[int, bool]
    outputs: dict[int, int]

    def evaluate(self, nvars, left_value, right_value):
        values = bytearray(nvars + 1)
        for wire, value in self.units.items():
            values[wire] = value
        for word, bits in ((left_value, self.left), (right_value, self.right)):
            for i, lit in enumerate(bits):
                values[abs(lit)] = bool((word >> i) & 1) != (lit < 0)
        for a, b, out in self.products:
            bit = values[abs(a)] == (a > 0) and values[abs(b)] == (b > 0)
            values[abs(out)] = bit != (out < 0)
        for inputs, total, carry in self.adders:
            count = sum(values[abs(lit)] == (lit > 0) for lit in inputs)
            values[abs(total)] = bool(count % 2) != (total < 0)
            values[carry] = count >= 2
        return values


def find_multiplier_model(admitted, max_work):
    """Return a full original-clause model and the work charged to the domain search."""
    receipt = admitted.receipt
    if (not 1 <= admitted.nvars <= 4096 or receipt.declared_clauses > 24_000
            or receipt.literal_occurrences > 100_000 or receipt.unit_clauses < 4
            or receipt.binary_clauses < 8 or receipt.maximum_clause_length < 4
            or receipt.long_clauses < 8 or receipt.empty_clauses):
        return None, 0
    # Reserve the clause and graph passes before allocating the gate tables.
    scan = receipt.literal_occurrences + admitted.nvars
    work = 32 * scan
    if max_work < work:
        return None, 0
    circuit = _circuit(admitted.clauses)
    if circuit is None:
        return None, work

    zero = circuit.evaluate(admitted.nvars, 0, 0)
    target = sum(1 << bit for v, bit in circuit.outputs.items() if zero[v] != circuit.units[v])
    left_limit, right_limit = 1 << len(circuit.left), 1 << len(circuit.right)

    def checked(x, y):
        nonlocal work
        if x >= left_limit or y >= right_limit or work + 2 * scan > max_work:
            return None
        work += 2 * scan
        values = circuit.evaluate(admitted.nvars, x, y)
        if all(any(values[abs(lit)] == (lit > 0) for lit in row) for row in admitted.clauses):
            return tuple(map(bool, values[1:]))

    if target == 0:
        def pinned(bits):
            return sum(1 << i for i, lit in enumerate(bits)
                       if circuit.units.get(abs(lit)) == (lit > 0))

        model = checked(0, pinned(circuit.right)) or checked(pinned(circuit.left), 0)
        return model, work

    for divisor in range(1, min(isqrt(target), 1 << 20) + 1):
        if work + 1 + 2 * scan > max_work:
            break
        work += 1
        if target % divisor == 0:
            quotient = target // divisor
            model = checked(divisor, quotient)
            if model is None and quotient != divisor:
                model = checked(quotient, divisor)
            if model is not None:
                return model, work
    return None, work
