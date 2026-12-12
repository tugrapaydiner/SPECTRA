"""Compare five first-use, proof-carrying exact services on pinned graph collections."""
from __future__ import annotations

import argparse
import gc
from hashlib import sha1, sha256
from io import BytesIO
import json
import math
from pathlib import Path
import platform
import random
from shutil import copyfileobj
import statistics
import sys
import time
from typing import NamedTuple
from urllib.request import urlopen
import zipfile

from spectra._json import decode_bytes, read_bounded
from spectra.exact import (
    EXACT_API_VERSION, EXACT_NATIVE_ABI, ExactProblem, ExactRuntime,
    _certified_rows, build_exact_runtime, pack_session_packet,
    unpack_session_packet, verify_certified_output,
)
from benchmarks.exact.cadical_exact import (
    CADICAL_COMMIT, CadicalExactRuntime, build_cadical_exact_runtime,
)
from benchmarks.exact.direct_twosat import Direct2SATRuntime, build_direct_twosat_runtime
from benchmarks.wap.graph import Graph, parse_graph_bytes, verify_coloring
from benchmarks.wap.workload import deterministic_dsatur


class GraphSource(NamedTuple):
    name: str
    vertices: int
    edges: int
    size: int
    blob: str


UPSTREAM = "e86c9683c1b69f397685ad16a564e3f5d6d007ae"
# All cataloged unweighted, undirected METIS inputs within 9..16,384 vertices,
# 512..262,144 edges and 1 MiB at the pinned NetworKit revision.
SOURCES = (
    GraphSource("PGPgiantcompo.graph", 10680, 24316, 249406, "0b6bba16a3a7b129750e0c6ffcc701c2824227da"),
    GraphSource("celegans_metabolic.graph", 453, 2025, 16015, "a0ecee46e70cf328333f63710f54f9704a8c846b"),
    GraphSource("hep-th.graph", 8361, 15751, 157814, "3c63891734d2b95e018b9f644f8cfdc773a175b5"),
    GraphSource("jazz.graph", 198, 2742, 19445, "d2585a82c3abdd4ff01fd2ea099755fd53eaa223"),
    GraphSource("polblogs.graph", 1490, 16715, 143808, "ad18dcc1e90e7ef8e8e6d68da531b36748a1d151"),
    GraphSource("power.graph", 4941, 6594, 67968, "7be58cafff392a9eb662c73051726caa11589f9a"),
)


class GraphCollection(NamedTuple):
    repository: str
    revision: str
    directory: str
    sources: tuple[GraphSource, ...]


NETWORKIT = GraphCollection("networkit/networkit", UPSTREAM, "input", SOURCES)
# Smallest eligible upstream blob in each of six COLOR04 families.
COLOR04 = GraphCollection(
    "marijnheule/clicolcom", "4932048642da2144f387961b595112277afff82f", "graphs", (
        GraphSource("ash331GPIA.col", 662, 4181, 40214, "e145729a4c24f0574c34161f48568b978b991b69"),  # sparse Jacobians
        GraphSource("games120.col", 120, 638, 5251, "fbab82b90dee22aa93d43b5fef7e589d3bb7d73a"),  # football schedules
        GraphSource("homer.col", 561, 1628, 15729, "6cf3fd2332f396e26a7419b31ebe209d0663e0ec"),  # literary encounters
        GraphSource("myciel6.col", 95, 755, 5798, "019e773da1c58d003ee509ae5f39e4f93f976d98"),  # Mycielski graphs
        GraphSource("qg.order30.col", 900, 26100, 254753, "55b5d77dfea181b21375cc420698fe9e79fb079f"),  # Latin squares
        GraphSource("zeroin.i.3.col", 206, 3540, 29570, "50fd01953ff7dd523b01006079d03f1f5c77dcd7"),  # register allocation
    ),
)
# One graph from each family in the original DIMACS transfer protocol.
DIMACS = COLOR04._replace(sources=(
    GraphSource("DSJC125.1.col", 125, 736, 6107, "ec049e95b3c84bfaa83c69e87ace683b727edb3e"),
    GraphSource("flat300_26_0.col", 300, 21633, 200731, "06228ae0b31989950d2df4511e1e7c71b612bf9a"),
    GraphSource("le450_5a.col", 450, 5714, 54471, "24613788f450362d4b05f8df3356e5ea317d8eeb"),
    GraphSource("miles500.col", 128, 1170, 9810, "c381d2f3336ea345648ba1579076c7b30cd954ce"),
    GraphSource("queen8_8.col", 64, 728, 5649, "dbd79ba47aa924c698c504a555e02643c651c340"),
    GraphSource("school1_nsh.col", 352, 14612, 137335, "041289f7ff1d597207b8ff6ecf018681025ec7c7"),
))
COLLECTIONS = {"networkit": NETWORKIT, "color04": COLOR04, "dimacs": DIMACS}
ARMS = ("spectra", "cadical", "direct_auto", "direct_dag", "direct_tile")
COUNTS = (1, 8, 64, 1024)
# Each SPECTRA/comparator pair bounds the geometric mean and maximum across the six graphs.
LIMITS = {
    1: ((.30, .50), (.85, 1.10)),
    8: ((.25, .40), (.75, 1.00)),
    64: ((.15, .25), (.50, .75)),
    1024: ((.10, .20), (.35, .60)),
}
CAP = 64 << 20
_MAX_ROW_BYTES = 1 << 20  # Includes a digest for every call even if all outputs differ.


def _seed(text):
    return int.from_bytes(sha256(text.encode()).digest()[:8], "big")


def _recursive_largest_first(graph):
    colors = [-1] * graph.n
    pending = set(range(graph.n))
    color = 0
    while pending:
        available = pending.copy()
        blocked = set()
        vertex = max(available, key=lambda v: (len(graph.adjacency[v] & pending), -v))
        while True:
            colors[vertex] = color
            pending.remove(vertex)
            available.remove(vertex)
            neighbors = graph.adjacency[vertex] & available
            blocked.update(neighbors)
            available.difference_update(neighbors)
            if not available:
                break
            vertex = max(available, key=lambda v: (
                len(graph.adjacency[v] & blocked), -len(graph.adjacency[v] & available), -v,
            ))
        color += 1
    return tuple(colors)


def make_bank(graph: Graph):
    if graph.n < 9 or graph.m < 512:
        raise ValueError("the fixed query bank requires nine vertices and 512 distinct edges")
    colors = deterministic_dsatur(graph)
    if max(colors) >= 63:
        colors = _recursive_largest_first(graph)
    count = max(colors) + 1
    if count > 63:
        raise ValueError("witness exceeds the 63-color limit")
    verify_coloring(graph, colors, count)
    trap = 1 << count
    masks = tuple((1 << color) | trap for color in colors)
    problem = ExactProblem.create(graph.n, count + 1, graph.edges, masks)
    rng = random.Random(0x6D4B1F29A7C3E850 ^ _seed(graph.name))
    edges = list(graph.edges)
    vertices = list(range(graph.n))
    rng.shuffle(edges)
    rng.shuffle(vertices)
    queries = []
    for index in range(512):
        witness = {v: 1 << colors[v] for bit, v in enumerate(vertices[:9]) if index & (1 << bit)}
        queries.append(tuple(sorted(witness.items())))
        left, right = edges[index]
        conflict = {v: 1 << colors[v] for bit, v in enumerate(vertices[:6]) if index & (1 << bit)}
        conflict.update({left: trap, right: trap})
        queries.append(tuple(sorted(conflict.items())))
    if len(set(queries)) != 1024:
        raise ValueError("repeated query in the frozen bank")
    return problem, tuple(queries)


class SourceIdentityError(ValueError):
    """The supplied bytes do not authenticate the registered input."""


def _authenticate(raw, source):
    identity = sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    if len(raw) != source.size or identity != source.blob:
        raise SourceIdentityError(f"{source.name} differs from its pinned upstream object")


def _parse_original(path, source):
    raw = read_bounded(path, max_bytes=source.size)
    _authenticate(raw, source)
    return parse_graph_bytes(path, raw)


def acquire(source, graph_dir, destination, collection=NETWORKIT):
    if graph_dir is None:
        url = (f"https://raw.githubusercontent.com/{collection.repository}/{collection.revision}/"
               f"{collection.directory}/{source.name}")
        with urlopen(url, timeout=30) as stream:
            raw = stream.read(source.size + 1)
    else:
        try:
            raw = read_bounded(graph_dir / source.name, max_bytes=source.size)
        except ValueError as error:
            raise SourceIdentityError(f"{source.name} exceeds the registered size") from error
    _authenticate(raw, source)
    path = destination / source.name
    with path.open("xb") as stream:
        stream.write(raw)
    graph = _parse_original(path, source)
    if graph.sha256 != sha256(raw).hexdigest():
        raise ValueError(f"{source.name} changed while parsing the authenticated original")
    if (graph.n, graph.m) != (source.vertices, source.edges):
        raise ValueError(f"{source.name} has {graph.n} vertices and {graph.m} edges "
                         f"(registered {source.vertices} vertices and {source.edges} edges)")
    return graph


def execution_orders(name, count):
    rng = random.Random(_seed(f"fresh-transfer/{name}/{count}"))
    orders = []
    for _ in range(6):
        base = list(ARMS)
        rng.shuffle(base)
        orders.extend(base[shift:] + base[:shift] for shift in range(len(base)))
    return orders


def _verify_result(problem, queries, output):
    statuses = tuple(row[0] for row in _certified_rows(output, problem.n, len(queries)))
    expected = tuple(int(i % 2 == 0) for i in range(len(queries)))
    if statuses != expected or not verify_certified_output(problem, queries, output):
        raise ValueError("incorrect result or original-input certificate")


def measure_cell(name, problem, queries, count, solvers, archive):
    packet = pack_session_packet(problem, queries[:count])
    checked, rows = unpack_session_packet(packet)
    if checked != problem or rows != queries[:count]:
        raise ValueError("packet differs from the original problem or queries")
    members = {arm: set() for arm in ARMS}

    def retain(payload, suffix):
        member = sha256(payload).hexdigest() + suffix
        try:
            archive.getinfo(member)
        except KeyError:
            archive.writestr(member, payload)
        return member

    packet_member = retain(packet, ".sbc")
    first = {}
    for arm in ARMS:
        result = solvers[arm](packet)
        if arm == "cadical" and (result.info.get("cadical_commit") != CADICAL_COMMIT
                                 or result.info.get("portable_unsat_certificate") is not True):
            raise ValueError("CaDiCaL result lacks pinned proof provenance")
        answer = result.output
        _verify_result(checked, rows, answer)
        first[arm] = answer
        members[arm].add(retain(answer, ".scq"))

    def sample(arm, batch):
        elapsed = 0
        for _ in range(batch):
            start = time.perf_counter_ns()
            output = solvers[arm](packet).output
            elapsed += time.perf_counter_ns() - start
            if output != first[arm]:
                _verify_result(checked, rows, output)
                members[arm].add(retain(output, ".scq"))
        return elapsed / batch

    for _ in range(3):
        for arm in ARMS:
            sample(arm, 1)
    batches = {}
    for arm in ARMS:
        batch = 1
        for _ in range(8):
            duration = sample(arm, batch) * batch
            if duration >= 5_000_000 or batch == 32:
                break
            batch = min(32, max(batch + 1, math.ceil(batch * 5_000_000 / max(1, duration))))
        batches[arm] = batch
    samples = {arm: [] for arm in ARMS}
    orders = execution_orders(name, count)
    for order in orders:
        for arm in order:
            samples[arm].append(sample(arm, batches[arm]))
    return dict(name=name, count=count, packet=packet_member, outputs={arm: sorted(group) for arm, group in members.items()},
                batches=batches, orders=orders, samples_ns=samples)


def summarize(records, sources):
    expected = [(source.name, count) for source in sources for count in COUNTS]
    if len(records) != len(expected):
        raise ValueError("incomplete field")
    for row, (name, count) in zip(records, expected):
        if (not isinstance(row, dict) or row.get("name") != name
                or type(row.get("count")) is not int or row["count"] != count):
            raise ValueError("unexpected graph or request count")
        samples = row.get("samples_ns")
        if (row.get("orders") != execution_orders(name, count)
                or not isinstance(samples, dict) or set(samples) != set(ARMS)):
            raise ValueError("measurement schedule differs")
        batches = row.get("batches")
        if (not isinstance(batches, dict) or set(batches) != set(ARMS)
                or any(type(batch) is not int or not 1 <= batch <= 32 for batch in batches.values())):
            raise ValueError("invalid calibration batches")
        for times in samples.values():
            if (not isinstance(times, list) or len(times) != 30
                    or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in times)):
                raise ValueError("invalid timing samples")
    summary = {}
    for count in COUNTS:
        ratios = {"cadical": [], "fastest_direct": []}
        for row in records:
            if row["count"] != count:
                continue
            medians = {arm: statistics.median(values) for arm, values in row["samples_ns"].items()}
            direct = min(medians[arm] for arm in ARMS[2:])
            ratios["cadical"].append(medians["spectra"] / medians["cadical"])
            ratios["fastest_direct"].append(medians["spectra"] / direct)
        summary[str(count)] = {}
        for (key, values), (mean_limit, max_limit) in zip(ratios.items(), LIMITS[count]):
            mean, maximum = statistics.geometric_mean(values), max(values)
            summary[str(count)][key] = dict(geometric_mean=mean, maximum=maximum,
                                            passed=mean <= mean_limit and maximum <= max_limit)
    return summary


def _check_dimacs_edges(raw, problem):
    remaining = set(problem.edges)
    header_seen = False
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith((b"c", b"#", b"%")):
            continue
        fields = line.lower().split()
        if fields[0] == b"p":
            if (header_seen or len(fields) != 4 or fields[1] not in (b"edge", b"edges", b"col")
                    or tuple(map(int, fields[2:])) != (problem.n, len(problem.edges))):
                raise ValueError("packet dimensions differ from the original DIMACS header")
            header_seen = True
            continue
        if not header_seen or len(fields) != 3 or fields[0] not in (b"e", b"a"):
            raise ValueError("unexpected original DIMACS record")
        u, v = int(fields[1]) - 1, int(fields[2]) - 1
        edge = (min(u, v), max(u, v))
        if edge not in remaining:
            raise ValueError("extra or repeated original DIMACS edge")
        remaining.remove(edge)
    if not header_seen or remaining:
        raise ValueError("missing original DIMACS header or edge")


def _check_metis_edges(raw, problem, neighbors):
    rows = (line.split() for line in raw.splitlines() if not line.lstrip().startswith(b"%"))
    header = list(map(int, next(rows, ())))
    if header[:2] != [problem.n, len(problem.edges)] or header[2:] not in ([], [0], [0, 1]):
        raise ValueError("packet geometry differs from original graph")
    for expected in neighbors:
        fields = next(rows, None)
        if fields is None:
            raise ValueError("missing original METIS adjacency row")
        vertices = [int(word) for word in fields]
        if len(vertices) != len(expected) or set(vertices) != expected:
            raise ValueError("packet edge differs from original adjacency")
    if any(rows):
        raise ValueError("extra original METIS vertex row")


def _check_original(path, source, problem, queries):
    raw = read_bounded(path, max_bytes=source.size)
    _authenticate(raw, source)
    if (problem.n, len(problem.edges)) != (source.vertices, source.edges):
        raise ValueError("packet dimensions differ from registered graph")
    neighbors = [set() for _ in range(problem.n)]
    trap = 1 << (problem.palette - 1)
    witness = tuple(mask ^ trap for mask in problem.masks)
    if any(mask <= 0 or mask.bit_count() != 1 or mask & trap for mask in witness):
        raise ValueError("invalid original witness domain")
    for u, v in problem.edges:
        if witness[u] == witness[v]:
            raise ValueError("witness assigns adjacent vertices the same color")
        neighbors[u].add(v + 1)
        neighbors[v].add(u + 1)
    if path.suffix == ".col":
        _check_dimacs_edges(raw, problem)
    else:
        _check_metis_edges(raw, problem, neighbors)
    if len(queries) != len(set(queries)):
        raise ValueError("repeated query")
    trapped = set()
    for index, query in enumerate(queries):
        endpoints = [v for v, mask in query if mask == trap]
        if any(mask != trap and mask != witness[v] for v, mask in query):
            raise ValueError("restriction differs from the original witness")
        if index % 2:
            if len(endpoints) != 2 or endpoints[1] + 1 not in neighbors[endpoints[0]]:
                raise ValueError("UNSAT request lacks an original trapped edge")
            edge = tuple(sorted(endpoints))
            if edge in trapped:
                raise ValueError("repeated trapped edge")
            trapped.add(edge)
        elif endpoints:
            raise ValueError("SAT request rejects the witness")


def replay(work, sources=SOURCES):
    records = []
    with (work / "measurements.jsonl").open("rb") as stream:
        for _ in range(len(sources) * len(COUNTS)):
            line = stream.readline(_MAX_ROW_BYTES + 1)
            if not line:
                raise ValueError("incomplete field")
            if len(line) > _MAX_ROW_BYTES:
                raise ValueError("measurement row too large")
            records.append(decode_bytes(line))
        if stream.read(1):
            raise ValueError("unexpected extra measurement rows")
    ratios = summarize(records, sources)
    lookup = {source.name: source for source in sources}
    checked = arm_answers = 0
    wanted = set()
    with zipfile.ZipFile(work / "packets.zip") as archive:
        def read(member, limit):
            info = archive.getinfo(member)
            if info.file_size > min(CAP, limit):
                raise ValueError("archive member exceeds the bank size limit")
            buffer = BytesIO()
            with archive.open(info) as stream:
                copyfileobj(stream, buffer, length=64 << 10)
            data = buffer.getvalue()
            if len(data) != info.file_size or sha256(data).hexdigest() != member.split(".")[0]:
                raise ValueError("archive member digest differs")
            wanted.add(member)
            return data

        current = None
        for row in records:
            source = lookup[row["name"]]
            if source != current:
                path = work / "graphs" / source.name
                expected_problem, expected_queries = make_bank(_parse_original(path, source))
                current = source
            expected = pack_session_packet(expected_problem, expected_queries[:row["count"]])
            packet = read(row["packet"], len(expected))
            if packet != expected:
                raise ValueError("saved packet differs from the registered query bank")
            problem, queries = unpack_session_packet(packet)
            if (len(queries) != row["count"] or set(row["outputs"]) != set(ARMS)
                    or any(not members for members in row["outputs"].values())):
                raise ValueError("saved bank has the wrong geometry")
            _check_original(path, source, problem, queries)
            arm_answers += len(ARMS) * len(queries)
            # SCQ2 header plus one decision, labels, length and bounded SBP1 proof per row.
            output_limit = 16 + len(queries) * (5 + problem.n + 20 + 16 * problem.n)
            for member in sorted(set().union(*row["outputs"].values())):
                _verify_result(problem, queries, read(member, output_limit))
                checked += len(queries)
        if set(archive.namelist()) != wanted or len(archive.namelist()) != len(wanted):
            raise ValueError("archive has unexpected or duplicate entries")
    passed = all(item["passed"] for group in ratios.values() for item in group.values())
    return dict(verdict="PASS" if passed else "FAIL_TIMING", cells=len(records),
                measured_arm_samples=len(records)*len(ARMS)*30, arm_answers=arm_answers,
                independently_replayed_answers=checked,
                ratios_spectra_over_comparator=ratios)


def run(args, sources=None, collection=NETWORKIT):
    if sources is None:
        sources = collection.sources
    work = args.work_dir
    work.mkdir(parents=True, exist_ok=False)
    graphs = work / "graphs"
    graphs.mkdir()
    banks = []
    failures = {}
    unavailable = {}
    topologies = set()
    start = time.perf_counter()
    for source in sources:
        try:
            graph = acquire(source, args.graph_dir, graphs, collection)
            key = (graph.n, graph.edges)
            if key in topologies:
                raise ValueError("duplicate graph topology")
            topologies.add(key)
            problem, queries = make_bank(graph)
            _check_original(graph.path, source, problem, queries)
            banks.append((source.name, problem, queries))
        except (OSError, SourceIdentityError) as error:
            unavailable[source.name] = str(error)
        except ValueError as error:
            failures[source.name] = str(error)
    if unavailable or failures:
        return dict(verdict="INCOMPLETE_INPUT" if unavailable else "FAIL_ADMISSION",
                    unavailable=unavailable, failures=failures, cells=0, measured_arm_samples=0)
    topologies.clear()
    prepared = time.perf_counter()
    exact = ExactRuntime(args.exact_library or build_exact_runtime(work / "spectra"))
    direct = Direct2SATRuntime(args.direct_library or build_direct_twosat_runtime(work / "direct"))
    if not args.cadical_library and not args.cadical_source:
        raise ValueError("provide --cadical-source or --cadical-library")
    cadical = CadicalExactRuntime(args.cadical_library or build_cadical_exact_runtime(work / "cadical", args.cadical_source))
    solvers = {
        "spectra": lambda packet: exact.solve_session_packet(packet, mode="auto", max_bytes=CAP),
        "cadical": lambda packet: cadical.solve_session_packet(packet, max_bytes=CAP),
    }
    for engine in ("auto", "dag", "tile"):
        solvers["direct_" + engine] = lambda packet, engine=engine: direct.solve_session_packet(packet, engine=engine, max_bytes=CAP)
    built = time.perf_counter()
    cells = 0
    gc_enabled = gc.isenabled()
    gc.disable()
    try:
        with (work / "measurements.jsonl").open("x", encoding="utf-8") as trace:
            with zipfile.ZipFile(work / "packets.zip", "x", zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
                for name, problem, queries in banks:
                    for count in COUNTS:
                        record = measure_cell(name, problem, queries, count, solvers, archive)
                        trace.write(json.dumps(record, allow_nan=False) + "\n")
                        trace.flush()
                        cells += 1
    finally:
        if gc_enabled:
            gc.enable()
    return dict(verdict="MEASURED", graph_revision=collection.revision, graph_names=[row.name for row in sources],
                cadical_commit=CADICAL_COMMIT, cadical_version=cadical.signature, spectra_api=EXACT_API_VERSION,
                native_abi=EXACT_NATIVE_ABI, python=platform.python_version(), machine=platform.machine(),
                os=platform.system(), graph_preparation_seconds=prepared-start, build_and_load_seconds=built-prepared,
                measured_field_wall_seconds=time.perf_counter()-built, cells=cells)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    measure = actions.add_parser("run", help="prepare graphs, build or load solvers, and measure the five arms")
    measure.add_argument("--work-dir", required=True, type=Path, help="new directory for graphs, packets and timing samples")
    data = measure.add_mutually_exclusive_group(required=True)
    data.add_argument("--graph-dir", type=Path, help="directory containing the selected collection's pinned originals")
    data.add_argument("--fetch", action="store_true", help="download the six pinned graph files")
    measure.add_argument("--exact-library", type=Path)
    measure.add_argument("--direct-library", type=Path)
    baseline = measure.add_mutually_exclusive_group(required=True)
    baseline.add_argument("--cadical-source", type=Path, help="pinned official CaDiCaL source directory for an explicit Linux or Windows x64 build")
    baseline.add_argument("--cadical-library", type=Path, help="existing proof-carrying adapter and its build receipt")
    verify = actions.add_parser("replay", help="verify retained outputs afresh against the original inputs")
    verify.add_argument("--work-dir", required=True, type=Path)
    for action in (measure, verify):
        action.add_argument("--cohort", choices=COLLECTIONS, default="networkit",
                            help="registered graph collection (default: networkit)")
    args = parser.parse_args(argv)
    collection = COLLECTIONS[args.cohort]
    result = (run(args, collection=collection) if args.action == "run"
              else replay(args.work_dir, collection.sources))
    print("SPECTRA_TRANSFER " + json.dumps(result, sort_keys=True))
    return int(result["verdict"] not in ("MEASURED", "PASS"))


if __name__ == "__main__":
    sys.exit(main())
