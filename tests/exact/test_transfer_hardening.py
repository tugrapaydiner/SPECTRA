"""Pre-freeze transport/provenance contracts; no held-out data are generated."""
from pathlib import Path
import hashlib
import json
import struct
import sys
import sysconfig

import pytest

from benchmarks.exact import cases
from spectra.exact import ExactProblem
from spectra.exact import (ExactRuntime, build_exact_runtime, pack_session_packet,
                    unpack_session_packet, verify_session_output)


@pytest.fixture(scope='module')
def runtime(tmp_path_factory):
    import os
    explicit = os.environ.get('SPECTRA_EXACT_LIBRARY')
    path = Path(explicit) if explicit else build_exact_runtime(tmp_path_factory.mktemp('transfer-native'))
    return ExactRuntime(path)


def test_benchmark_case_reads_a_small_file_with_a_large_limit(tmp_path, monkeypatch):
    case = cases.synthetic_cases(count=1, n=4)[0]
    payload = case.payload()
    path = tmp_path / "case.json"
    path.write_bytes(payload)
    expected = case, hashlib.sha256(payload).hexdigest()

    for limit in (len(payload), sys.maxsize - 1):
        monkeypatch.setattr(cases, "MAX_INPUT_BYTES", limit)
        assert cases.load_case(path) == expected

    monkeypatch.setattr(cases, "MAX_INPUT_BYTES", len(payload) - 1)
    with pytest.raises(ValueError):
        cases.load_case(path)


@pytest.mark.parametrize('kind', ['reverse', 'duplicate', 'unsorted'])
def test_reference_and_native_reject_noncanonical_edges(runtime, kind):
    problem = ExactProblem.create(3, 2, ((0, 1), (1, 2)), (3, 3, 3))
    data = bytearray(pack_session_packet(problem, [()]))
    at = 32 + 8 * problem.n
    if kind == 'reverse':
        struct.pack_into('<II', data, at, 1, 0)
    elif kind == 'duplicate':
        data[at+8:at+16] = data[at:at+8]
    else:
        data[at:at+8], data[at+8:at+16] = data[at+8:at+16], data[at:at+8]
    with pytest.raises(ValueError):
        unpack_session_packet(bytes(data))
    with pytest.raises(ValueError):
        runtime.solve_session_packet(bytes(data))


@pytest.mark.parametrize('cap', [True, -1, 1 << 64, 1.5])
def test_caps_match_native_uint64_domain(runtime, cap):
    p = ExactProblem.create(1, 2, (), (3,))
    with pytest.raises(ValueError):
        runtime.prepare(p, max_bytes=cap)
    with pytest.raises(ValueError):
        runtime.solve_session_packet(pack_session_packet(p, [()]), max_bytes=cap)


def test_receipt_binds_interpreter(tmp_path):
    library = build_exact_runtime(tmp_path / 'bound')
    record = json.loads(library.with_name('build.json').read_text())
    assert record['python_executable'] == sys.executable
    assert record['python_version'] == sys.version
    assert record['soabi'] == sysconfig.get_config_var('SOABI')
    assert record['python_implementation'] == 'CPython'


def test_failed_receipt_removes_published_binary(tmp_path, monkeypatch):
    original = Path.open
    def fail(self, *args, **kwargs):
        if self.name == 'build.json' and args and args[0] == 'x':
            raise OSError('injected publication failure')
        return original(self, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', fail)
    with pytest.raises(OSError, match='injected'):
        build_exact_runtime(tmp_path / 'failed')
    assert not list((tmp_path / 'failed').glob('_spectra_exact_binary*'))
    assert not (tmp_path / 'failed' / 'build.json').exists()


def test_output_handoff_admission_is_native(runtime):
    # The old single-envelope formula admits this cap; the corrected native
    # boundary must reserve for both owners of returned immutable output.
    n, count = 1001, 512
    p = ExactProblem.create(n, 2, tuple((v, v+1) for v in range(n-1)), (3,)*n)
    rows = [((0, 1), (n-1, 2))] * count
    packet = pack_session_packet(p, rows)
    envelope = 16 + count * (25 + 17*n)
    cap = envelope + 2048*(n+1) + 64*(2*count) + 64*count + len(packet) + (1 << 20)
    with pytest.raises(MemoryError, match='admission'):
        runtime._module.solve_session_packet(packet, 3, cap)


@pytest.mark.parametrize('mode', ('auto', 'route'))
@pytest.mark.parametrize('connected', (False, True), ids=('edgeless', 'one-hop'))
def test_short_proof_banks_fit_the_output_budget(runtime, mode, connected):
    n = 128
    edges = tuple((v, v + 1) for v in range(n - 1)) if connected else ()
    masks = tuple(5 if v % 2 == 0 else 6 for v in range(n))
    problem = ExactProblem.create(n, 3, edges, masks)
    queries = ((), ((0, 4), (1, 4)), ((0, 1), (0, 4)), ((1, 4),)) * 64
    packet = pack_session_packet(problem, queries)
    answer = runtime.solve_session_packet(packet, mode=mode, max_bytes=1 << 20)
    assert answer.unsat_count == (128 if connected else 64)
    assert verify_session_output(packet, answer.output)


def test_graph_transfer_queries_have_original_witnesses(tmp_path):
    from itertools import combinations
    from benchmarks.exact import graph_transfer as transfer
    from benchmarks.wap.graph import parse_metis_graph

    n = 33
    path = tmp_path / 'generated.graph'
    edges = tuple(combinations(range(n), 2))
    rows = [' '.join(str(u + 1) for u in range(n) if u != v) for v in range(n)]
    path.write_text('\n'.join([f'{n} {len(edges)}', *rows]) + '\n', encoding='ascii')
    graph = parse_metis_graph(path)
    problem, queries = transfer.make_bank(graph)
    assert problem.edges == edges and len(set(queries)) == 1024
    trap = 1 << (problem.palette - 1)
    trapped = set()
    for index, query in enumerate(queries):
        if index % 2:
            edge = tuple(v for v, allowed in query if allowed == trap)
            assert edge in edges
            trapped.add(edge)
        else:
            assert all(allowed == problem.masks[v] ^ trap for v, allowed in query)
    assert len(trapped) == 512

    raw = path.read_bytes() + b' \t\n% end\n\n'
    path.write_bytes(raw)
    blob = hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()
    source = transfer.GraphSource(path.name, n, len(edges), len(raw), blob)
    transfer._check_original(path, source, problem, queries)


def test_dimacs_transfer_checks_original_edges(tmp_path):
    from benchmarks.exact import graph_transfer as transfer

    source_dir = tmp_path / 'source'
    opened = tmp_path / 'opened'
    source_dir.mkdir()
    opened.mkdir()
    name = 'control.col'
    raw = b'c control\np edge 3 2\ne 2 1\ne 2 3\n'
    (source_dir / name).write_bytes(raw)

    def identity(data):
        blob = hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
        return transfer.GraphSource(name, 3, 2, len(data), blob)

    with pytest.raises(ValueError, match=r'3 vertices and 2 edges .*registered 3 vertices and 3 edges'):
        transfer.acquire(identity(raw)._replace(edges=3), source_dir, tmp_path)

    graph = transfer.acquire(identity(raw), source_dir, opened)
    assert graph.edges == ((0, 1), (1, 2))
    problem = ExactProblem.create(3, 3, graph.edges, (5, 6, 5))
    rows = ((), ((0, 4), (1, 4)))
    transfer._check_original(opened / name, identity(raw), problem, rows)
    changed = raw.replace(b'e 2 3', b'e 1 3')
    (opened / name).write_bytes(changed)
    with pytest.raises(ValueError, match='original'):
        transfer._check_original(opened / name, identity(changed), problem, rows)


def test_graph_transfer_order_is_position_balanced():
    from benchmarks.exact import graph_transfer as transfer

    orders = transfer.execution_orders('generated.graph', 64)
    assert orders == transfer.execution_orders('generated.graph', 64)
    assert len(orders) == 30 and all(set(row) == set(transfer.ARMS) for row in orders)
    for column in zip(*orders):
        assert all(column.count(arm) == 6 for arm in transfer.ARMS)


def transfer_rows(transfer, source):
    return [
        dict(name=source.name, count=count, orders=transfer.execution_orders(source.name, count),
             batches={arm: 1 for arm in transfer.ARMS},
             samples_ns={arm: [100.0] * 30 for arm in transfer.ARMS})
        for count in transfer.COUNTS
    ]


def test_transfer_rejects_boolean_timings():
    from benchmarks.exact import graph_transfer as transfer

    source = transfer.SOURCES[0]
    rows = transfer_rows(transfer, source)
    assert not transfer.summarize(rows, [source])["1024"]["cadical"]["passed"]
    rows[-1]["samples_ns"]["spectra"] = [True] * 30
    with pytest.raises(ValueError, match="invalid timing samples"):
        transfer.summarize(rows, [source])


@pytest.mark.parametrize("damaged", ["graph", "packet", "output"])
def test_transfer_rejects_invalid_inputs_before_parsing(tmp_path, damaged):
    import zipfile
    from itertools import combinations
    from benchmarks.exact import graph_transfer as transfer
    from benchmarks.wap.graph import parse_dimacs_col

    graphs = tmp_path / "graphs"
    graphs.mkdir()
    path = graphs / "test.col"
    edges = list(combinations(range(1, 34), 2))
    raw = (f"p edge 33 {len(edges)}\n" + "".join(f"e {u} {v}\n" for u, v in edges)).encode()
    path.write_bytes(raw)
    blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    source = transfer.GraphSource(path.name, 33, len(edges), len(raw), blob)
    problem, queries = transfer.make_bank(parse_dimacs_col(path))
    packet = pack_session_packet(problem, queries[:1])
    if damaged == "graph":
        path.write_bytes(b"!" + raw[1:])
    elif damaged == "packet":
        packet += b"\0"
    output = bytes(len(packet)) if damaged == "output" else b""
    request = hashlib.sha256(packet).hexdigest() + ".sbc"
    answer = hashlib.sha256(output).hexdigest() + ".scq"
    rows = transfer_rows(transfer, source)
    rows[0].update(packet=request, outputs={arm: [answer] for arm in transfer.ARMS})
    trace = "".join(json.dumps(row) + "\n" for row in rows)
    (tmp_path / "measurements.jsonl").write_text(trace, encoding="utf-8")
    with zipfile.ZipFile(tmp_path / "packets.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(request, packet)
        archive.writestr(answer, output)
    error = "pinned upstream object" if damaged == "graph" else "archive member exceeds"
    with pytest.raises(ValueError, match=error):
        transfer.replay(tmp_path, [source])


def test_transfer_rejects_invalid_rows_before_replay(tmp_path):
    from benchmarks.exact import graph_transfer as transfer

    path = tmp_path / "measurements.jsonl"
    path.write_bytes(b'{"count": 1, "count": 8}\n')
    with pytest.raises(ValueError, match="duplicate JSON key"):
        transfer.replay(tmp_path)
    path.write_bytes(b" " * (1 << 20) + b"{}\n")
    with pytest.raises(ValueError, match="measurement row too large"):
        transfer.replay(tmp_path)


@pytest.mark.parametrize(('options', 'cohort'), (
    ((), 'networkit'),
    (('--cohort', 'color04'), 'color04'),
    (('--cohort', 'dimacs'), 'dimacs'),
))
def test_graph_transfer_reports_unavailable_inputs_before_build(tmp_path, capsys, options, cohort):
    from benchmarks.exact import graph_transfer as transfer

    work = tmp_path / 'work'
    code = transfer.main(['run', *options, '--graph-dir', str(tmp_path), '--work-dir', str(work),
                          '--cadical-source', str(tmp_path)])
    outcome = json.loads(capsys.readouterr().out.split('SPECTRA_TRANSFER ', 1)[1])
    assert code == 1 and outcome['verdict'] == 'INCOMPLETE_INPUT'
    assert len(transfer.COLLECTIONS[cohort].sources) == 6
    assert set(outcome['unavailable']) == {graph.name for graph in transfer.COLLECTIONS[cohort].sources}
    assert outcome['cells'] == 0 and not (work / 'spectra').exists()


@pytest.mark.parametrize('row', (1, 63, 64, 128))
def test_repeated_bank_labels_still_check_every_request(runtime, row):
    from spectra.exact import pack_query_bank

    problem = ExactProblem.create(2, 2, ((0, 1),), (3, 3))
    queries = [()] * 129
    queries[row] = ((0, 2),)
    packet = pack_query_bank(problem, queries)
    first, second = bytes((0, 1)), bytes((1, 0))

    def serialize(labels):
        return struct.pack('<4sIQ', b'SCQ2', 2, len(labels)) + b''.join(
            bytes((1,)) + pair + bytes(4) for pair in labels
        )

    with runtime.prepare(problem) as session:
        labels = [first] * len(queries)
        assert not session.check_bank(packet, serialize(labels))
        labels[row] = second
        assert session.check_bank(packet, serialize(labels))
        labels[:2] = [bytes((0, 0))] * 2
        assert not session.check_bank(packet, serialize(labels))


def test_unsat_padding_is_checked_on_each_bank_row(runtime):
    from spectra.exact import pack_query_bank

    problem = ExactProblem.create(3, 2, ((0, 1),), (3, 3, 3))
    queries = (((0, 0),),) * 129
    packet = pack_query_bank(problem, queries)
    with runtime.prepare(problem) as session:
        output = session.solve_bank(packet).output
        stride = (len(output) - 16) // len(queries)
        assert session.check_bank(packet, output)
        for row in (0, 1, 63, 64, 128):
            changed = bytearray(output)
            changed[16 + row * stride + problem.n] = 1
            assert not session.check_bank(packet, bytes(changed))
