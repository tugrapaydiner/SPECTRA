"""Installed proof-carrying exact-query API contracts.

These are correctness and packaging contracts, not performance claims. Native
compilation is explicit and skipped only when the platform has no supported local
compiler; the dedicated exact-public workflow requires it.
"""
from __future__ import annotations

import hashlib
from itertools import repeat
import json
import os
from pathlib import Path
import shutil
import struct
import sys
from types import SimpleNamespace

import pytest

from spectra.cli import main as cli_main
from spectra.exact import (
    EXACT_API_VERSION,
    EXACT_NATIVE_ABI,
    ExactProblem,
    ExactRuntime,
    build_exact_runtime,
    decode_certified_output,
    decode_proof,
    pack_query_bank,
    pack_session_packet,
    unpack_query_bank,
    unpack_session_packet,
    verify_answer,
    verify_certified_output,
    verify_session_output,
)

ROOT = Path(__file__).resolve().parents[2]


def tiny_problem() -> ExactProblem:
    return ExactProblem.create(2, 2, ((0, 1),), (0b11, 0b11))


def test_public_contract_versions_and_packaged_source_identity():
    from spectra.exact import SOURCE

    assert EXACT_API_VERSION == 1
    assert EXACT_NATIVE_ABI == 3
    assert SOURCE.resolve() == (ROOT / 'spectra/_native/exact_binary.cpp').resolve()


def test_problem_canonicalizes_inputs_but_packets_require_canonical_bytes():
    problem = ExactProblem.create(3, 3, ((2, 1), (0, 1), (1, 0)), (0b011, 0b110, 0b101))
    assert problem.edges == ((0, 1), (1, 2))
    packet = pack_session_packet(problem, ((), ((0, 1),)))
    decoded, rows = unpack_session_packet(packet)
    assert decoded == problem and rows == ((), ((0, 1),))

    # Reverse the first canonical edge inside SBC1. The strict decoder must reject
    # rather than silently sort attacker-controlled prepared bytes.
    damaged = bytearray(packet)
    edge_at = struct.Struct('<4s7I').size + 8 * problem.n
    damaged[edge_at:edge_at + 8] = struct.pack('<II', 1, 0)
    with pytest.raises(ValueError, match='sorted unique'):
        unpack_session_packet(bytes(damaged))


def test_query_bank_round_trip_and_strict_types():
    problem = tiny_problem()
    queries = ((), ((0, 1),), ((0, 1), (1, 1)))
    packet = pack_query_bank(problem, queries)
    assert unpack_query_bank(packet, problem.n) == queries
    with pytest.raises(ValueError):
        pack_query_bank(problem, (((True, 1),),))
    with pytest.raises(ValueError):
        ExactProblem.create(True, 2, (), ())


def test_both_packets_check_empty_offsets_and_the_last_pin():
    problem = tiny_problem()
    high = 1 << 63
    for rows in (((), (), ()), ((), ((1, high), (1, high | 1)), ())):
        session = pack_session_packet(problem, rows)
        bank = pack_query_bank(problem, rows)
        assert unpack_session_packet(session) == (problem, rows)
        assert unpack_query_bank(bank, problem.n) == rows

        # Both formats end with the same offsets, vertices and uint64 masks.
        tail = bank[struct.calcsize('<4sIII'):]
        assert session.endswith(tail)
        damaged = bytearray(tail)
        if rows[1]:
            vertices_at = 4 * (len(rows) + 1)
            struct.pack_into('<I', damaged, vertices_at + 4, problem.n)
        else:
            struct.pack_into('<I', damaged, 4, 1)
        with pytest.raises(ValueError):
            unpack_session_packet(session[:-len(tail)] + damaged)
        with pytest.raises(ValueError):
            unpack_query_bank(bank[:-len(tail)] + damaged, problem.n)


def test_standard_library_verifier_accepts_sat_and_empty_domain_unsat():
    problem = tiny_problem()
    assert verify_answer(problem, (), 'SAT_VERIFIED', b'\x00\x01', b'')
    proof = struct.pack('<4sIII I', b'SBP1', 1, 1, 0, 0)
    assert verify_answer(problem, ((0, 0),), 'UNSAT_VERIFIED', b'', proof)
    assert not verify_answer(problem, (), 'UNSAT_VERIFIED', b'', proof)
    assert not verify_answer(problem, (), 'SAT_VERIFIED', b'\x00\x00', b'')


def test_single_answer_replay_enforces_the_query_limit():
    problem = tiny_problem()
    labels = bytes((0, 1))
    assert verify_answer(problem, repeat((0, 1), 1_000_000), 'SAT_VERIFIED', labels, b'')
    assert not verify_answer(problem, repeat((0, 1), 1_000_001), 'SAT_VERIFIED', labels, b'')


def test_single_answer_replay_stops_at_the_first_excess_mask():
    def masks():
        yield from (3, 3, 3)
        raise AssertionError('read beyond the first excess domain')

    problem = SimpleNamespace(n=2, palette=2, masks=masks(), edges=())
    assert not verify_answer(problem, (), 'SAT_VERIFIED', bytes((0, 1)), b'')


def test_single_answer_replay_checks_edges_after_finding_the_proof_edge():
    proof = struct.pack('<4s6I', b'SBP1', 2, 2, 1, 0, 3, 2)
    pins = ((0, 1), (1, 1))
    problem = SimpleNamespace(n=2, palette=2, masks=(3, 3), edges=((1, 0),))
    assert verify_answer(problem, pins, 'UNSAT_VERIFIED', b'', proof)
    for edges in ((), ((1, 0), (1, 1)), repeat((1, 0), 2_000_001)):
        problem.edges = edges
        assert not verify_answer(problem, pins, 'UNSAT_VERIFIED', b'', proof)


def test_certified_decoder_checks_size_limits_before_reading_rows():
    empty = struct.pack('<4sIQ', b'SCQ2', 100_000, 0)
    assert decode_certified_output(empty, 100_000, 0) == ()
    for vertices, count in ((100_001, 0), (0, 1_000_001)):
        header = struct.pack('<4sIQ', b'SCQ2', vertices, count)
        with pytest.raises(ValueError, match='geometry'):
            decode_certified_output(header, vertices, count)


def test_bank_and_proof_decoders_agree_on_path_lengths():
    header = struct.pack('<4sIQ', b'SCQ2', 2, 1)
    proof = struct.pack('<4s6I', b'SBP1', 2, 2, 1, 0, 3, 2)
    row = header + bytes(3) + struct.pack('<I', len(proof))
    assert decode_certified_output(row + proof, 2, 1) == ((0, bytes(2), proof),)
    assert decode_proof(proof, 2) == (2, (0, 3), (2,))

    for left, right in ((0, 3), (3, 0), (1, 1), (2, 2)):
        damaged = struct.pack('<4s6I', b'SBP1', 2, left, right, 0, 3, 2)
        with pytest.raises(ValueError):
            decode_certified_output(row + damaged, 2, 1)
        with pytest.raises(ValueError):
            decode_proof(damaged, 2)


def test_bank_replay_revalidates_caller_supplied_inputs():
    problem = tiny_problem()
    output = struct.pack('<4sIQ', b'SCQ2', 2, 1) + b'\x01\x00\x01' + struct.pack('<I', 0)
    assert verify_certified_output(problem, ((),), output)
    for query in (((True, 2),), ((0, True),), ((-1, 2),)):
        assert not verify_certified_output(problem, (query,), output)

    object.__setattr__(problem, 'masks', (True, 0b11))
    assert not verify_certified_output(problem, ((),), output)


def test_original_replay_stops_after_the_first_wrong_answer():
    problem = tiny_problem()
    output = struct.pack('<4sIQ', b'SCQ2', 2, 2) + (b'\x01\x00\x01' + bytes(4)) * 2

    def queries():
        yield ((0, 2),)
        raise AssertionError('read another query after a failed check')

    class HiddenPin(tuple):
        def __bool__(self):
            return False

    assert not verify_certified_output(problem, (HiddenPin(((False, 1),)), ()), output)
    assert not verify_certified_output(problem, queries(), output)
    assert not verify_certified_output(problem, iter(((),)), output)
    assert not verify_certified_output(problem, iter(((), (), ())), output)
    assert verify_certified_output(problem, iter(((), ())), output)


def test_original_replay_rejects_pins_past_the_bank_limit():
    problem = tiny_problem()
    output = struct.pack('<4sIQ', b'SCQ2', 2, 2) + (b'\x01\x00\x01' + bytes(4)) * 2
    rows = (((0, 1),), repeat((1, 2), 1_000_000))
    assert not verify_certified_output(problem, rows, output)


def test_repeated_sat_labels_must_match_every_query_and_problem():
    problem = tiny_problem()
    first, second = bytes((0, 1)), bytes((1, 0))

    def bank(*labels):
        return struct.pack('<4sIQ', b'SCQ2', 2, len(labels)) + b''.join(
            b'\x01' + pair + bytes(4) for pair in labels
        )

    queries = ((), ((0, 1),), ((0, 2),))
    packet = pack_session_packet(problem, queries)
    assert verify_session_output(packet, bank(first, first, second))
    assert not verify_session_output(packet, bank(first, first, first))
    assert not verify_session_output(packet, bank(first, first, bytes((1, 1))))
    assert not verify_session_output(packet, bank(first, first, bytes((1, 2))))

    restricted = ExactProblem.create(2, 2, ((0, 1),), (1, 3))
    assert verify_certified_output(problem, ((),), bank(second))
    assert not verify_certified_output(restricted, ((),), bank(second))


@pytest.mark.parametrize('count', [0, 1, 65])
def test_certified_bank_replay_consumes_the_entire_output(count):
    problem = tiny_problem()
    queries = ((),) * count
    packet = pack_session_packet(problem, queries)
    header = struct.pack('<4sIQ', b'SCQ2', 2, count)
    row = b'\x01\x00\x01' + bytes(4)
    bank = header + row * count
    assert verify_session_output(packet, bank)
    assert decode_certified_output(bank, 2, count) == ((1, bytes((0, 1)), b''),) * count
    for damaged in (bank[:-1], bank + b'\x00', bank + row):
        assert not verify_session_output(packet, damaged)
        assert not verify_certified_output(problem, queries, damaged)
        with pytest.raises(ValueError):
            decode_certified_output(damaged, 2, count)


def test_session_replay_rejects_malformed_packet_inputs():
    problem = ExactProblem.create(3, 2, ((0, 1), (1, 2)), (0b11,) * 3)
    packet = pack_session_packet(problem, (((0, 1),),))
    output = struct.pack('<4sIQ', b'SCQ2', 3, 1) + b'\x01\x00\x01\x00' + struct.pack('<I', 0)
    assert verify_session_output(packet, output)
    masks_at = struct.calcsize('<4s7I')
    edges_at = masks_at + 8 * problem.n
    offsets_at = edges_at + 8 * len(problem.edges)
    vertices_at = offsets_at + 8
    for offset, data in (
        (24, struct.pack('<I', 1)),
        (masks_at, struct.pack('<Q', 0)),
        (masks_at, struct.pack('<Q', 7)),
        (edges_at, struct.pack('<II', 1, 0)),
        (edges_at + 8, struct.pack('<II', 0, 1)),
        (offsets_at + 4, struct.pack('<I', 0)),
        (vertices_at, struct.pack('<I', problem.n)),
    ):
        damaged = bytearray(packet)
        damaged[offset:offset + len(data)] = data
        assert not verify_session_output(bytes(damaged), output), (offset, data)
    for damaged in (packet[:-1], packet + b'\x00', bytearray(packet)):
        assert not verify_session_output(damaged, output)


@pytest.mark.parametrize('palette,mask', [
    (1, 1), (2, 1), (2, 3), (8, (1 << 2) | (1 << 7)),
    (64, 1 << 63), (64, 1 | (1 << 63)),
])
def test_bank_domain_checks_match_scalar_verifier_for_every_byte(palette, mask):
    problem = ExactProblem.create(1, palette, (), (mask,))
    queries = ((), ((0, 0),), ((0, mask),), ((0, 1),),
               ((0, (1 << 64) - 1),), ((0, 1), (0, 1 << 63)))
    header = struct.pack('<4sIQ', b'SCQ2', 1, 1)
    for color in range(256):
        labels = bytes((color,))
        output = header + b'\x01' + labels + struct.pack('<I', 0)
        for query in queries:
            expected = verify_answer(problem, query, 'SAT_VERIFIED', labels, b'')
            assert verify_certified_output(problem, (query,), output) == expected


def _compiler_available() -> bool:
    return bool(shutil.which('cl' if sys.platform == 'win32' else 'g++'))


@pytest.fixture(scope='session')
def exact_build(tmp_path_factory):
    supplied = os.environ.get('SPECTRA_EXACT_LIBRARY')
    if supplied is not None:
        return Path(supplied).resolve()
    if sys.platform not in ('linux', 'win32') or not _compiler_available():
        pytest.skip('supported native compiler is unavailable')
    return build_exact_runtime(tmp_path_factory.mktemp('public-exact-runtime'))


@pytest.fixture(scope='session')
def exact_runtime(exact_build):
    return ExactRuntime(exact_build)


@pytest.mark.parametrize(('field', 'replacement', 'error'), [
    ('source_sha256', '0' * 64, 'source hash'),
    ('exact_api_version', True, 'exact_api_version'),
    ('native_abi', 3.0, 'native_abi'),
])
def test_receipt_bound_build_rejects_tampering(tmp_path, exact_build, field, replacement, error):
    build = tmp_path / 'build'
    build.mkdir()
    library = build / exact_build.name
    shutil.copy2(exact_build, library)
    shutil.copy2(exact_build.with_name('build.json'), build / 'build.json')
    record_path = library.with_name('build.json')
    record = json.loads(record_path.read_text())
    record[field] = replacement
    record_path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match=error):
        ExactRuntime(library)


@pytest.mark.parametrize('interrupted_link', (1, 2))
def test_native_publication_rolls_back_links_published_before_interruption(
        tmp_path, monkeypatch, interrupted_link):
    from spectra import _native_build

    staging = tmp_path / 'staging'
    staging.mkdir()
    target = staging / 'native.so'
    target.write_bytes(b'compiled bytes')
    library = tmp_path / target.name
    link = _native_build.os.link
    calls = 0

    def interrupted(source, destination):
        nonlocal calls
        link(source, destination)
        calls += 1
        if calls == interrupted_link:
            raise OSError('interrupted publication')

    monkeypatch.setattr(_native_build.os, 'link', interrupted)
    with pytest.raises(OSError, match='interrupted publication'):
        _native_build.publish_build(target, library, {'complete': True})
    assert not library.exists()
    assert not library.with_name('build.json').exists()


@pytest.mark.parametrize('replacement', ('file', 'dangling-symlink'))
def test_native_publication_preserves_other_writer_outputs(tmp_path, monkeypatch, replacement):
    from spectra import _native_build

    if replacement == 'dangling-symlink' and os.name != 'posix':
        pytest.skip('unprivileged symlink creation is not portable on Windows')
    staging = tmp_path / 'staging'
    staging.mkdir()
    target = staging / 'native.so'
    target.write_bytes(b'compiled bytes')
    library = tmp_path / target.name
    receipt = tmp_path / 'build.json'
    receipt.write_bytes(b'existing receipt')
    link = _native_build.os.link

    def replace_before_receipt(source, destination):
        if Path(destination) == receipt:
            library.unlink()
            if replacement == 'file':
                library.write_bytes(b'another writer\'s library')
            else:
                library.symlink_to(tmp_path / 'missing-library')
        link(source, destination)

    monkeypatch.setattr(_native_build.os, 'link', replace_before_receipt)
    with pytest.raises(FileExistsError):
        _native_build.publish_build(target, library, {'complete': True})
    assert receipt.read_bytes() == b'existing receipt'
    if replacement == 'file':
        assert library.read_bytes() == b'another writer\'s library'
    else:
        assert library.is_symlink() and not library.exists()


@pytest.mark.parametrize('existing_output', ('library', 'receipt'))
def test_native_publication_preserves_a_preexisting_link_to_staged_inode(
        tmp_path, monkeypatch, existing_output):
    from spectra import _native_build

    staging = tmp_path / 'staging'
    staging.mkdir()
    target = staging / 'native.so'
    target.write_bytes(b'compiled bytes')
    library = tmp_path / target.name
    receipt = tmp_path / 'build.json'
    link = _native_build.os.link
    preexisting = library if existing_output == 'library' else receipt

    def race(source, destination):
        if Path(destination) == preexisting:
            link(source, destination)
        link(source, destination)  # The second link must fail with EEXIST.

    monkeypatch.setattr(_native_build.os, 'link', race)
    with pytest.raises(FileExistsError):
        _native_build.publish_build(target, library, {'complete': True})
    assert preexisting.is_file()
    if existing_output == 'receipt':
        assert json.loads(receipt.read_text()) == {'complete': True}
        assert not library.exists()


def test_native_load_guard_rechecks_receipt_and_remembers_failed_loads(tmp_path):
    from spectra._native_build import native_load_guard

    library = tmp_path / 'not-loaded.so'
    library.write_bytes(b'first identity')
    identity = hashlib.sha256(library.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='hash differs'):
        with native_load_guard(library, '0' * 64):
            pytest.fail('a mismatching receipt must not enter the loader')
    with pytest.raises(RuntimeError, match='injected loader failure'):
        with native_load_guard(library, identity):
            raise RuntimeError('injected loader failure')
    with native_load_guard(library, identity):
        pass
    library.write_bytes(b'second identity')
    with pytest.raises(ValueError, match='already loaded with different bytes'):
        with native_load_guard(library):
            pytest.fail('a previous failed loader may have retained its handle')


@pytest.mark.skipif(os.name != 'posix', reason='replacing a loaded extension requires POSIX unlink')
def test_exact_runtime_rejects_changed_bytes_at_a_loaded_path(exact_build, tmp_path):
    runtime_type = ExactRuntime
    library = tmp_path / exact_build.name
    receipt = tmp_path / 'build.json'
    shutil.copy2(exact_build, library)
    shutil.copy2(exact_build.with_name('build.json'), receipt)
    runtime_type(library)
    runtime_type(library)
    changed = library.read_bytes() + b'\x00'
    library.unlink()
    library.write_bytes(changed)
    record = json.loads(receipt.read_text())
    record['library_sha256'] = hashlib.sha256(changed).hexdigest()
    receipt.write_text(json.dumps(record))
    with pytest.raises(ValueError, match='already loaded with different bytes'):
        runtime_type(library)


def test_native_session_returns_checked_sat_and_unsat(exact_runtime):
    problem = tiny_problem()
    unsat_query = ((0, 1), (1, 1))
    with exact_runtime.prepare(problem, mode='scc') as session:
        sat = session.solve(())
        unsat = session.solve(unsat_query)
        assert sat.status == 'SAT_VERIFIED'
        assert problem.check(sat.labels)
        assert verify_answer(problem, (), sat.status, sat.labels, sat.proof)
        assert unsat.status == 'UNSAT_VERIFIED'
        assert verify_answer(problem, unsat_query, unsat.status, unsat.labels, unsat.proof)
        assert session.check((), sat)
        assert session.check(unsat_query, unsat)
        assert session.info['exact_api_version'] == EXACT_API_VERSION
        assert session.info['native_abi'] == EXACT_NATIVE_ABI


def test_one_call_default_uses_structural_auto_policy(exact_runtime):
    problem = tiny_problem()
    packet = pack_session_packet(problem, ((),) * 3)
    result = exact_runtime.solve_session_packet(packet)
    assert result.info['mode'] == 'auto'
    assert result.info['auto_policy'] == 'structural-v11'
    assert result.info['selected_mode'] == 'raw'
    assert result.info['auto_policy_reason'] == 'short_weak_compression'
    assert verify_session_output(packet, result.output)


def test_one_call_packet_output_is_independently_replayable(exact_runtime):
    problem = tiny_problem()
    queries = ((), ((0, 1),), ((0, 1), (1, 1)))
    packet = pack_session_packet(problem, queries)
    result = exact_runtime.solve_session_packet(packet, mode='auto')
    assert result.query_count == 3
    assert result.sat_count == 2 and result.unsat_count == 1
    rows = decode_certified_output(result.output, problem.n, len(queries))
    assert tuple(code for code, _, _ in rows) == (1, 1, 0)
    assert verify_certified_output(problem, queries, result.output)
    assert verify_session_output(packet, result.output)

    damaged = bytearray(result.output)
    damaged[-1] ^= 1
    assert not verify_session_output(packet, bytes(damaged))


@pytest.mark.parametrize('mode', ('raw', 'scc', 'auto'))
def test_direct_forced_conflict_uses_short_original_edge_proof(
        exact_runtime, mode):
    problem = tiny_problem()
    query = ((0, 1), (1, 1))
    packet = pack_session_packet(problem, (query,))
    result = exact_runtime.solve_session_packet(packet, mode=mode)
    assert (result.sat_count, result.unsat_count) == (0, 1)
    code, labels, proof = decode_certified_output(
        result.output, problem.n, 1)[0]
    assert code == 0 and not any(labels)
    assert struct.unpack_from('<4sIII', proof) == (b'SBP1', 2, 2, 1)
    assert result.visited == 0
    assert result.arcs_scanned <= 4
    assert verify_session_output(packet, result.output)


def test_short_proofs_need_original_edges_before_and_after_a_long_proof(exact_runtime):
    chain = tuple((v, v + 1) for v in range(2, 34))
    edges = ((0, 1), *chain, (35, 36))
    problem = ExactProblem.create(37, 2, edges, (3,) * 37)
    queries = (((1, 1), (0, 1)), ((2, 1), (34, 2)), ((35, 1), (36, 1)))

    for rows in (queries, queries[::-1]):
        packet = pack_session_packet(problem, rows)
        result = exact_runtime.solve_session_packet(packet, mode='raw')
        assert result.unsat_count == 3
        assert verify_session_output(packet, result.output)
        for remaining in (edges[1:], edges[:-1]):
            altered = ExactProblem.create(37, 2, remaining, problem.masks)
            assert not verify_certified_output(altered, rows, result.output)


def test_runtime_close_is_idempotent_and_fail_closed(exact_runtime):
    session = exact_runtime.prepare(tiny_problem())
    session.close()
    session.close()
    with pytest.raises(RuntimeError):
        session.solve(())


def test_cli_replays_certified_output_without_native_code(tmp_path, capsys):
    problem = tiny_problem()
    query = ((0, 0),)
    packet = pack_session_packet(problem, (query,))
    proof = struct.pack('<4sIII I', b'SBP1', 1, 1, 0, 0)
    output = struct.pack('<4sIQ', b'SCQ2', problem.n, 1) + b'\x00' + bytes(problem.n) + struct.pack('<I', len(proof)) + proof
    packet_path = tmp_path / 'request.sbc1'
    output_path = tmp_path / 'answer.scq2'
    packet_path.write_bytes(packet)
    output_path.write_bytes(output)
    assert cli_main(['exact', 'verify', str(packet_path), str(output_path)]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record == {
        'exact_api_version': 1, 'native_abi': 3, 'queries': 1,
        'sat': 0, 'unsat': 1, 'verified': True,
    }


def test_cli_counts_all_decisions_after_a_wrong_answer(tmp_path, capsys):
    packet = tmp_path / 'request.sbc1'
    output = tmp_path / 'answer.scq2'
    packet.write_bytes(pack_session_packet(tiny_problem(), ((), ((0, 0),), ())))
    header = struct.pack('<4sIQ', b'SCQ2', 2, 3)
    wrong = struct.pack('<BBBI', 1, 0, 0, 0)  # Adjacent vertices share a colour.
    proof = struct.pack('<4s4I', b'SBP1', 1, 1, 0, 0)
    bank = header + wrong + bytes(3) + struct.pack('<I', len(proof)) + proof
    bank += struct.pack('<BBBI', 1, 0, 1, 0)
    output.write_bytes(bank)
    args = ['exact', 'verify', str(packet), str(output)]
    assert cli_main(args) == 1
    record = json.loads(capsys.readouterr().out)
    assert record['verified'] is False
    assert (record['queries'], record['sat'], record['unsat']) == (3, 2, 1)

    output.write_bytes(bank + b'x')
    assert cli_main(args) == 2
    result = capsys.readouterr()
    assert not result.out
    assert 'unconsumed' in result.err

    damaged = bytearray(packet.read_bytes())
    struct.pack_into('<I', damaged, -12, 2)  # The only pin follows the wrong answer.
    packet.write_bytes(damaged)
    assert cli_main(args) == 2
    result = capsys.readouterr()
    assert not result.out
    assert 'in-range vertex' in result.err


def test_cli_exact_verify_enforces_file_limit(tmp_path, capsys):
    packet = tmp_path / 'request.sbc1'
    output = tmp_path / 'answer.scq2'
    packet.write_bytes(b'x' * 9)
    output.write_bytes(b'')
    assert cli_main(['exact', 'verify', str(packet), str(output), '--max-bytes', '8']) == 2
    assert 'exceeds max-bytes' in capsys.readouterr().err


def test_doctor_reports_packaged_exact_contract(capsys):
    assert cli_main(['doctor']) == 0
    record = json.loads(capsys.readouterr().out)
    assert record['exact_api_version'] == EXACT_API_VERSION
    assert record['exact_native_abi'] == EXACT_NATIVE_ABI
    assert record['exact_source_packaged'] is True
