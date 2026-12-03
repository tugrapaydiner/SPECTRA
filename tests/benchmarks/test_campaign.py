"""Adversarial contracts for exposed campaign evidence, not performance claims."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import lzma
import os
from pathlib import Path
import shutil
import sys

import pytest

from benchmarks.sat.campaign import (
    _status, checker_resource_diagnostic, check_model, digest, load_inventory, load_solvers,
    run_campaign, run_process, score_campaign, stage_input,
)


def store(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def instance(path, ident="i", family="logic", expected="SAT"):
    return {"id": ident, "family": family, "path": str(path), "sha256": digest(path),
            "expected": expected, "source_url": "https://example.invalid/test-only"}


def solver(ident="baseline", code="print('s SATISFIABLE'); print('v 1 0'); raise SystemExit(10)", **updates):
    item = {"id": ident, "track": "upstream-baseline", "source_commit": "a" * 40,
            "upstream_engines": ["test-only-fake-solver"],
            "command": [sys.executable, "-c", code, "{cnf}", "{proof}"]}
    item.update(updates)
    return item


def manifests(tmp_path, instances, solvers):
    return (store(tmp_path / "inventory.json", {"schema": "spectra.general_inventory.v1", "instances": instances}),
            store(tmp_path / "solvers.json", {"schema": "spectra.general_solver_field.v1", "solvers": solvers}))


def arguments(tmp_path, inventory, field, checker=None):
    return argparse.Namespace(inventory=inventory, solvers=field, out=tmp_path / "evidence",
                              checker=checker or tmp_path / "missing-checker", timeout=2.0,
                              checker_timeout=2.0, memory_mib=512, output_mib=16, dimacs_mib=16)


def cell(solver_id="a", instance_id="i", family="logic", expected="SAT", status="SAT_VERIFIED", elapsed=1.0):
    return {"solver_id": solver_id, "instance_id": instance_id, "family": family,
            "expected": expected, "status": status, "elapsed_seconds": elapsed}


@pytest.mark.parametrize("extension,compress", [("cnf", lambda x: x), ("cnf.gz", gzip.compress), ("cnf.xz", lzma.compress)])
def test_staging_preserves_exact_decompressed_bytes_and_identity(tmp_path, extension, compress):
    original = b"c original whitespace\np cnf 2 2\n 1  -2 0\n2 0\n"
    source = tmp_path / ("source." + extension)
    source.write_bytes(compress(original))
    target = tmp_path / "input.cnf"
    stage_input(source, digest(source), target, 1024)
    assert target.read_bytes() == original
    receipt = json.loads((tmp_path / "admission.json").read_text())
    assert receipt["original_source_sha256"] == digest(source)
    assert receipt["dimacs_sha256"] == hashlib.sha256(original).hexdigest()


def test_staging_preserves_xz_members_separated_by_padding(tmp_path):
    header, clause = b"p cnf 1 1\n", b"1 0\n"
    source = tmp_path / "source.cnf.xz"
    source.write_bytes(lzma.compress(header) + bytes(4) + lzma.compress(clause) + bytes(4))
    target = tmp_path / "input.cnf"
    stage_input(source, digest(source), target, len(header + clause))
    assert target.read_bytes() == header + clause
    receipt = json.loads((tmp_path / "admission.json").read_text())
    assert receipt["original_source_bytes"] == source.stat().st_size
    assert receipt["dimacs_sha256"] == digest(target)


@pytest.mark.parametrize("trailer", [bytes(2), b"trailing data"])
def test_staging_rejects_invalid_xz_after_a_complete_formula(tmp_path, trailer):
    source = tmp_path / "source.cnf.xz"
    source.write_bytes(lzma.compress(b"p cnf 1 1\n1 0\n") + trailer)
    with pytest.raises(lzma.LZMAError):
        stage_input(source, digest(source), tmp_path / "input.cnf", 1024)
    assert not (tmp_path / "admission.json").exists()


def test_staging_rejects_mutated_source_and_decompression_overflow(tmp_path):
    source = tmp_path / "source.gz"
    source.write_bytes(gzip.compress(b"p cnf 1 1\n1 0\n"))
    with pytest.raises(ValueError, match="SHA-256"):
        stage_input(source, "0" * 64, tmp_path / "out", 100)
    with pytest.raises(MemoryError, match="byte limit"):
        stage_input(source, digest(source), tmp_path / "out", 4)


@pytest.mark.parametrize("witness", ["s SATISFIABLE\nv -1 0\n", "v 1 -1 0\n", "v 2 0\n", "v 1\n", "v 1 0 1\n", "v bogus 0\n"])
def test_model_checker_rejects_wrong_contradictory_out_of_range_and_malformed(tmp_path, witness):
    cnf, out = tmp_path / "input.cnf", tmp_path / "stdout.txt"
    cnf.write_text("p cnf 1 1\n1 0\n")
    out.write_text(witness)
    with pytest.raises(ValueError):
        check_model(cnf, out, tmp_path / "complete.model")
    assert not (tmp_path / "complete.model").exists()


@pytest.mark.parametrize("suffix,compress", [(".cnf", bytes), (".cnf.gz", gzip.compress), (".cnf.xz", lzma.compress)])
def test_model_checker_independently_completes_absent_variables_and_retains_full_model(tmp_path, suffix, compress):
    cnf, out = tmp_path / ("input" + suffix), tmp_path / "stdout.txt"
    cnf.write_bytes(compress(b"p cnf 3 2\n1\n2 0 -3 0\n"))
    out.write_text("s SATISFIABLE\nv 1 0\n")
    check_model(cnf, out, tmp_path / "complete.model")
    assert "v 1 -2 -3\n" in (tmp_path / "complete.model").read_text()


@pytest.mark.parametrize("compressed", [False, True])
def test_model_checker_rejects_a_source_replaced_after_admission(tmp_path, monkeypatch, compressed):
    from benchmarks.sat import campaign

    content = b"c original\np cnf 1 1\n1 0\n"
    cnf = tmp_path / ("input.cnf.gz" if compressed else "input.cnf")
    cnf.write_bytes(gzip.compress(content, mtime=1) if compressed else content)
    changed = gzip.compress(content, mtime=2) if compressed else content.replace(b"original", b"modified")
    admit = campaign.admit_cnf

    def replace_after_read(path):
        receipt = admit(path)
        path.write_bytes(changed)
        return receipt

    monkeypatch.setattr(campaign, "admit_cnf", replace_after_read)
    witness, output = tmp_path / "witness", tmp_path / "complete.model"
    witness.write_text("v 1 0\n")
    with pytest.raises(ValueError, match="differs from admission"):
        check_model(cnf, witness, output)
    assert not output.exists()


@pytest.mark.parametrize("last", ["-123 0", "-12x 0"])
def test_model_checker_handles_literals_split_across_read_buffers(tmp_path, last):
    cnf, witness, output = tmp_path / "input.cnf", tmp_path / "witness", tmp_path / "complete.model"
    cnf.write_text("p cnf 123 2\n1 0\n-123 0\n")
    with witness.open("w", encoding="ascii", newline="\n") as stream:
        stream.write("c" * 65536 + " v -1 0\n")
        stream.write(" " * 65535 + "v 1\n")
        stream.write("v " + "1 " * 32766 + last)
    if "x" in last:
        with pytest.raises(ValueError, match="malformed model literal"):
            check_model(cnf, witness, output)
        assert not output.exists()
    else:
        check_model(cnf, witness, output)
        assert output.read_text().splitlines()[-2].endswith(" -123")


def test_empty_clause_never_accepts_model(tmp_path):
    cnf, out = tmp_path / "input.cnf", tmp_path / "stdout.txt"
    cnf.write_text("p cnf 0 1\n0\n")
    out.write_text("v 0\n")
    with pytest.raises(ValueError, match="fails original clause"):
        check_model(cnf, out, tmp_path / "complete.model")


def test_manifest_requires_pinned_sources_and_disclosed_track(tmp_path):
    field = tmp_path / "field.json"
    good = solver()
    good.pop("source_commit")
    store(field, {"schema": "spectra.general_solver_field.v1", "solvers": [good]})
    with pytest.raises(ValueError, match="source_commit or"):
        load_solvers(field)
    good["source_archive_sha256"] = "b" * 64
    store(field, {"schema": "spectra.general_solver_field.v1", "solvers": [good]})
    assert load_solvers(field)["solvers"][0]["source_archive_sha256"] == "b" * 64
    good["track"] = "standalone-native"
    store(field, {"schema": "spectra.general_solver_field.v1", "solvers": [good]})
    with pytest.raises(ValueError, match="must not include upstream"):
        load_solvers(field)


def test_manifest_duplicate_ids_cannot_silently_replace_cells(tmp_path):
    cnf = tmp_path / "input.cnf"
    cnf.write_text("p cnf 0 0\n")
    path, _ = manifests(tmp_path, [instance(cnf), instance(cnf)], [solver()])
    with pytest.raises(ValueError, match="duplicate"):
        load_inventory(path)


def test_score_rejects_missing_extra_and_duplicate_declared_cells():
    inventory = {"instances": [{"id": "i", "family": "logic"}]}
    field = {"solvers": [{"id": "a"}, {"id": "b"}]}
    for cells in ([cell()], [cell(), cell()], [cell(), cell("b"), cell("c")]):
        with pytest.raises(ValueError, match="missing declared cells"):
            score_campaign(cells, inventory, field, 10)


def test_score_penalizes_invalid_answers_and_retains_subtrack_and_family_losses():
    inventory = {"instances": [{"id": "sat", "family": "easy"}, {"id": "unsat", "family": "hard"}]}
    field = {"solvers": [{"id": "a"}, {"id": "b"}]}
    cells = [cell("a", "sat", "easy", "SAT", "SAT_VERIFIED", 1),
             cell("a", "unsat", "hard", "UNSAT", "INVALID_PROOF", 0.1),
             cell("b", "sat", "easy", "SAT", "TIMEOUT", 10),
             cell("b", "unsat", "hard", "UNSAT", "UNSAT_VERIFIED", 2)]
    result = score_campaign(cells, inventory, field, 10)
    a = next(row for row in result["standings"] if row["solver_id"] == "a")
    assert a["disqualified"] and a["solved"] == 1 and a["unsat_par2"] == "20"
    assert result["standings"][0]["solver_id"] == "b"
    assert set(result["families"]) == {"easy", "hard"}
    assert result["resource_summary"]["a"]["statuses"]["INVALID_PROOF"] == 1


def test_timeout_and_spawn_failure_keep_raw_streams_and_process_receipts(tmp_path):
    result = run_process([sys.executable, "-c", "import time; print('started', flush=True); time.sleep(30)"],
                         tmp_path / "timeout", timeout=2, memory_mib=128, output_mib=1)
    assert result["timed_out"] and result["returncode"] < 0
    assert "started" in (tmp_path / "timeout" / "stdout.txt").read_text()
    assert (tmp_path / "timeout" / "process.json").is_file()
    assert result["peak_rss_kib"] > 0
    result = run_process([str(tmp_path / "no-executable")], tmp_path / "missing", timeout=1, memory_mib=128, output_mib=1)
    assert result["spawn_error"] and (tmp_path / "missing" / "stderr.txt").exists()


def test_answer_cannot_outrun_timeout_or_wrong_exit_code():
    process = {"timed_out": False, "elapsed_seconds": 1.5, "spawn_error": None, "returncode": 10}
    assert _status(process, "SAT", 1) == "TIMEOUT"
    process["elapsed_seconds"] = 0.1
    assert _status(process, "SAT", 1) == "SAT"
    process["returncode"] = 20
    assert _status(process, "SAT", 1) == "INVALID_OUTPUT"
    process.update(returncode=10, output_limit_exceeded=True)
    assert _status(process, "SAT", 1) == "RESOURCE_FAILURE"


@pytest.mark.skipif(os.name != "nt", reason="Windows job limits")
@pytest.mark.parametrize("stream", ["stdout", "stderr"])
def test_windows_log_overflow_cannot_earn_a_solve(tmp_path, stream):
    code = f"import sys; sys.{stream}.buffer.write(b'x' * (2 << 20)); raise SystemExit(10)"
    result = run_process([sys.executable, "-c", code], tmp_path / "run",
                         timeout=5, memory_mib=64, output_mib=1)
    assert result["spawn_error"] is None
    assert result["output_limit_exceeded"]
    assert (tmp_path / "run" / (stream + ".txt")).stat().st_size == 1 << 20
    assert _status(result, "SAT", 5) == "RESOURCE_FAILURE"


@pytest.mark.skipif(os.name != "nt", reason="Windows job limits")
@pytest.mark.parametrize("memory_mib,code_expected", [(64, 73), (128, 0)])
def test_windows_memory_limit_bounds_descendant_allocations(tmp_path, memory_mib, code_expected):
    child = ("try:\n bytearray(48 << 20)\n"
            "except MemoryError:\n print('allocation blocked'); raise SystemExit(73)\n")
    code = ("import subprocess,sys; retained=bytearray(16 << 20); "
            f"raise SystemExit(subprocess.call([sys.executable, '-c', {child!r}]))")
    result = run_process([sys.executable, "-c", code], tmp_path / "run",
                         timeout=5, memory_mib=memory_mib, output_mib=1)
    assert result["spawn_error"] is None and result["returncode"] == code_expected
    assert ("allocation blocked" in (tmp_path / "run/stdout.txt").read_text()) == (code_expected == 73)
    assert result["peak_job_memory_kib"] > 0 and result["peak_rss_kib"] > 0


@pytest.mark.skipif(os.name != "nt", reason="Windows job cleanup")
@pytest.mark.parametrize("wait_for_timeout", [False, True])
def test_windows_descendants_stop_with_their_parent(tmp_path, wait_for_timeout):
    import ctypes
    from ctypes import wintypes

    ready = tmp_path / "child.pid"
    child = f"import os,time; from pathlib import Path; Path({str(ready)!r}).write_text(str(os.getpid())); time.sleep(60)"
    parent = (f"import subprocess,sys,time; from pathlib import Path; subprocess.Popen([sys.executable, '-c', {child!r}]); "
              f"ready=Path({str(ready)!r})\nwhile not ready.exists(): time.sleep(0.01)\n" +
              ("time.sleep(60)" if wait_for_timeout else ""))
    result = run_process([sys.executable, "-c", parent], tmp_path / "run",
                         timeout=1, memory_mib=64, output_mib=1, workdir=tmp_path)
    assert result["spawn_error"] is None and ready.exists()
    assert result["timed_out"] is wait_for_timeout
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel.OpenProcess(0x100000, False, int(ready.read_text()))
    if handle:
        try:
            assert kernel.WaitForSingleObject(handle, 5000) == 0
        finally:
            kernel.CloseHandle(handle)
    else:
        assert ctypes.get_last_error() == 87  # The process has already been reaped.


@pytest.mark.skipif(os.name != "nt", reason="Windows output monitoring")
def test_windows_large_proof_file_is_a_resource_failure(tmp_path):
    code = "from pathlib import Path; Path('proof.drat').write_bytes(b'0\\n' * (1 << 20)); raise SystemExit(20)"
    result = run_process([sys.executable, "-c", code], tmp_path / "run",
                         timeout=5, memory_mib=64, output_mib=1, workdir=tmp_path)
    assert result["spawn_error"] is None and result["output_limit_exceeded"]
    assert _status(result, "UNSAT", 5) == "RESOURCE_FAILURE"


@pytest.mark.skipif(os.name not in ("posix", "nt"), reason="campaign process supervision unavailable")
def test_campaign_retains_checked_sat_invalid_model_unknown_and_admission_failure(tmp_path):
    cnf, missing = tmp_path / "input.cnf", tmp_path / "missing.cnf"
    cnf.write_text("p cnf 1 1\n1 0\n")
    missing_entry = instance(cnf, "missing")
    missing_entry["path"] = str(missing)
    inventory, field = manifests(tmp_path, [instance(cnf), missing_entry], [
        solver("valid"), solver("invalid", "print('s SATISFIABLE'); print('v -1 0'); raise SystemExit(10)"),
        solver("unknown", "print('s UNKNOWN')")])
    result = run_campaign(arguments(tmp_path, inventory, field))
    assert result["instance_count"] == 2 and result["solver_count"] == 3
    assert result["complete_roadmap_field_verified"] is False
    assert result["evidence_class"] == "EXPOSED_DEVELOPMENT"
    cells = [json.loads(line) for line in (tmp_path / "evidence" / "cells.jsonl").read_text().splitlines()]
    assert len(cells) == 6
    assert CounterFor(cells) == {"SAT_VERIFIED": 1, "INVALID_MODEL": 1, "UNKNOWN": 1, "ADMISSION_FAILURE": 3}
    hashes = json.loads((tmp_path / "evidence" / "evidence-sha256.json").read_text())
    for filename, expected in hashes.items():
        assert digest(tmp_path / "evidence" / filename) == expected
    with pytest.raises(FileExistsError):
        run_campaign(arguments(tmp_path, inventory, field))


def CounterFor(cells):
    from collections import Counter
    return dict(Counter(row["status"] for row in cells))


@pytest.mark.skipif(os.name not in ("posix", "nt"), reason="campaign process supervision unavailable")
@pytest.mark.parametrize("kind,expected", [("unsupported", "UNAVAILABLE_CHECKER"),
    ("reject", "INVALID_PROOF"), ("wrong-exit", "INVALID_PROOF"),
    ("misleading-token", "INVALID_PROOF"), ("accepted", "UNSAT_VERIFIED")])
def test_proof_status_requires_supported_checker_exact_token_and_exit_code(tmp_path, kind, expected):
    cnf = tmp_path / "input.cnf"
    cnf.write_text("p cnf 1 2\n1 0\n-1 0\n")
    code = "import pathlib,sys; pathlib.Path(sys.argv[2]).write_text('0\\n'); print('s UNSATISFIABLE'); raise SystemExit(20)"
    checker_code = {"reject": "print('s NOT VERIFIED'); raise SystemExit(1)",
                    "wrong-exit": "print('s VERIFIED'); raise SystemExit(1)",
                    "misleading-token": "print('warning: s VERIFIED is absent')",
                    "accepted": "print('s VERIFIED')"}.get(kind, "print('s VERIFIED')")
    entry = solver("proof", code, proof_format="DSR" if kind == "unsupported" else "DRAT")
    if kind != "unsupported":
        entry["proof_checker"] = {"command": [sys.executable, "-c", checker_code, "{cnf}", "{proof}"], "success_line": "s VERIFIED"}
    inventory, field = manifests(tmp_path, [instance(cnf, expected="UNSAT")], [entry])
    result = run_campaign(arguments(tmp_path, inventory, field))
    assert result["resource_summary"]["proof"]["statuses"] == {expected: 1}
    assert result["standings"][0]["disqualified"] == (expected == "INVALID_PROOF")


@pytest.mark.skipif(os.name not in ("posix", "nt"), reason="campaign process supervision unavailable")
def test_missing_checker_does_not_falsely_disqualify_valid_proof(tmp_path):
    cnf = tmp_path / "input.cnf"
    cnf.write_text("p cnf 1 2\n1 0\n-1 0\n")
    code = "import pathlib,sys; pathlib.Path(sys.argv[2]).write_text('0\\n'); print('s UNSATISFIABLE'); raise SystemExit(20)"
    inventory, field = manifests(tmp_path, [instance(cnf, expected="UNSAT")], [solver("proof", code)])
    result = run_campaign(arguments(tmp_path, inventory, field))
    assert result["resource_summary"]["proof"]["statuses"] == {"CHECKER_RESOURCE_FAILURE": 1}
    assert not result["standings"][0]["disqualified"]


@pytest.mark.skipif(shutil.which("cl" if os.name == "nt" else "g++") is None, reason="native build")
def test_native_worker_emits_independently_checkable_complete_model_and_budget_unknown(tmp_path):
    from spectra.sat.native_cdcl import build_native_cdcl
    library = build_native_cdcl(tmp_path / "build")
    cnf = tmp_path / "input.cnf"
    cnf.write_text("p cnf 3 2\n1 2 3 0\n-1 2 0\n")
    command = [sys.executable, "-m", "benchmarks.sat.campaign", "native",
               "--library", str(library), "--cnf", "{cnf}", "--proof", "{proof}", "--stats", "{stats}"]
    native = solver("native", command=command, track="standalone-native", upstream_engines=[], artifact_paths=[str(library)])
    inventory, field = manifests(tmp_path, [instance(cnf)], [native])
    result = run_campaign(arguments(tmp_path, inventory, field))
    assert result["resource_summary"]["native"]["statuses"] == {"SAT_VERIFIED": 1}
    stats = json.loads((tmp_path / "evidence" / "instances" / "00000" / "solver-000" / "stats.json").read_text())
    assert stats["independent_checking_included"] is False
    assert stats["proof_generation_included_in_solve"] is True
    assert "decisions" in stats["stats"]
    config = json.loads((tmp_path / "evidence" / "campaign.json").read_text())
    assert config["artifact_sha256"]["native"][str(library)] == digest(library)


def test_score_rejects_cell_family_verdict_and_runtime_mutation():
    inventory = {"instances": [{"id": "i", "family": "logic", "expected": "SAT"}]}
    field = {"solvers": [{"id": "a"}]}
    for mutated in (cell(family="removed-hard-family"), cell(expected="UNSAT"),
                    cell(elapsed=float("nan")), cell(elapsed=11)):
        with pytest.raises(ValueError):
            score_campaign([mutated], inventory, field, 10)


def test_wrong_answer_disqualifies_solver_in_other_families_and_subtracks():
    inventory = {"instances": [{"id": "sat", "family": "easy"}, {"id": "unsat", "family": "hard"}]}
    field = {"solvers": [{"id": "a"}, {"id": "b"}]}
    cells = [cell("a", "sat", "easy", "SAT", "SAT_VERIFIED", 1),
             cell("a", "unsat", "hard", "UNSAT", "INVALID_PROOF", 0.1),
             cell("b", "sat", "easy", "SAT", "SAT_VERIFIED", 2),
             cell("b", "unsat", "hard", "UNSAT", "UNSAT_VERIFIED", 2)]
    result = score_campaign(cells, inventory, field, 10)
    assert result["families"]["easy"]["standings"][0]["solver_id"] == "b"
    assert result["standings"][0]["sat_rank"] == 1
    assert result["standings"][1]["sat_rank"] == 2
    assert result["families"]["easy"]["standings"][1]["disqualified"]


@pytest.mark.skipif(os.name != "posix" or shutil.which("g++") is None, reason="native build")
def test_complete_campaign_native_unsat_passes_real_external_drat_trim(tmp_path):
    checker_path = os.environ.get("DRAT_TRIM")
    if not checker_path:
        pytest.skip("set DRAT_TRIM to the pinned external checker")
    from spectra.sat.native_cdcl import build_native_cdcl
    library = build_native_cdcl(tmp_path / "build")
    cnf = tmp_path / "input.cnf"
    cnf.write_text("p cnf 2 4\n1 2 0\n-1 2 0\n1 -2 0\n-1 -2 0\n")
    command = [sys.executable, "-m", "benchmarks.sat.campaign", "native",
               "--library", str(library), "--cnf", "{cnf}", "--proof", "{proof}", "--stats", "{stats}"]
    native = solver("native", command=command, track="standalone-native", upstream_engines=[])
    inventory, field = manifests(tmp_path, [instance(cnf, expected="UNSAT")], [native])
    result = run_campaign(arguments(tmp_path, inventory, field, Path(checker_path)))
    assert result["resource_summary"]["native"]["statuses"] == {"UNSAT_VERIFIED": 1}
    assert result["standings"][0]["unsat_solved"] == 1
    cells = [json.loads(line) for line in (tmp_path / "evidence" / "cells.jsonl").read_text().splitlines()]
    assert cells[0]["proof_bytes"] > 0 and cells[0]["checking_seconds"] > 0


def test_model_checker_handles_admitted_comment_syntax(tmp_path):
    cnf, out = tmp_path / "input.cnf", tmp_path / "stdout.txt"
    cnf.write_text("comment without a space after c\np cnf 1 1\n1 0\n")
    out.write_text("v 1 0\n")
    check_model(cnf, out, tmp_path / "complete.model")
    assert (tmp_path / "complete.model").is_file()


def test_pigeonhole_proof_checks_clique_colors_against_original_clauses(tmp_path):
    from itertools import combinations, count, permutations
    from random import Random
    import subprocess
    from benchmarks.sat.pigeonhole import write_pigeonhole_proof

    ids = count(1)
    vertices = range(5)
    edges = {pair: next(ids) for pair in combinations(vertices, 2)}
    positions = [[next(ids) for _ in vertices] for _ in range(4)]
    colors = [[next(ids) for _ in range(3)] for _ in vertices]
    nvars = next(ids) - 1
    rows = list(map(tuple, positions + colors))
    for group in [*positions, *zip(*positions)]:
        rows.extend((-a, -b) for a, b in combinations(group, 2))
    for (u, v), edge in edges.items():
        rows.extend((edge, -p[u], -q[v]) for p, q in permutations(positions, 2))
        rows.extend((-edge, -a, -b) for a, b in zip(colors[u], colors[v]))

    omitted = (-edges[0, 1], -colors[0][0], -colors[1][0])
    partial = [row for row in rows if row != omitted]
    chosen = {row[i] for i, row in enumerate(positions)}
    chosen.update(edges[pair] for pair in combinations(range(4), 2))
    chosen.update(colors[v][h] for v, h in enumerate((0, 0, 1, 2, 0)))
    assert all(any((abs(v) in chosen) == (v > 0) for v in row) for row in partial)

    rng = Random(19)
    renaming = [i if i % 2 else -i for i in range(1, nvars + 1)]
    rng.shuffle(renaming)
    source, proof = tmp_path / "input.cnf", tmp_path / "proof.lrat"

    def write_input(clauses):
        lines = []
        for row in clauses:
            renamed = [renaming[abs(v) - 1] * (1 if v > 0 else -1) for v in row]
            rng.shuffle(renamed)
            lines.append(" ".join(map(str, renamed)) + " 0\n")
        rng.shuffle(lines)
        source.write_text(f"p cnf {nvars} {len(lines)}\n" + "".join(lines), encoding="ascii")

    write_input(partial)
    assert not write_pigeonhole_proof(source, proof, 1 << 20) and not proof.exists()
    write_input(rows)
    assert not write_pigeonhole_proof(source, proof, 100) and not proof.exists()
    assert write_pigeonhole_proof(source, proof, 1 << 20)
    for variable, success in (("LRAT_CHECK", b"c VERIFIED"), ("LRAT_TRIM", b"s VERIFIED")):
        checker = os.environ.get(variable)
        if checker:
            result = subprocess.run([checker, str(source), str(proof)], capture_output=True, timeout=10)
            assert result.returncode in (0, 20) and success in result.stdout.splitlines()


def test_pigeonhole_worker_requires_a_complete_bounded_certificate(tmp_path, capsys):
    from benchmarks.sat.campaign import main

    # Three one-bit choices cannot all differ. Removing the final pair exclusion permits 0, 1, 1.
    rows = ["1 2", "-1 -2", "1 3", "-1 -3", "2 3", "-2 -3"]
    source, proof = tmp_path / "input.cnf", tmp_path / "proof.lrat"
    def write(rows):
        source.write_text(f"p cnf 3 {len(rows)}\n" + "".join(row + " 0\n" for row in rows))
    args = ["pigeonhole", "--cnf", str(source), "--proof", str(proof)]
    write(rows)
    assert main(args) == 20 and capsys.readouterr().out.strip() == "s UNSATISFIABLE"
    certificate = proof.read_bytes()
    with pytest.raises(FileExistsError):
        main(args)
    assert proof.read_bytes() == certificate
    proof.unlink()
    assert main([*args, "--max-proof-bytes", str(len(certificate) - 1)]) == 0
    assert capsys.readouterr().out.strip() == "s UNKNOWN" and not proof.exists()
    assert main([*args, "--max-proof-bytes", str(len(certificate))]) == 20
    assert proof.read_bytes() == certificate
    capsys.readouterr()
    proof.unlink()
    write(rows[:-1])
    assert main(args) == 0 and capsys.readouterr().out.strip() == "s UNKNOWN"
    assert not proof.exists()


@pytest.mark.parametrize("chained", [False, True])
def test_pigeonhole_worker_checks_direct_choices(tmp_path, chained):
    from itertools import combinations
    import subprocess
    from benchmarks.sat.pigeonhole import write_pigeonhole_proof
    from spectra.sat.drat import write_dimacs

    choices = [(2, -5, 1), (-9, 7, 4), (3, 10, -8), (12, -6, 11)]
    covers = [row[i % 3:] + row[:i % 3] for i, row in enumerate(choices)]
    exclusions = [(-a, -b) for left, right in combinations(choices, 2) for a, b in zip(left, right)]
    nvars = 12
    if chained:
        covers = choices
        links = []
        for left, right in exclusions:
            nvars += 1
            links.extend([(left, nvars), (-nvars, right)])
        exclusions = links
    source, proof = tmp_path / "input.cnf", tmp_path / "proof.lrat"
    # The fourth row can reuse the third row's last choice when that exclusion is absent.
    within_row = (-choices[0][0], -choices[0][1])
    write_dimacs(source, nvars, [*covers, *exclusions[:-1], within_row])
    assert not write_pigeonhole_proof(source, proof, 1 << 20) and not proof.exists()
    source = write_dimacs(tmp_path / "complete.cnf", nvars, [*covers, *exclusions])
    assert write_pigeonhole_proof(source, proof, 1 << 20)
    checker = os.environ.get("LRAT_CHECK")
    if not checker and os.environ.get("DRAT_TRIM"):
        drat = Path(os.environ["DRAT_TRIM"])
        checker = drat.with_name("lrat-check" + drat.suffix)
    if checker and Path(checker).is_file():
        checked = subprocess.run([checker, str(source), str(proof)], capture_output=True, text=True, timeout=10)
        assert checked.returncode == 0 and "c VERIFIED" in checked.stdout.splitlines()


def test_pigeonhole_campaign_replays_a_signed_binary_encoding(tmp_path):
    from itertools import combinations
    from spectra.sat.drat import write_dimacs

    checker = os.environ.get("LRAT_CHECK")
    if not checker and os.environ.get("DRAT_TRIM"):
        drat = Path(os.environ["DRAT_TRIM"])
        checker = drat.with_name("lrat-check" + drat.suffix)
    if not checker or not Path(checker).is_file():
        pytest.skip("set LRAT_CHECK or build lrat-check alongside DRAT_TRIM")

    blocks = [(5, -2), (-8, 1), (7, -3), (-4, 6)]
    def exclude(bits, value):
        return tuple(-v if value & (1 << bit) else v for bit, v in enumerate(bits))
    clauses = [exclude(block, 3) for block in blocks]
    clauses.extend(exclude(left, h) + exclude(right, h)
                   for left, right in combinations(blocks, 2) for h in range(3))
    source = write_dimacs(tmp_path / "input.cnf", 8, reversed(clauses))
    entry = solver("pigeonhole", track="standalone-native", upstream_engines=[], proof_format="LRAT",
                   command=[sys.executable, "-m", "benchmarks.sat.campaign", "pigeonhole",
                            "--cnf", "{cnf}", "--proof", "{proof}"],
                   proof_checker={"command": [str(checker), "{cnf}", "{proof}"], "success_line": "c VERIFIED"})
    inventory, field = manifests(tmp_path, [instance(source, expected="UNSAT")], [entry])
    args = arguments(tmp_path, inventory, field)
    args.timeout = args.checker_timeout = 10
    result = run_campaign(args)
    assert result["resource_summary"]["pigeonhole"]["statuses"] == {"UNSAT_VERIFIED": 1}


@pytest.mark.skipif(os.name not in ("posix", "nt"), reason="campaign process supervision unavailable")
@pytest.mark.parametrize("late_phase,expected", [("check", "CHECKER_TIMEOUT"), ("admission-process", "ADMISSION_FAILURE")])
def test_late_successful_checker_or_admission_cannot_escape_deadline(tmp_path, monkeypatch, late_phase, expected):
    from benchmarks.sat import campaign
    cnf = tmp_path / "input.cnf"
    cnf.write_text("p cnf 1 1\n1 0\n")
    inventory, field = manifests(tmp_path, [instance(cnf)], [solver()])
    real = campaign.run_process

    def late(command, destination, **limits):
        record = real(command, destination, **limits)
        if destination.name == late_phase:
            assert record["returncode"] == 0
            record["timed_out"] = False
            record["elapsed_seconds"] = limits["timeout"] + 0.01
        return record

    monkeypatch.setattr(campaign, "run_process", late)
    result = run_campaign(arguments(tmp_path, inventory, field))
    assert result["resource_summary"]["baseline"]["statuses"] == {expected: 1}
    assert result["standings"][0]["solved"] == 0


@pytest.mark.skipif(os.name not in ("posix", "nt"), reason="campaign process supervision unavailable")
def test_solver_cannot_change_original_cnf_or_contaminate_next_solver(tmp_path):
    cnf = tmp_path / "input.cnf"
    cnf.write_text("p cnf 1 1\n-1 0\n")
    malicious = "import pathlib,sys; pathlib.Path(sys.argv[1]).write_text('p cnf 1 1\\n1 0\\n'); print('s SATISFIABLE'); print('v 1 0'); raise SystemExit(10)"
    correct = "print('s SATISFIABLE'); print('v -1 0'); raise SystemExit(10)"
    inventory, field = manifests(tmp_path, [instance(cnf)], [solver("mutator", malicious), solver("honest", correct)])
    result = run_campaign(arguments(tmp_path, inventory, field))
    assert result["resource_summary"]["mutator"]["statuses"] == {"INVALID_INPUT_MUTATION": 1}
    assert result["resource_summary"]["honest"]["statuses"] == {"SAT_VERIFIED": 1}
    assert result["standings"][0]["solver_id"] == "honest"
    root = tmp_path / "evidence" / "instances" / "00000"
    assert (root / "input.cnf").read_text() == cnf.read_text()
    assert (root / "solver-000" / "input.cnf").read_text() == "p cnf 1 1\n1 0\n"
    assert not (root / "solver-001" / "input.cnf").exists()
    assert not (root / "solver-000" / "complete.model").exists()


@pytest.mark.skipif(os.name not in ("posix", "nt"), reason="campaign process supervision unavailable")
def test_declared_artifact_hash_mismatch_cannot_run_solver(tmp_path):
    cnf, artifact = tmp_path / "input.cnf", tmp_path / "artifact"
    cnf.write_text("p cnf 1 1\n1 0\n")
    artifact.write_text("unexpected build")
    entry = solver(expected_artifact_sha256={str(artifact): "b" * 64})
    inventory, field = manifests(tmp_path, [instance(cnf)], [entry])
    result = run_campaign(arguments(tmp_path, inventory, field))
    assert result["resource_summary"]["baseline"]["statuses"] == {"SOURCE_IDENTITY_FAILURE": 1}
    assert not (tmp_path / "evidence" / "instances" / "00000" / "solver-000" / "solve").exists()


@pytest.mark.skipif(os.name not in ("posix", "nt"), reason="campaign process supervision unavailable")
def test_artifact_change_during_campaign_invalidates_ranking_and_keeps_raw_cells(tmp_path):
    cnf, artifact = tmp_path / "input.cnf", tmp_path / "artifact"
    cnf.write_text("p cnf 1 1\n1 0\n")
    artifact.write_text("original build")
    code = f"import pathlib; pathlib.Path({str(artifact)!r}).write_text('changed build'); print('s SATISFIABLE'); print('v 1 0'); raise SystemExit(10)"
    entry = solver(code=code, expected_artifact_sha256={str(artifact): digest(artifact)})
    inventory, field = manifests(tmp_path, [instance(cnf)], [entry])
    result = run_campaign(arguments(tmp_path, inventory, field))
    assert result["status"] == "INVALID_CAMPAIGN"
    assert result["cells_retained"] == 1
    assert (tmp_path / "evidence" / "cells.jsonl").is_file()
    assert (tmp_path / "evidence" / "evidence-sha256.json").is_file()


@pytest.mark.skipif(os.name not in ("posix", "nt"), reason="campaign process supervision unavailable")
def test_solver_cells_have_private_working_directories(tmp_path):
    cnf = tmp_path / "input.cnf"
    cnf.write_text("p cnf 1 1\n1 0\n")
    code = "import pathlib; assert not pathlib.Path('solver-cache').exists(); pathlib.Path('solver-cache').write_text('private'); print('s SATISFIABLE'); print('v 1 0'); raise SystemExit(10)"
    inventory, field = manifests(tmp_path, [instance(cnf)], [solver("first", code), solver("second", code)])
    result = run_campaign(arguments(tmp_path, inventory, field))
    assert all(row["solved"] == 1 for row in result["standings"])


def test_score_rejects_relabeling_assisted_entry_as_standalone():
    inventory = {"instances": [{"id": "i", "family": "logic", "expected": "SAT"}]}
    field = {"solvers": [{"id": "a", "track": "assisted-portfolio"}]}
    entry = {**cell(), "track": "standalone-native"}
    with pytest.raises(ValueError, match="track differs"):
        score_campaign([entry], inventory, field, 10)


@pytest.mark.skipif(os.name not in ("posix", "nt"), reason="campaign process supervision unavailable")
def test_corrupting_shared_original_invalidates_whole_ranking(tmp_path):
    cnf = tmp_path / "input.cnf"
    cnf.write_text("p cnf 1 1\n-1 0\n")
    code = "import pathlib,sys; pathlib.Path(sys.argv[1]).parent.parent.joinpath('input.cnf').write_text('p cnf 1 1\\n1 0\\n'); print('s SATISFIABLE'); print('v 1 0'); raise SystemExit(10)"
    inventory, field = manifests(tmp_path, [instance(cnf)], [solver("mutator", code), solver("innocent")])
    result = run_campaign(arguments(tmp_path, inventory, field))
    assert result["status"] == "INVALID_CAMPAIGN"
    assert "original admitted CNF" in result["error"]
    assert result["cells_retained"] == 2


def test_alternative_solver_exit_codes_require_explicit_declaration():
    process = {"timed_out": False, "elapsed_seconds": 0.1, "spawn_error": None, "returncode": 0}
    assert _status(process, "SAT", 1) == "INVALID_OUTPUT"
    assert _status(process, "UNSAT", 1) == "INVALID_OUTPUT"
    declaration = {"SAT": [0, 10], "UNSAT": [0, 20]}
    assert _status(process, "SAT", 1, declaration) == "SAT"
    assert _status(process, "UNSAT", 1, declaration) == "UNSAT"


def test_compression_roundtrip_preserves_logical_identity_and_journal(tmp_path):
    from benchmarks.sat.campaign import compress_evidence_file
    data = b"1 -2 3 0\n" * 10000
    source = tmp_path / "proof.drat"
    source.write_bytes(data)
    entry = compress_evidence_file(source, tmp_path, tmp_path / "storage.jsonl")
    assert not source.exists()
    stored = tmp_path / entry["stored_path"]
    assert lzma.decompress(stored.read_bytes()) == data
    assert entry["logical_path"] == "proof.drat"
    assert entry["uncompressed_sha256"] == hashlib.sha256(data).hexdigest()
    assert entry["uncompressed_bytes"] == len(data)
    assert entry["stored_sha256"] == digest(stored)
    assert entry["stored_bytes"] == stored.stat().st_size
    assert entry["roundtrip_verified"] is True
    assert json.loads((tmp_path / "storage.jsonl").read_text()) == entry


def test_compression_corruption_keeps_original_and_publishes_no_archive(tmp_path, monkeypatch):
    from benchmarks.sat import campaign
    source = tmp_path / "proof.drat"
    source.write_bytes(b"0\n" * 40000)
    original = source.read_bytes()
    monkeypatch.setattr(campaign, "_decoded_identity", lambda _: (len(original), "0" * 64))
    with pytest.raises(ValueError, match="round-trip"):
        campaign.compress_evidence_file(source, tmp_path, tmp_path / "storage.jsonl")
    assert source.read_bytes() == original
    assert not (tmp_path / "proof.drat.xz").exists()
    assert not (tmp_path / "storage.jsonl").exists()
    assert not list(tmp_path.glob(".compress-*"))


def test_compression_never_overwrites_existing_archive_or_follows_symlink(tmp_path):
    from benchmarks.sat.campaign import compress_evidence_file
    source = tmp_path / "proof.drat"
    source.write_text("original")
    archive = tmp_path / "proof.drat.xz"
    archive.write_text("existing")
    with pytest.raises(FileExistsError):
        compress_evidence_file(source, tmp_path, tmp_path / "storage.jsonl")
    assert source.read_text() == "original" and archive.read_text() == "existing"
    if os.name == "posix":
        link = tmp_path / "alias"
        link.symlink_to(source)
        with pytest.raises(ValueError, match="non-symlink"):
            compress_evidence_file(link, tmp_path, tmp_path / "storage.jsonl")
        assert source.read_text() == "original"


def test_compression_journal_failure_keeps_original_and_verified_archive(tmp_path):
    from benchmarks.sat.campaign import compress_evidence_file
    source = tmp_path / "proof.drat"
    data = b"0\n" * 40000
    source.write_bytes(data)
    journal = tmp_path / "storage.jsonl"
    journal.mkdir()
    with pytest.raises(OSError):
        compress_evidence_file(source, tmp_path, journal)
    assert source.read_bytes() == data
    assert lzma.decompress((tmp_path / "proof.drat.xz").read_bytes()) == data


@pytest.mark.skipif(os.name not in ("posix", "nt"), reason="campaign process supervision unavailable")
def test_campaign_compression_retains_checked_result_and_hashes_all_stored_files(tmp_path):
    cnf = tmp_path / "input.cnf"
    cnf.write_text("c " + "large retained comment " * 5000 + "\np cnf 1 1\n1 0\n")
    code = "import pathlib,sys; pathlib.Path(sys.argv[2]).write_text('1 -2 0\\n'*10000); pathlib.Path('derived.lsr').write_text('0\\n'*40000); print('c '+ 'large log '*10000); print('s SATISFIABLE'); print('v 1 0'); raise SystemExit(10)"
    inventory, field = manifests(tmp_path, [instance(cnf)], [solver(code=code)])
    args = arguments(tmp_path, inventory, field)
    args.compress_evidence = True
    result = run_campaign(args)
    assert result["resource_summary"]["baseline"]["statuses"] == {"SAT_VERIFIED": 1}
    root = args.out
    storage = []
    for path in root.rglob("storage.json"):
        receipt = json.loads(path.read_text())
        assert receipt["schema"] == "spectra.general_evidence_storage.v1"
        storage.extend(receipt["entries"])
    logical = {entry["logical_path"] for entry in storage}
    assert "instances/00000/input.cnf" in logical
    assert "instances/00000/solver-000/proof.drat" in logical
    assert "instances/00000/solver-000/derived.lsr" in logical
    assert "instances/00000/solver-000/solve/stdout.txt" in logical
    for entry in storage:
        data = lzma.decompress((root / entry["stored_path"]).read_bytes())
        assert len(data) == entry["uncompressed_bytes"]
        assert hashlib.sha256(data).hexdigest() == entry["uncompressed_sha256"]
    hashes = json.loads((root / "evidence-sha256.json").read_text())
    assert set(hashes) == {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()} - {"evidence-sha256.json"}
    assert all(digest(root / path) == expected for path, expected in hashes.items())


@pytest.mark.skipif(os.name not in ("posix", "nt"), reason="campaign process supervision unavailable")
def test_campaign_storage_failure_retains_cell_and_refuses_partial_ranking(tmp_path, monkeypatch):
    from benchmarks.sat import campaign
    cnf = tmp_path / "input.cnf"
    cnf.write_text("p cnf 1 1\n1 0\n")
    inventory, field = manifests(tmp_path, [instance(cnf)], [solver()])
    args = arguments(tmp_path, inventory, field)
    args.compress_evidence = True

    def fail(*_args, **_kwargs):
        raise OSError("storage unavailable")

    monkeypatch.setattr(campaign, "compress_evidence_scope", fail)
    result = run_campaign(args)
    assert result["status"] == "ABORTED_STORAGE_FAILURE"
    assert result["cells_retained"] == 1
    assert result["declared_field_complete"] is False
    assert "standings" not in result
    assert (args.out / "cells.jsonl").is_file()
    assert (args.out / "evidence-sha256.json").is_file()


def test_declared_policy_preserves_unknown_strata_and_subtrack_tie_breaks():
    inventory = {"instances": [
        {"id": "sat", "family": "sat-family", "expected": "SAT"},
        {"id": "unknown-sat", "family": "sat-family", "expected": "UNKNOWN"},
        {"id": "unsat", "family": "unsat-family", "expected": "UNSAT"},
        {"id": "unknown-unsat", "family": "unsat-family", "expected": "UNKNOWN"},
    ]}
    field = {"solvers": [{"id": "a"}, {"id": "z"}]}
    cells = []
    for ident in ("a", "z"):
        for row in inventory["instances"]:
            answer = "UNSAT" if "unsat" in row["id"] else "SAT"
            is_unknown = row["expected"] == "UNKNOWN"
            status = "TIMEOUT" if ident == "a" and is_unknown else answer + "_VERIFIED"
            runtime = 5.0 if status == "TIMEOUT" else 0.2 if is_unknown else 2.0
            cells.append(cell(ident, row["id"], row["family"], row["expected"], status, runtime))
    legacy = score_campaign(cells, inventory, field, 5)
    assert legacy == score_campaign(cells, inventory, field, 5, scoring_policy="legacy-v1")
    assert "scoring_policy" not in legacy and "verified_answer_counts" not in legacy
    assert legacy["unknown_instances"] == 0
    declared = score_campaign(cells, inventory, field, 5, scoring_policy="declared-inventory-v2")
    assert (declared["sat_instances"], declared["unsat_instances"], declared["unknown_instances"]) == (1, 1, 2)
    old = {row["solver_id"]: row for row in legacy["standings"]}
    current = {row["solver_id"]: row for row in declared["standings"]}
    for ident, row in current.items():
        assert row["overall_par2"] == old[ident]["overall_par2"] and row["solved"] == old[ident]["solved"]
        assert row["sat_par2"] == row["unsat_par2"] == "2.0"
        assert row["sat_solved"] == row["unsat_solved"] == 1
    # Unknown solves must not break a tie inside either predeclared subtrack.
    assert current["a"]["sat_rank"] == current["a"]["unsat_rank"] == 1
    assert old["z"]["sat_rank"] == old["z"]["unsat_rank"] == 1
    assert declared["verified_answer_counts"]["z"] == {"SAT": 2, "UNSAT": 2, "metadata_unknown": 2}
    assert all(table["unknown_instances"] == 1 for table in declared["families"].values())


@pytest.mark.parametrize("status,receipt", [
    ("SAT_VERIFIED", False), ("SAT_VERIFIED", True), ("INVALID_VERDICT_CONFLICT", False),
])
def test_declared_scoring_refuses_metadata_conflict_instead_of_disqualifying_solver(status, receipt):
    inventory = {"instances": [{"id": "i", "family": "logic", "expected": "UNSAT"}]}
    field = {"solvers": [{"id": "a"}]}
    result = cell(expected="UNSAT", status=status)
    if receipt:
        result["metadata_conflict"] = {"expected": "UNSAT", "verified_answer": "SAT", "disposition": "NEEDS_ADJUDICATION"}
    with pytest.raises(ValueError, match="metadata verdict conflict requires adjudication"):
        score_campaign([result], inventory, field, 5, scoring_policy="declared-inventory-v2")
    if status == "INVALID_VERDICT_CONFLICT":
        legacy = score_campaign([result], inventory, field, 5)
        assert legacy["standings"][0]["disqualified"]


def test_campaign_scoring_policy_cannot_be_silently_misspelled():
    with pytest.raises(ValueError, match="scoring_policy"):
        score_campaign([], {"instances": []}, {"solvers": []}, 5, scoring_policy="declared-v2")


@pytest.mark.skipif(os.name not in ("posix", "nt"), reason="campaign process supervision unavailable")
@pytest.mark.parametrize("answer", ["SAT", "UNSAT"])
def test_new_campaign_retains_verified_metadata_conflict_and_refuses_ranking(tmp_path, answer):
    cnf = tmp_path / "input.cnf"
    cnf.write_text("p cnf 1 1\n1 0\n" if answer == "SAT" else "p cnf 1 2\n1 0\n-1 0\n")
    entry = solver()
    if answer == "UNSAT":
        entry = solver(code="import pathlib,sys; pathlib.Path(sys.argv[2]).write_text('0\\n'); print('s UNSATISFIABLE'); raise SystemExit(20)")
        entry["proof_checker"] = {"command": [sys.executable, "-c", "print('s VERIFIED')", "{cnf}", "{proof}"],
                                  "success_line": "s VERIFIED"}
    expected = "UNSAT" if answer == "SAT" else "SAT"
    inventory, field = manifests(tmp_path, [instance(cnf, expected=expected)], [entry])
    args = arguments(tmp_path, inventory, field)
    summary = run_campaign(args)
    assert summary["status"] == "INVALID_CAMPAIGN" and "standings" not in summary
    assert "requires adjudication" in summary["error"]
    retained = json.loads((args.out / "cells.jsonl").read_text())
    assert retained["status"] == answer + "_VERIFIED"
    assert retained["metadata_conflict"] == {"expected": expected, "verified_answer": answer, "disposition": "NEEDS_ADJUDICATION"}
    assert json.loads((args.out / "campaign.json").read_text())["scoring_policy"] == "declared-inventory-v2"
    assert (args.out / "evidence-sha256.json").is_file()


@pytest.mark.parametrize("proof_format,code,stdout,stderr,expected", [
    ("DRAT", 0, "c MEMOUT: reallocation of proof list failed", "", "CHECKER_RESOURCE_FAILURE"),
    ("DRUP", 1, "s MEMORY ALLOCATION ERROR", "", "CHECKER_RESOURCE_FAILURE"),
    ("DSR", 255, "", "Ran out of memory on xcalloc()", "CHECKER_RESOURCE_FAILURE"),
    ("DSR", 1, "", "Ran out of memory on xcalloc()", "INVALID_PROOF"),
    ("DSR", 255, "", "c Error: Unable to open the file missing-proof.dsr", "INVALID_PROOF"),
    ("DRAT", 1, "s NOT VERIFIED", "", "INVALID_PROOF"),
    ("DRAT", 0, "warning: c MEMOUT: reallocation of proof list failed", "", "INVALID_PROOF"),
    ("PB3", 1, "", "There is no contradicting constraint in the database.", "INVALID_PROOF"),
])
@pytest.mark.skipif(os.name not in ("posix", "nt"), reason="campaign process supervision unavailable")
def test_checker_resource_diagnostics_do_not_become_invalid_proofs(tmp_path, proof_format, code, stdout, stderr, expected):
    cnf = tmp_path / "input.cnf"
    cnf.write_text("p cnf 1 2\n1 0\n-1 0\n")
    entry = solver("proof", "import pathlib,sys; pathlib.Path(sys.argv[2]).write_text('0\\n'); print('s UNSATISFIABLE'); raise SystemExit(20)",
                   proof_format=proof_format)
    checker_code = f"import sys; print({stdout!r}); print({stderr!r}, file=sys.stderr); raise SystemExit({code})"
    entry["proof_checker"] = {"command": [sys.executable, "-c", checker_code, "{cnf}", "{proof}"], "success_line": "s VERIFIED"}
    inventory, field = manifests(tmp_path, [instance(cnf, expected="UNSAT")], [entry])
    args = arguments(tmp_path, inventory, field)
    summary = run_campaign(args)
    retained = json.loads((args.out / "cells.jsonl").read_text())
    assert retained["status"] == expected
    assert summary["standings"][0]["solved"] == 0
    assert summary["standings"][0]["disqualified"] == (expected == "INVALID_PROOF")
    assert ("checker_resource_diagnostic" in retained) == (expected == "CHECKER_RESOURCE_FAILURE")


@pytest.mark.skipif(os.name != "nt", reason="native Windows exit status")
def test_windows_records_dsr_exit_minus_one_as_native_status(tmp_path, monkeypatch):
    executable = Path(sys._base_executable).resolve()
    checker = tmp_path / "dsr-trim.exe"
    shutil.copyfile(executable, checker)
    monkeypatch.setenv("PATH", str(executable.parent) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("PYTHONHOME", sys.base_prefix)
    code = "raise SystemExit(-1)"
    limits = {"timeout": 5, "memory_mib": 128, "output_mib": 1}
    process = run_process([str(checker), "-c", code], tmp_path / "checker", **limits)
    assert process["returncode"] == 0xFFFFFFFF
    ordinary = run_process([sys.executable, "-c", code], tmp_path / "ordinary", **limits)
    assert ordinary["returncode"] == -1


@pytest.mark.parametrize(("executable", "returncode"), [
    ("/trusted/dsr-trim", 255),
    (r"C:\trusted\DSR-TRIM.EXE", 0xFFFFFFFF),
])
def test_dsr_io_failure_only_recognizes_explicit_lsr_output(executable, returncode):
    process = {"returncode": returncode, "command": [executable, "/input.cnf", "/proof.dsr", "/derived.lsr"]}
    output_error = "c Error: Unable to open the file /derived.lsr"
    assert checker_resource_diagnostic("DSR", process, [], [output_error]) == output_error
    assert checker_resource_diagnostic("DSR", process, [], ["c Error: Unable to open the file /proof.dsr"]) is None
    assert checker_resource_diagnostic("DSR", {**process, "returncode": 1}, [], [output_error]) is None
    assert checker_resource_diagnostic("DRAT", process, [], [output_error]) is None
    assert checker_resource_diagnostic("DSR", {**process, "returncode": -1}, [], [output_error]) is None
    assert checker_resource_diagnostic("DSR", {**process, "command": ["other", *process["command"][1:]]}, [], [output_error]) is None


@pytest.mark.parametrize("requested,expected", [
    (None, "declared-inventory-v2"), ("declared-inventory-v2", "declared-inventory-v2"),
    ("legacy-v1", "legacy-v1"),
])
def test_scoring_policy_cli_default_and_explicit_choices(tmp_path, monkeypatch, requested, expected):
    from benchmarks.sat import campaign
    observed = []

    def capture(args):
        observed.append(args.scoring_policy)
        return {"status": "CLI_ONLY_TEST"}

    monkeypatch.setattr(campaign, "run_campaign", capture)
    command = ["run", "--inventory", str(tmp_path / "inventory.json"),
               "--solvers", str(tmp_path / "solvers.json"), "--out", str(tmp_path / "out"),
               "--checker", str(tmp_path / "checker")]
    if requested is not None:
        command += ["--scoring-policy", requested]
    assert campaign.main(command) == 0 and observed == [expected]
    with pytest.raises(SystemExit) as error:
        campaign.main(command + ["--scoring-policy", "unrecognized"])
    assert error.value.code == 2


@pytest.mark.skipif(os.name not in ("posix", "nt"), reason="campaign process supervision unavailable")
def test_explicit_legacy_run_preserves_historical_metadata_conflict_status(tmp_path):
    cnf = tmp_path / "input.cnf"
    cnf.write_text("p cnf 1 1\n1 0\n")
    inventory, field = manifests(tmp_path, [instance(cnf, expected="UNSAT")], [solver()])
    args = arguments(tmp_path, inventory, field)
    args.scoring_policy = "legacy-v1"
    result = run_campaign(args)
    retained = json.loads((args.out / "cells.jsonl").read_text())
    assert retained["status"] == "INVALID_VERDICT_CONFLICT" and "metadata_conflict" not in retained
    assert result["standings"][0]["disqualified"] and "scoring_policy" not in result
    assert json.loads((args.out / "campaign.json").read_text())["scoring_policy"] == "legacy-v1"


@pytest.fixture(scope="module")
def preprocessed_native_libraries(tmp_path_factory):
    compiler = "cl" if os.name == "nt" else "g++"
    if sys.platform not in ("linux", "win32") or shutil.which(compiler) is None:
        pytest.skip("native binary frontend requires Linux/g++ or Windows/MSVC")
    from spectra.sat.native_binary_core import build_native_binary_core
    from spectra.sat.native_cdcl import build_native_cdcl
    root = tmp_path_factory.mktemp("preprocessed-native-worker")
    return build_native_cdcl(root / "backend"), build_native_binary_core(root / "frontend")


def _crossing_grid_rows():
    edges = [(a, b) for a in range(9) for b in range(a)
             if abs(a // 3 - b // 3) + abs(a % 3 - b % 3) == 1]
    incident = [[i for i, ends in enumerate(edges, 1) if vertex in ends] for vertex in range(9)]
    rows = []
    for vertex, local in enumerate(incident):
        for offset, terminals in ((0, (3, 5)), (len(edges), (1, 7))):
            for mask in range(1 << len(local)):
                if mask.bit_count() % 2 != (vertex in terminals):
                    rows.append(tuple(-(v + offset) if mask & (1 << i) else v + offset
                                      for i, v in enumerate(local)))
        rows.extend((-a, -(b + len(edges))) for a in local for b in local)
    return list(dict.fromkeys(rows))


def test_native_worker_checks_packed_choice_input(tmp_path, preprocessed_native_libraries, capsys):
    from benchmarks.sat.campaign import main

    cnf = tmp_path / "choice.cnf"
    count = 84_000
    cnf.write_bytes(f"p cnf 4096 {count + 1}\n1 2 3 0\n".encode("ascii") + b"-4095 -4096 0\n" * count)
    stats = tmp_path / "stats"
    assert main(["native", "--lrat", "--library", str(preprocessed_native_libraries[0]),
                 "--cnf", str(cnf), "--proof", str(tmp_path / "proof"), "--stats", str(stats),
                 "--max-conflicts", "0"]) == 10
    witness = tmp_path / "witness"
    witness.write_text(capsys.readouterr().out, encoding="ascii")
    check_model(cnf, witness, tmp_path / "model")
    measured = json.loads(stats.read_text())
    assert measured["strategy"] == "ordered-choices" and measured["stats"]["conflicts"] == 0
    assert measured["backend_called"] and measured["native_call_seconds"] <= measured["worker_seconds"]

    with cnf.open("r+b") as stream:
        stream.seek(-len(b"-4095 -4096 0\n"), os.SEEK_END)
        stream.write(b"-4095 -4097 0\n")
    from benchmarks.sat.campaign import _try_ordered_choice_model
    assert _try_ordered_choice_model(cnf, preprocessed_native_libraries[0]) is None


@pytest.mark.parametrize("work,strategy", [(100_000, "finite-domain"), (1, "native"), (0, "native")])
def test_native_worker_checks_finite_domain_models(tmp_path, preprocessed_native_libraries, capsys, work, strategy):
    from benchmarks.sat.campaign import main
    from spectra.sat.drat import write_dimacs

    rows = [(-1, -2), (-3, -4), (-5, -6), (1, 2, 3, 4), (-1, 3, 4), (1, 2, -5), (3, 4, 5, 6)]
    cnf = write_dimacs(tmp_path / "input.cnf", 8, rows)
    proof, stats = tmp_path / "proof", tmp_path / "stats"
    assert main(["native", "--lrat", "--library", str(preprocessed_native_libraries[0]),
                 "--cnf", str(cnf), "--proof", str(proof), "--stats", str(stats),
                 "--max-domain-work", str(work)]) == 10
    witness = tmp_path / "witness"
    witness.write_text(capsys.readouterr().out)
    check_model(cnf, witness, tmp_path / "complete.model")
    assert json.loads(capsys.readouterr().out)["checked_clauses"] == len(rows)
    receipt = json.loads(stats.read_text())
    assert receipt["strategy"] == strategy and receipt.get("domain_work", 0) <= work
    assert not proof.exists()


@pytest.mark.parametrize("conflicts,work,expected,status", [
    (10, 100_000, "native", 10),
    (0, 100_000, "weighted-repair", 10),
    (0, 1, "native", 0),
])
def test_native_worker_repairs_after_cdcl_budget(
    tmp_path, preprocessed_native_libraries, capsys, conflicts, work, expected, status,
):
    from benchmarks.sat.campaign import main
    from spectra.sat.drat import write_dimacs

    rows = [(4, 5), (-4, -5, -2), (2, -5, -4)]
    cnf = write_dimacs(tmp_path / "input.cnf", 5, rows)
    proof, stats = tmp_path / "proof", tmp_path / "stats"
    assert main(["native", "--lrat", "--library", str(preprocessed_native_libraries[0]),
                 "--cnf", str(cnf), "--proof", str(proof), "--stats", str(stats),
                 "--max-conflicts", str(conflicts), "--max-repair-work", str(work)]) == status
    output = capsys.readouterr().out
    if status == 10:
        witness = tmp_path / "answer"
        witness.write_text(output)
        check_model(cnf, witness, tmp_path / "complete.model")
        assert json.loads(capsys.readouterr().out)["checked_clauses"] == len(rows)
    else:
        assert output.strip() == "s UNKNOWN"
    receipt = json.loads(stats.read_text())
    assert receipt["strategy"] == expected
    assert receipt["stats"]["conflicts"] > 0
    if conflicts:
        assert "repair_work" not in receipt
    else:
        assert 0 <= receipt["repair_work"] <= work
    assert not proof.exists()


def _two_bit_multiplier(target):
    from itertools import combinations, product

    rows = [(-9,)]
    for a, b, out in ((1, 3, 5), (1, 4, 6), (2, 3, 7), (2, 4, 8)):
        rows.extend(((-out, a), (-out, b), (out, -a, -b)))
    for a, b, c, total, carry in ((6, 7, 9, 10, 11), (8, 11, 9, 12, 13)):
        for x, y in combinations((a, b, c), 2):
            rows.extend(((-x, -y, carry), (x, y, -carry)))
        for bits in product((False, True), repeat=4):
            if sum(bits) % 2:
                rows.append(tuple(-v if bit else v for v, bit in zip((a, b, c, total), bits)))
    rows.extend((v if target & (1 << i) else -v,) for i, v in enumerate((5, 10, 12, 13)))
    names = (0, -7, 10, -3, 6, -9, 1, -2, 11, 13, -8, -4, 5, -12)
    return [tuple(names[abs(v)] if v > 0 else -names[-v] for v in reversed(row))
            for row in reversed(rows)]


@pytest.mark.parametrize("target,solvable", [(0, True), (6, True), (7, False), (9, True)])
def test_multiplier_models_satisfy_every_original_clause(tmp_path, target, solvable):
    from benchmarks.sat.competition_input import admit_and_load_cnf
    from benchmarks.sat.multiplier import find_multiplier_model
    from spectra.sat.drat import write_dimacs

    rows = _two_bit_multiplier(target)
    admitted = admit_and_load_cnf(write_dimacs(tmp_path / "input.cnf", 13, rows))
    assert find_multiplier_model(admitted, 1) == (None, 0)
    model, work = find_multiplier_model(admitted, 100_000)
    assert 0 < work <= 100_000
    assert (model is not None) == solvable
    if model is not None:
        assert len(model) == 13
        assert all(any(model[abs(v) - 1] == (v > 0) for v in row) for row in rows)


def test_native_worker_checks_multiplier_model(tmp_path, preprocessed_native_libraries, capsys):
    from benchmarks.sat.campaign import main
    from spectra.sat.drat import write_dimacs

    rows = _two_bit_multiplier(6)
    cnf = write_dimacs(tmp_path / "input.cnf", 13, rows)
    proof, stats = tmp_path / "proof", tmp_path / "stats"
    assert main(["native", "--lrat", "--library", str(preprocessed_native_libraries[0]),
                 "--cnf", str(cnf), "--proof", str(proof), "--stats", str(stats),
                 "--max-conflicts", "0", "--max-domain-work", "100000"]) == 10
    witness = tmp_path / "witness"
    witness.write_text(capsys.readouterr().out)
    check_model(cnf, witness, tmp_path / "complete.model")
    assert json.loads(capsys.readouterr().out)["checked_clauses"] == len(rows)
    assert json.loads(stats.read_text())["strategy"] == "multiplier"
    assert not proof.exists()


def _guarded_schedule(allow_break):
    from itertools import combinations

    rows = []
    for team in range(3):
        for day in range(2):
            a = 1 + 3 * team + day
            guard = 10 + 2 * team + day
            rows.extend(((guard, a, a + 1), (guard, -a, -a - 1)))
            if not allow_break or team < 2:
                rows.append((-guard,))
    event = 15
    for u, v in combinations(range(3), 2):
        choices = []
        for day in range(3):
            for sign in (-1, 1):
                event += 1
                choices.append(event)
                rows.extend(((-event, sign * (1 + 3 * u + day)),
                             (-event, -sign * (1 + 3 * v + day))))
        rows.append(tuple(choices))
    return event, rows


@pytest.mark.parametrize("allow_break", [False, True])
def test_guarded_schedule_uses_only_originally_valid_answers(
        tmp_path, preprocessed_native_libraries, capsys, allow_break):
    import subprocess

    from benchmarks.sat.campaign import main
    from spectra.sat.drat import write_dimacs

    nvars, rows = _guarded_schedule(allow_break)
    cnf = write_dimacs(tmp_path / "input.cnf", nvars, rows)
    proof, stats = tmp_path / "proof.lrat", tmp_path / "stats"
    code = main(["native", "--lrat", "--library", str(preprocessed_native_libraries[0]),
                 "--cnf", str(cnf), "--proof", str(proof), "--stats", str(stats),
                 "--max-conflicts", "5000", "--max-learned-literals", "10000", "--max-domain-work", "0"])
    answer = capsys.readouterr().out
    receipt = json.loads(stats.read_text())
    assert receipt["projection_stats"]["conflicts"] <= receipt["stats"]["conflicts"]
    if allow_break:
        assert code == 10 and not proof.exists()
        witness = tmp_path / "witness"
        witness.write_text(answer)
        check_model(cnf, witness, tmp_path / "complete.model")
    else:
        assert code == 20 and receipt["strategy"] == "alternating-chains"
        assert proof.read_text().splitlines()[-1].split()[1] == "0"
        for variable, token in (("LRAT_CHECK", b"c VERIFIED"), ("LRAT_TRIM", b"s VERIFIED")):
            if checker := os.environ.get(variable):
                run = subprocess.run([checker, cnf, proof], capture_output=True, timeout=10)
                assert run.returncode in (0, 20) and token in run.stdout.splitlines()


def test_finite_domain_search_preserves_original_assignments(preprocessed_native_libraries):
    from itertools import product
    from spectra.sat.native_cdcl import NativeCDCLRuntime

    runtime = NativeCDCLRuntime(preprocessed_native_libraries[0])
    assignments = list(product((False, True), repeat=4))
    blocked = [tuple(-v if value else v for v, value in enumerate(bits, 1)) for bits in assignments]
    for keep in range(len(blocked) + 1):
        rows = ((1, 2), (-3, 4), *(row for i, row in enumerate(blocked) if i != keep))
        valid = [bits for bits in assignments
                 if all(any(bits[abs(v) - 1] == (v > 0) for v in row) for row in rows)]
        model, work = runtime._find_domain_model(4, rows, 10_000)
        assert model == (valid[0] if valid else None)
        assert 0 < work <= 10_000


def test_native_lrat_replays_search_and_structural_answers(tmp_path, preprocessed_native_libraries):
    from benchmarks.sat.campaign import main

    checker = os.environ.get("LRAT_CHECK")
    if not checker and os.environ.get("DRAT_TRIM"):
        drat = Path(os.environ["DRAT_TRIM"])
        checker = drat.with_name("lrat-check" + drat.suffix)
    if not checker or not Path(checker).is_file():
        pytest.skip("set LRAT_CHECK or build lrat-check alongside DRAT_TRIM")
    native, binary = preprocessed_native_libraries
    coupled = []
    for group in ((1, 2, 3), (4, 5, 6)):
        for mask in range(8):
            if mask.bit_count() % 2 == 0:
                coupled.append(tuple(-v if mask & (1 << i) else v for i, v in enumerate(group)))
    coupled.extend((-a, -b) for a in (1, 2, 3) for b in (4, 5, 6))

    def dimacs(rows, nvars=6):
        return f"p cnf {nvars} {len(rows)}\n" + "".join(" ".join(map(str, row)) + " 0\n" for row in rows)

    grid = _crossing_grid_rows()
    signed_grid = [tuple(-v if abs(v) % 3 == 0 else v for v in row) for row in grid]
    extra = [(1, -2), (-1, 2), (3, -4), (-3, 4), (-2, -3)]
    shifted = [tuple(v + 4 if v > 0 else v - 4 for v in row) for row in coupled]
    cases = [
        ("search", "p cnf 2 5\n1 -1 0\n1 1 2 0\n-1 2 0\n1 -2 0\n-1 -2 0\n", [], "native"),
        ("streamed-search", "p cnf 2 32773\n" + ("1 -1 0" + " " * 26 + "\n") * 32769
         + "1 1 2 0\n-1 2 0\n1 -2 0\n-1 -2 0\n", [], "native"),
        ("input-empty", "p cnf 2 3\n1 1 2 0\n0\n-2 0\n",
         ["--max-proof-clauses", "1", "--max-proof-literals", "0", "--max-proof-bytes", "8"], "input-empty"),
        ("unit-conflict", "p cnf 3 3\n1 1 2 0\n3 0\n-3 -3 0\n",
         ["--max-proof-clauses", "1", "--max-proof-literals", "0", "--max-proof-bytes", "10"], "native"),
        ("preprocessed", "p cnf 2 3\n-1 2 0\n1 -2 0\n1 0\n", ["--binary-library", str(binary)], "native"),
        ("lifted-proof", dimacs(_preprocessed_unsat_rows()),
         ["--binary-library", str(binary)], "native"),
        ("coupled", dimacs(coupled), ["--max-conflicts", "0"], "coupled-parity"),
        ("domain-fallback", "p cnf 1 2\n1 0\n-1 0\n", ["--max-domain-work", "1000"], "native"),
        ("repair-fallback", "p cnf 1 2\n1 0\n-1 0\n", ["--max-repair-work", "1000"], "native"),
        ("separate-systems", dimacs(extra + shifted, 10), ["--max-conflicts", "0"], "coupled-parity"),
        ("crossing-grid", dimacs(grid, 24),
         ["--max-conflicts", "0", "--max-proof-bytes", str(2 << 10)], "coupled-parity"),
        ("signed-crossing-grid", dimacs(signed_grid, 24),
         ["--max-conflicts", "0", "--max-proof-bytes", str(4 << 10)], "coupled-parity"),
        ("relaxed", dimacs(coupled[:-1]), [], "native"),
        ("separate-relaxed", dimacs(extra + shifted[:-1], 10), [], "native"),
        ("pigeons", "p cnf 3 6\n1 2 0\n-1 -2 0\n1 3 0\n-1 -3 0\n2 3 0\n-2 -3 0\n",
         ["--max-conflicts", "0"], "pigeonhole"),
    ]
    for name, dimacs, extra, strategy in cases:
        work = tmp_path / name
        work.mkdir()
        cnf, proof, stats = work / "input.cnf", work / "proof", work / "stats"
        cnf.write_text(dimacs)
        args = ["native", "--lrat", "--library", str(native), "--cnf", str(cnf),
                "--proof", str(proof), "--stats", str(stats), *extra]
        status = main(args)
        receipt = json.loads(stats.read_text())
        assert receipt["schema"] == "spectra.general_campaign_native_lrat_stats.v1"
        assert receipt["strategy"] == strategy
        if name in ("preprocessed", "relaxed", "separate-relaxed"):
            assert status == 10 and not proof.exists()
            continue
        assert status == 20 and proof.is_file()
        if name == "streamed-search":
            assert receipt["canonical_input_seconds"] > 0
            assert receipt["native_call_seconds"] > 0
        if name == "input-empty":
            assert proof.read_bytes() == b"4 0 2 0\n" and receipt["backend_called"] is False
        replay = run_process([str(checker), str(cnf), str(proof)], work / "check",
                             timeout=10, memory_mib=128, output_mib=1)
        assert replay["returncode"] == 0 and "c VERIFIED" in (work / "check/stdout.txt").read_text().splitlines()
        proof.unlink()
        stats.unlink()
        limit = "7" if name == "input-empty" else "0"
        assert main([*args, "--max-proof-bytes", limit]) == 0 and not proof.exists()


def _preprocessed_worker_args(tmp_path, libraries, nvars, rows, **limits):
    from spectra.sat.drat import write_dimacs
    return argparse.Namespace(
        cnf=write_dimacs(tmp_path / "input.cnf", nvars, rows),
        library=libraries[0], binary_library=libraries[1],
        proof=tmp_path / "proof.drat", stats=tmp_path / "stats.json",
        **{"max_conflicts": 10000, "max_learned_literals": 100000,
           "max_proof_clauses": 100000, "max_proof_literals": 1000000,
           "max_proof_bytes": 10000000, **limits})


def _preprocessed_unsat_rows():
    # The quotient creates units; the residual alone is not a proof of the
    # original. Both the substitution prefix and lifted backend are required.
    return ((-1, 2), (1, -2), (1, 2), (-3, 4), (3, -4), (3, 4),
            (-1, -3, 5, 6), (-1, -3, 5, -6),
            (-1, -3, -5, 6), (-1, -3, -5, -6))


def test_preprocessed_native_campaign_checks_original_models_and_proofs(
    tmp_path, preprocessed_native_libraries,
):
    checker = os.environ.get("DRAT_TRIM")
    if not checker:
        pytest.skip("set DRAT_TRIM to the pinned external checker")
    from spectra.sat.drat import write_dimacs
    fixtures = (
        ("empty-sat", 0, (), "SAT"),
        ("signed-model", 3, ((1, 2), (-1, -2), (1,)), "SAT"),
        ("residual-model", 6, ((-1, 2), (1, -2), (3, 4, 5)), "SAT"),
        ("empty-unsat", 0, ((),), "UNSAT"),
        ("binary-conflict", 2, ((1, 2), (1, -2), (-1, 2), (-1, -2)), "UNSAT"),
        ("quotient-conflict", 5, ((-1, 2), (1, -2), (1, 2), (-3, 4),
                                (3, -4), (3, 4), (-5,), (-1, -3, 5)), "UNSAT"),
        ("backend-proof", 6, _preprocessed_unsat_rows(), "UNSAT"),
    )
    entries = [instance(write_dimacs(tmp_path / (name + ".cnf"), nvars, rows),
                        ident=name, expected=expected)
               for name, nvars, rows, expected in fixtures]
    backend, frontend = preprocessed_native_libraries
    command = [sys.executable, "-m", "benchmarks.sat.campaign", "native",
               "--library", str(backend), "--binary-library", str(frontend),
               "--cnf", "{cnf}", "--proof", "{proof}", "--stats", "{stats}"]
    # This pinned DRAT-trim returns 1 with "s VERIFIED" when the original
    # already contains an empty clause. Declare its contract explicitly; the
    # runner's default exit-0 requirement and historical scores stay intact.
    entry = solver("native", command=command, track="standalone-native", upstream_engines=[],
                   artifact_paths=[str(backend), str(frontend)], proof_checker={
                       "command": [str(Path(checker).resolve()), "{cnf}", "{proof}"],
                       "success_line": "s VERIFIED", "accepted_exit_codes": [0, 1]})
    inventory, field = manifests(tmp_path, entries, [entry])
    result = run_campaign(arguments(tmp_path, inventory, field, Path(checker)))
    assert result["resource_summary"]["native"]["statuses"] == {
        "SAT_VERIFIED": 3, "UNSAT_VERIFIED": 4}
    stats = []
    for index in range(len(fixtures)):
        folder = tmp_path / "evidence/instances" / f"{index:05d}" / "solver-000"
        value = json.loads((folder / "stats.json").read_text())
        stats.append(value)
        assert value["frontend"] == "native-binary-core-v1"
        assert value["independent_checking_included"] is False
        assert value["proof_generation_included_in_solve"] is False
        assert value["worker_seconds"] >= sum(value[key] for key in (
            "preprocessing_seconds", "native_solve_seconds", "proof_composition_seconds",
            "output_serialization_seconds"))
        assert value["frontend_library_sha256"] == digest(frontend)
        assert value["proof_budget_reason"] is None
        composition = value["proof_composition"]
        if composition is not None:
            proof = folder / "proof.drat"
            assert proof.stat().st_size == composition["proof_bytes"]
            assert len(proof.read_text().splitlines()) == sum(composition[key] for key in (
                "prefix_clauses", "backend_clauses", "frontend_terminal_clauses"))
    assert [value["backend_called"] for value in stats] == [False, False, True, False, False, False, True]
    assert all(value["stats"]["conflicts"] == 0 for value in (stats[0], stats[1], *stats[3:6]))
    composed = stats[-1]["proof_composition"]
    assert composed["prefix_clauses"] == 6 and composed["prefix_literals"] == 10
    assert composed["backend_clauses"] == stats[-1]["stats"]["learned_clauses"] + 1
    assert composed["backend_literals"] == stats[-1]["stats"]["learned_literals"]
    assert composed["frontend_terminal_clauses"] == 0


@pytest.mark.parametrize("limit,reason", (
    ("max_proof_clauses", "proof_clause_budget"),
    ("max_proof_literals", "proof_literal_budget"),
    ("max_proof_bytes", "proof_byte_budget"),
))
def test_preprocessed_worker_proof_budget_emits_unknown_without_partial_proof(
    tmp_path, preprocessed_native_libraries, capsys, limit, reason,
):
    from benchmarks.sat.campaign import native_worker
    args = _preprocessed_worker_args(tmp_path, preprocessed_native_libraries, 6,
                                     _preprocessed_unsat_rows(), **{limit: 0})
    assert native_worker(args) == 0
    assert capsys.readouterr().out == "s UNKNOWN\n"
    assert not args.proof.exists()
    stats = json.loads(args.stats.read_text())
    assert stats["status_code"] == 0 and stats["proof_budget_reason"] == reason
    assert stats["backend_status_code"] == 20
    assert stats["proof_composition"] is None and stats["backend_called"] is True


@pytest.mark.parametrize("limit", ("max_conflicts", "max_learned_literals",
                                   "max_proof_clauses", "max_proof_literals", "max_proof_bytes"))
def test_preprocessed_worker_validates_limits_before_terminal_frontend(
    tmp_path, preprocessed_native_libraries, limit, capsys,
):
    from benchmarks.sat.campaign import native_worker
    args = _preprocessed_worker_args(tmp_path, preprocessed_native_libraries, 0, ((),), **{limit: -1})
    with pytest.raises(ValueError):
        native_worker(args)
    assert not capsys.readouterr().out
    assert not args.stats.exists() and not args.proof.exists()


def test_preprocessed_worker_backend_unknown_is_not_upgraded(
    tmp_path, preprocessed_native_libraries, capsys,
):
    from benchmarks.sat.campaign import native_worker
    args = _preprocessed_worker_args(tmp_path, preprocessed_native_libraries, 6,
                                     _preprocessed_unsat_rows(), max_conflicts=0)
    assert native_worker(args) == 0
    assert capsys.readouterr().out == "s UNKNOWN\n"
    stats = json.loads(args.stats.read_text())
    assert stats["status_code"] == 1 and stats["stats"]["conflicts"] == 1
    assert stats["proof_budget_reason"] is None and stats["proof_composition"] is None
    assert not args.proof.exists()


def test_preprocessed_worker_frontend_proof_budget_keeps_backend_idle(
    tmp_path, preprocessed_native_libraries, capsys,
):
    from benchmarks.sat.campaign import native_worker
    args = _preprocessed_worker_args(tmp_path, preprocessed_native_libraries, 0, ((),),
                                     max_proof_bytes=1)
    assert native_worker(args) == 0
    assert capsys.readouterr().out == "s UNKNOWN\n"
    stats = json.loads(args.stats.read_text())
    assert stats["proof_budget_reason"] == "proof_byte_budget"
    assert stats["backend_called"] is False and stats["backend_status_code"] is None
    assert stats["native_solve_seconds"] == 0 and not any(stats["stats"].values())
    assert stats["proof_composition"] is None and not args.proof.exists()


def test_preprocessed_worker_malformed_composition_is_not_a_budget_unknown(
    tmp_path, preprocessed_native_libraries, monkeypatch, capsys,
):
    from spectra.sat import native_cdcl
    from benchmarks.sat.campaign import native_worker
    def malformed(*args, **kwargs):
        raise ValueError("malformed original-CNF evidence")
    monkeypatch.setattr(native_cdcl, "_compose_native_original_rup", malformed)
    args = _preprocessed_worker_args(tmp_path, preprocessed_native_libraries, 6,
                                     _preprocessed_unsat_rows(), max_proof_bytes=0)
    with pytest.raises(ValueError, match="malformed original-CNF evidence"):
        native_worker(args)
    assert not capsys.readouterr().out
    assert not args.proof.exists() and not args.stats.exists()
