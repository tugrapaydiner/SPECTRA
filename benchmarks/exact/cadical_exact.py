"""Receipt-bound official CaDiCaL adapter for proof-carrying exact banks."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import time

from spectra._json import read_bounded
from spectra._native_build import publish_build

ADAPTER_SOURCE = Path(__file__).with_name("cadical_exact_native.cpp")
PROOF_SUPPORT_SOURCE = Path(__file__).with_name("direct_twosat_native.cpp")
CADICAL_COMMIT = "c60730422e758ef1cebe7aeddf2dda31c996bf04"
CADICAL_TAG = "rel-3.0.1"
SCHEMA = "spectra.cadical_exact_build.v4"
LEGACY_SCHEMA = "spectra.cadical_exact_build.v3"
MSVC_HEADER = Path(__file__).with_name("msvc") / "unistd.h"
# SHA-256 manifests of the 160 upstream source inputs and the 91 compiled units.
PINNED_INPUTS = "7cd890f3abf7e169a9c9615e3eab0a6e3b71b790094d28015fb49dc7f43ebe8b"
PINNED_CORE = "408be158c9bce59aec9b00582b221e58c42ff45f09fb78b99c8676ac6459ca7c"
PINNED_HEADER = "b7111690c61935b9c096d3701be59b3c3d26c555eab8e070f19eb2a97dc5d38c"
DEFAULT_BYTES = 512 << 20


class _Stats(ctypes.Structure):
    _fields_ = [
        ("n", ctypes.c_uint32),
        ("edges", ctypes.c_uint32),
        ("queries", ctypes.c_uint32),
        ("pins", ctypes.c_uint32),
        ("clauses", ctypes.c_uint32),
        ("components", ctypes.c_uint32),
        ("sat", ctypes.c_uint32),
        ("unsat", ctypes.c_uint32),
        ("solves", ctypes.c_uint32),
        ("failed_assumptions", ctypes.c_uint32),
        ("output_bytes", ctypes.c_uint64),
        ("proof_bytes", ctypes.c_uint64),
    ]


@dataclass(frozen=True)
class CadicalExactResult:
    output: bytes
    info: dict


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_records(paths: list[Path]) -> tuple[list[dict], str]:
    records = []
    manifest = hashlib.sha256()
    for path in paths:
        observed = _sha256(path)
        records.append({"name": path.name, "sha256": observed})
        manifest.update(path.name.encode("utf-8"))
        manifest.update(b"\0")
        manifest.update(observed.encode("ascii"))
        manifest.update(b"\n")
    return records, manifest.hexdigest()


def _run(
    command: list[str], *, cwd: Path, timeout: int = 900
) -> subprocess.CompletedProcess:
    completed = subprocess.run(
        command,
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    if completed.returncode:
        raise RuntimeError(
            f"command failed ({completed.returncode}): {' '.join(command)}\n"
            + completed.stdout
            + completed.stderr
        )
    return completed


def _snapshot_core(source: Path, target: Path) -> tuple[list[Path], list[Path]]:
    if not source.is_dir():
        raise ValueError("CaDiCaL source tree is incomplete")
    inputs = sorted(
        (path for path in source.iterdir() if path.suffix in (".c", ".cpp", ".h", ".hpp")),
        key=lambda path: path.name,
    )
    if len(inputs) != 160:
        raise ValueError("CaDiCaL source inventory differs from the pinned release")
    target.mkdir()
    remaining = 5 << 20  # All 160 pinned files occupy about 2 MiB before CRLF conversion.
    copies = []
    for path in inputs:
        data = read_bounded(path, max_bytes=remaining)
        remaining -= len(data)
        copy = target / path.name
        copy.write_bytes(data.replace(b"\r\n", b"\n"))
        copies.append(copy)
    if _source_records(copies)[1] != PINNED_INPUTS:
        raise ValueError("CaDiCaL source bytes differ from the pinned release")
    cpp = [p for p in copies if p.suffix == ".cpp" and not p.name.endswith("ical.cpp")]
    return cpp, [p for p in copies if p.suffix == ".c"]


def _tool(name: str) -> str:
    resolved = shutil.which(name)
    if resolved is None:
        raise FileNotFoundError(name)
    return resolved


def _linux_optimization(sanitizer: str) -> list[str]:
    if sanitizer == "none":
        return ["-O3", "-DNDEBUG"]
    return ["-O1", "-g", "-fno-omit-frame-pointer", "-fsanitize=" + sanitizer,
            "-fno-sanitize-recover=all"]


def _build_objects(scratch, cpp, c, compiler, c_compiler, sanitizer, windows):
    src = scratch / "src"
    objects = scratch / "objects"
    objects.mkdir()
    logs = []
    if windows:
        common = [
            "/nologo", "/c", "/O2", "/MT", "/DNDEBUG", "/DNBUILD", "/DNOMINMAX",
            "/D_CRT_SECURE_NO_WARNINGS", "/D_CRT_NONSTDC_NO_WARNINGS", "/Zc:preprocessor",
            "/I" + str(scratch / "msvc"), "/I" + str(src), "/FI" + str(scratch / "msvc/unistd.h"),
        ]
        cpp_flags = [*common, "/std:c++17", "/EHsc", "/D__PRETTY_FUNCTION__=__FUNCSIG__"]
        c_flags = [*common, "/std:c11"]
        for driver, flags, sources in ((compiler, cpp_flags, cpp), (c_compiler, c_flags, c)):
            for index in range(0, len(sources), 12):
                group = sources[index:index + 12]
                logs.append(_run([driver, *flags, *(str(p) for p in group)], cwd=objects))
        archive = scratch / "cadical-core.lib"
        archiver = _tool("lib")
        members = [p.stem + ".obj" for p in (*cpp, *c)]
        archive_command = [archiver, "/nologo", "/OUT:" + str(archive), *members]
    else:
        optimization = _linux_optimization(sanitizer)
        common = ["-fPIC", "-DNBUILD", "-I" + str(src), *optimization]
        cpp_flags = ["-std=c++11", *common]
        c_flags = ["-std=c11", *common]
        for driver, flags, sources in ((compiler, cpp_flags, cpp), (c_compiler, c_flags, c)):
            for p in sources:
                logs.append(_run([driver, *flags, "-c", str(p), "-o", p.stem + ".o"], cwd=objects))
        archive = scratch / "libcadical-pic.a"
        archiver = _tool("ar")
        members = [p.stem + ".o" for p in (*cpp, *c)]
        archive_command = [archiver, "rcs", str(archive), *members]
    archive_result = _run(archive_command, cwd=objects)
    if not archive.is_file():
        raise RuntimeError("CaDiCaL core archive was not produced")
    return archive, {
        "cadical_cpp_compile_flags": cpp_flags,
        "cadical_c_compile_flags": c_flags,
        "cadical_archive_sha256": _sha256(archive),
        "archiver": archiver,
        "archive_command": archive_command,
        "archive_stdout": archive_result.stdout,
        "archive_stderr": archive_result.stderr,
        "official_compile_stdout": "".join(log.stdout for log in logs),
        "official_compile_stderr": "".join(log.stderr for log in logs),
    }


def build_cadical_exact_runtime(
    directory: str | Path,
    cadical_source: str | Path,
    *,
    compiler: str | None = None,
    c_compiler: str | None = None,
    sanitizer: str = "none",
) -> Path:
    """Build the pinned official core and its proof adapter on Linux or Windows x64."""
    windows = os.name == "nt" and platform.machine().lower() in ("amd64", "x86_64")
    if not windows and platform.system() != "Linux":
        raise NotImplementedError("the CaDiCaL adapter builds on Linux and Windows x64")
    if sanitizer not in ("none", "undefined", "address,undefined") or (windows and sanitizer != "none"):
        raise ValueError("unsupported sanitizer on this platform")
    source_dir = Path(cadical_source).resolve(strict=True) / "src"
    destination = Path(directory).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    library = destination / ("cadical_exact.dll" if windows else "libcadical_exact.so")
    if library.exists() or (destination / "build.json").exists():
        raise FileExistsError("CaDiCaL adapter build outputs already exist")

    started = time.perf_counter_ns()
    with tempfile.TemporaryDirectory(dir=destination) as directory_name:
        scratch = Path(directory_name)
        src = scratch / "src"
        cpp, c = _snapshot_core(source_dir, src)
        records, manifest = _source_records([*cpp, *c])
        adapter = scratch / ADAPTER_SOURCE.name
        support = scratch / PROOF_SUPPORT_SOURCE.name
        shutil.copyfile(ADAPTER_SOURCE, adapter)
        shutil.copyfile(PROOF_SUPPORT_SOURCE, support)
        compatibility = None
        if windows:
            compatibility = scratch / "msvc" / "unistd.h"
            compatibility.parent.mkdir()
            shutil.copyfile(MSVC_HEADER, compatibility)
        cxx = _tool(compiler or ("cl" if windows else "g++"))
        cc = _tool(c_compiler or (cxx if windows else "gcc"))
        archive, record = _build_objects(scratch, cpp, c, cxx, cc, sanitizer, windows)
        target = scratch / library.name
        if windows:
            adapter_command = [
                cxx, "/nologo", "/std:c++17", "/O2", "/MT", "/EHsc", "/fp:strict",
                "/DNDEBUG", "/DNOMINMAX", "/Zc:preprocessor", "/FI" + str(compatibility),
                "/I" + str(src), "/LD", str(adapter), str(archive), "psapi.lib", "advapi32.lib",
                "/link", "/INCREMENTAL:NO", "/OPT:REF", "/OPT:ICF", "/OUT:" + str(target),
            ]
            version_args = ["/?"]
        else:
            optimization = _linux_optimization(sanitizer)
            adapter_command = [
                cxx, "-std=c++17", "-shared", "-fPIC", "-fvisibility=hidden", "-Wall",
                "-Wextra", "-Werror", "-fno-fast-math", "-ffp-contract=off", *optimization,
                "-I" + str(src), str(adapter), str(archive), "-pthread", "-ldl", "-o", str(target),
            ]
            version_args = ["--version"]
        linked = _run(adapter_command, cwd=scratch)
        cxx_version = _run([cxx, *version_args], cwd=scratch, timeout=30)
        c_version = cxx_version if cc == cxx else _run([cc, *version_args], cwd=scratch, timeout=30)
        record.update({
            "schema": SCHEMA,
            "cadical_repository": "arminbiere/cadical",
            "cadical_tag": CADICAL_TAG,
            "cadical_commit": CADICAL_COMMIT,
            "cadical_input_manifest_sha256": PINNED_INPUTS,
            "cadical_header_sha256": _sha256(src / "cadical.hpp"),
            "cadical_source_files": records,
            "cadical_source_manifest_sha256": manifest,
            "msvc_compat_sha256": _sha256(compatibility) if compatibility else None,
            "adapter_source": adapter.name,
            "adapter_source_sha256": _sha256(adapter),
            "proof_support_source": support.name,
            "proof_support_source_sha256": _sha256(support),
            "library": library.name,
            "library_sha256": _sha256(target),
            "cxx_compiler": (cxx_version.stderr + cxx_version.stdout).strip().splitlines()[0],
            "c_compiler": (c_version.stderr + c_version.stdout).strip().splitlines()[0],
            "adapter_command": adapter_command,
            "adapter_stdout": linked.stdout,
            "adapter_stderr": linked.stderr,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "sanitizer": sanitizer,
            "elapsed_ns": time.perf_counter_ns() - started,
        })
        publish_build(target, library, record)
    return library


def _check_receipt(library: Path) -> dict:
    receipt = library.with_name("build.json")
    value = json.loads(receipt.read_text(encoding="utf-8"))
    required = {
        "schema",
        "cadical_repository",
        "cadical_tag",
        "cadical_commit",
        "cadical_header_sha256",
        "cadical_source_files",
        "cadical_source_manifest_sha256",
        "cadical_cpp_compile_flags",
        "cadical_c_compile_flags",
        "cadical_archive_sha256",
        "archiver",
        "archive_command",
        "archive_stdout",
        "archive_stderr",
        "official_compile_stdout",
        "official_compile_stderr",
        "adapter_source",
        "adapter_source_sha256",
        "proof_support_source",
        "proof_support_source_sha256",
        "library",
        "library_sha256",
        "cxx_compiler",
        "c_compiler",
        "adapter_command",
        "adapter_stdout",
        "adapter_stderr",
        "platform",
        "machine",
        "sanitizer",
        "elapsed_ns",
    }
    if type(value) is not dict or value.get("schema") not in (SCHEMA, LEGACY_SCHEMA):
        raise ValueError("CaDiCaL adapter build receipt differs")
    if value["schema"] == SCHEMA:
        required.update(("cadical_input_manifest_sha256", "msvc_compat_sha256"))
    if set(value) != required:
        raise ValueError("CaDiCaL adapter build receipt differs")
    if value["schema"] == SCHEMA:
        compat = _sha256(MSVC_HEADER) if library.suffix.lower() == ".dll" else None
        if value["cadical_input_manifest_sha256"] != PINNED_INPUTS or value["msvc_compat_sha256"] != compat:
            raise ValueError("CaDiCaL source inputs differ from the pinned build")
    if (
        value["cadical_repository"] != "arminbiere/cadical"
        or value["cadical_tag"] != CADICAL_TAG
        or value["cadical_commit"] != CADICAL_COMMIT
    ):
        raise ValueError("CaDiCaL external source identity differs")
    files = value["cadical_source_files"]
    if (
        type(files) is not list
        or len(files) < 41
        or not any(row.get("name") == "kitten.c" for row in files if type(row) is dict)
        or any(
            type(row) is not dict
            or set(row) != {"name", "sha256"}
            or type(row["name"]) is not str
            or type(row["sha256"]) is not str
            or len(row["sha256"]) != 64
            for row in files
        )
    ):
        raise ValueError("CaDiCaL source manifest differs")
    manifest = hashlib.sha256()
    for row in files:
        manifest.update(row["name"].encode("utf-8"))
        manifest.update(b"\0")
        manifest.update(row["sha256"].encode("ascii"))
        manifest.update(b"\n")
    if (manifest.hexdigest() != value["cadical_source_manifest_sha256"]
            or manifest.hexdigest() != PINNED_CORE or value["cadical_header_sha256"] != PINNED_HEADER):
        raise ValueError("CaDiCaL source manifest hash differs")
    if value["adapter_source"] != ADAPTER_SOURCE.name:
        raise ValueError("CaDiCaL adapter source name differs")
    if value["proof_support_source"] != PROOF_SUPPORT_SOURCE.name:
        raise ValueError("CaDiCaL proof support source name differs")
    if value["adapter_source_sha256"] != _sha256(ADAPTER_SOURCE):
        raise ValueError("CaDiCaL adapter source hash differs")
    if value["proof_support_source_sha256"] != _sha256(PROOF_SUPPORT_SOURCE):
        raise ValueError("CaDiCaL proof support source hash differs")
    if (
        value["library"] != library.name
        or value["library_sha256"] != _sha256(library)
    ):
        raise ValueError("CaDiCaL adapter library hash differs")
    return value


class CadicalExactRuntime:
    """Receipt-bound wrapper around the official CaDiCaL exact adapter."""

    def __init__(self, library: str | Path):
        self.path = Path(library).resolve(strict=True)
        self.receipt = _check_receipt(self.path)
        self._library = ctypes.CDLL(str(self.path))
        self._library.cadical_exact_signature.argtypes = []
        self._library.cadical_exact_signature.restype = ctypes.c_char_p
        self._library.cadical_exact_solve.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(_Stats),
        ]
        self._library.cadical_exact_solve.restype = ctypes.c_int
        self._library.cadical_exact_error.argtypes = []
        self._library.cadical_exact_error.restype = ctypes.c_char_p
        self._library.cadical_exact_free.argtypes = [ctypes.c_void_p]
        self._library.cadical_exact_free.restype = None
        raw_signature = self._library.cadical_exact_signature()
        self.signature = (
            raw_signature.decode("utf-8", "replace") if raw_signature else ""
        )
        if "cadical" not in self.signature.lower():
            raise RuntimeError(
                "combined library does not report a CaDiCaL signature"
            )

    def solve_session_packet(
        self, packet: bytes, *, max_bytes: int = DEFAULT_BYTES
    ) -> CadicalExactResult:
        if type(packet) is not bytes:
            raise TypeError("CaDiCaL adapter packet must be bytes")
        if type(max_bytes) is not int or not 1 <= max_bytes < 1 << 64:
            raise ValueError("max_bytes must be a positive uint64")
        buffer = (ctypes.c_uint8 * len(packet)).from_buffer_copy(packet)
        pointer = ctypes.c_void_p()
        size = ctypes.c_size_t()
        stats = _Stats()
        code = self._library.cadical_exact_solve(
            buffer,
            len(packet),
            max_bytes,
            ctypes.byref(pointer),
            ctypes.byref(size),
            ctypes.byref(stats),
        )
        if code:
            raw = self._library.cadical_exact_error()
            message = (
                raw.decode("utf-8", "replace")
                if raw
                else "CaDiCaL adapter failed"
            )
            if code == 1:
                raise ValueError(message)
            if code == 2:
                raise MemoryError(message)
            raise RuntimeError(message)
        try:
            output = ctypes.string_at(pointer, size.value)
        finally:
            self._library.cadical_exact_free(pointer)
        return CadicalExactResult(
            output=output,
            info={
                "backend": "official-cadical-proof-adapter",
                "cadical_repository": self.receipt["cadical_repository"],
                "cadical_tag": self.receipt["cadical_tag"],
                "cadical_commit": self.receipt["cadical_commit"],
                "cadical_signature": self.signature,
                "cadical_source_manifest_sha256": self.receipt[
                    "cadical_source_manifest_sha256"
                ],
                "vertices": stats.n,
                "edges": stats.edges,
                "queries": stats.queries,
                "pins": stats.pins,
                "clauses": stats.clauses,
                "components": stats.components,
                "sat": stats.sat,
                "unsat": stats.unsat,
                "solves": stats.solves,
                "failed_assumptions": stats.failed_assumptions,
                "output_bytes": stats.output_bytes,
                "proof_bytes": stats.proof_bytes,
                "adapter_source_sha256": self.receipt[
                    "adapter_source_sha256"
                ],
                "proof_support_source_sha256": self.receipt[
                    "proof_support_source_sha256"
                ],
                "library_sha256": self.receipt["library_sha256"],
                "query_answer_cache": False,
                "portable_unsat_certificate": True,
                "prepared_input": True,
                "input_schema": "SBC1",
                "output_schema": "SCQ2",
            },
        )
