"""Receipts and isolated installation checks for the MolPy directory distribution."""

from __future__ import annotations

import base64
import hashlib
import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def builder(monkeypatch):
    bench = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
    monkeypatch.syspath_prepend(str(bench))
    return importlib.import_module("acceptance.molpy_release")


def test_compact_delivery_carries_the_pbe0_identity_reader(builder):
    import qm_provenance

    roster = json.loads(builder.read_verified(builder.HERE / "molpy_files.json", builder.ROSTER))
    sources = set(roster[builder.COMPACT]["sources"])
    assert {
        "qm_provenance.py",
        "medium/validate_reference.py",
        "production/quantum.py",
        "transfer/challenge_qm.py",
    } <= sources
    builder.read_verified(builder.BENCH / "transfer/challenge_qm.py", qm_provenance.MOLPY)


def seal(folder, files):
    body = (json.dumps({"files": files}, sort_keys=True, indent=2) + "\n").encode()
    (folder / "manifest.json").write_bytes(body)
    entries = dict(files, **{"manifest.json": hashlib.sha256(body).hexdigest()})
    (folder / "SHA256SUMS").write_text("".join(f"{entries[k]}  {k}\n" for k in sorted(entries)))


def test_readback_reconstructs_only_the_initial_payload(builder, tmp_path):
    reader = importlib.import_module("acceptance.molpy_readback")
    (tmp_path / "weights").write_bytes(b"original")
    files = {"weights": builder.sha(b"original")}
    for report in sorted(reader.REPORTS[builder.COMPACT]):
        seal(tmp_path, files)
        with pytest.raises(ValueError, match="Incomplete validation"):
            reader.original_files(tmp_path, builder.COMPACT)
        (tmp_path / report).write_bytes(b"checked")
        files[report] = builder.sha(b"checked")
    seal(tmp_path, files)
    assert reader.original_files(tmp_path, builder.COMPACT) == {"weights": b"original"}
    (tmp_path / "weights").write_bytes(b"changed")
    with pytest.raises(ValueError, match="payload"):
        reader.original_files(tmp_path, builder.COMPACT)


def test_readback_rejects_missing_or_changed_proof(builder, tmp_path):
    reader = importlib.import_module("acceptance.molpy_readback")
    after = tmp_path / "after"
    after.mkdir()
    proof = b'{"matches":[]}'
    (after / "comparison.json").write_bytes(proof)
    with pytest.raises(ValueError, match="Changed"):
        reader.verify(tmp_path, tmp_path, "f" * 64)
    with pytest.raises(ValueError, match="Incomplete set"):
        reader.verify(tmp_path, tmp_path, builder.sha(proof))


@pytest.mark.parametrize("change", ["extra", "bytes", "checks", "missing", "duplicate-key"])
def test_manifest_covers_the_exact_directory(builder, tmp_path, change):
    f = tmp_path / "data"
    f.write_bytes(b"ok")
    files = {"data": builder.sha(b"ok")}
    seal(tmp_path, files)
    assert builder.check_payload(tmp_path) == files
    if change == "extra":
        (tmp_path / "unlisted").touch()
    elif change == "bytes":
        f.write_bytes(b"modified")
    elif change == "checks":
        (tmp_path / "SHA256SUMS").write_text("")
    elif change == "missing":
        f.unlink()
    else:
        path = tmp_path / "manifest.json"
        body = path.read_text().replace('"files": {', '"files": {}, "files": {')
        path.write_text(body)
        (tmp_path / "SHA256SUMS").write_text(
            f"{files['data']}  data\n{builder.sha(body.encode())}  manifest.json\n"
        )
    with pytest.raises(ValueError):
        builder.check_payload(tmp_path)


@pytest.mark.parametrize("change", ["file", "folder", "broken", "newline", "backslash"])
def test_delivery_refuses_links_and_ambiguous_names(builder, tmp_path, change):
    root = tmp_path / "source"
    root.mkdir()
    if change in ("newline", "backslash"):
        (root / ("one\nline" if change == "newline" else "one\\line")).touch()
    else:
        target = tmp_path / "original"
        if change == "folder":
            target.mkdir()
        elif change == "file":
            target.touch()
        (root / "link").symlink_to(target)
    with pytest.raises(ValueError):
        builder.safe_files(root)


def installation(builder, site):
    metadata = Path("molcrafts_molpy-0.20.1.dist-info")
    blobs = {
        builder.BINARY: b"\x7fELFfixture",
        "molpy/__init__.py": b"",
        "molpy/py.typed": b"",
        f"{metadata}/METADATA": b"Name: molcrafts-molpy\n",
        f"{metadata}/WHEEL": f"Tag: {builder.ABI}\n".encode(),
        f"{metadata}/licenses/LICENSE": b"terms",
    }
    rows = []
    for name, data in blobs.items():
        target = site / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        token = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        rows.append(f"{name},sha256={token},{len(data)}\n")
    (site / metadata / "RECORD").write_text("".join(rows) + f"{metadata}/RECORD,,\n")
    return {k: builder.sha(v) for k, v in blobs.items()}


@pytest.mark.parametrize("change", ["binary", "source", "unlisted", "missing", "linked"])
def test_refuse_contaminated_molpy_before_rsync(builder, tmp_path, change):
    site = tmp_path / "site"
    installation(builder, site)
    entry = site / "molpy/__init__.py"
    if change == "binary":
        (site / builder.BINARY).write_bytes(b"\x7fELFchanged")
    elif change == "source":
        entry.write_text("changed")
    elif change == "unlisted":
        (site / "molpy/unlisted.py").touch()
    elif change == "missing":
        (site / "molpy/py.typed").unlink()
    else:
        entry.unlink()
        entry.symlink_to("py.typed")
    out = tmp_path / "copy"
    with pytest.raises(ValueError):
        builder.runtime(site, out)
    assert not out.exists()


def test_runtime_keeps_only_the_verified_python_package(builder, tmp_path):
    site = tmp_path / "site"
    expected = installation(builder, site)
    (site / "unrelated.py").touch()
    (site / "molpy/__pycache__").mkdir()
    (site / "molpy/__pycache__/ignored.pyc").touch()
    out = tmp_path / "copy"
    builder.runtime(site, out)
    assert builder.check_payload(out) == expected
    assert (out / builder.BINARY).stat().st_mode & 0o111
    with pytest.raises(ValueError):
        builder.runtime(site, out)
