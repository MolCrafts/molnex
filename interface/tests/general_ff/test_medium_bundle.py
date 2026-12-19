"""Distribution guards independent of any live run or model files."""

from __future__ import annotations

import hashlib
import zipfile

import pytest

from medium.bundle import Bundle


def test_sealed_relative_archives(tmp_path):
    raw = tmp_path / "native"
    raw.mkdir()
    (raw / "charges.in").write_bytes(b"set atom 1 charge -1\n")
    (raw / ".missing").write_bytes(b"ignored")
    a = Bundle()
    a.tree(raw, "native")
    a.add("README.md", b"hello\n")
    first = tmp_path / "a.zip"
    second = tmp_path / "b.zip"
    a.write(first)
    a.write(second)
    assert first.read_bytes() == second.read_bytes()
    with zipfile.ZipFile(first) as z:
        assert z.namelist() == ["README.md", "native/charges.in", "SHA256SUMS"]
        for line in z.read("SHA256SUMS").decode().splitlines():
            h, k = line.split("  ")
            assert hashlib.sha256(z.read(k)).hexdigest() == h
    for name in (
        "../model.pt",
        "/absolute",
        "a/../b",
        "a//b",
        "a\\b",
        "README.md",
        ".",
        "SHA256SUMS",
    ):
        with pytest.raises(ValueError):
            a.add(name, b"")
    link = tmp_path / "link"
    link.symlink_to(raw / "charges.in")
    with pytest.raises(ValueError):
        a.add("other.in", link)


def test_release_failure_is_atomic(tmp_path):
    p = tmp_path / "previous.zip"
    p.write_bytes(b"previous")
    for payload, expected in [(b"invalid", "0" * 64), (b"/" + b"tmp" + b"/hidden", None)]:
        b = Bundle()
        b.add("model.txt", payload, expected)
        with pytest.raises(ValueError):
            b.write(p)
        assert p.read_bytes() == b"previous"
