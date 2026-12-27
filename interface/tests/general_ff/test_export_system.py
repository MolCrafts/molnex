"""The common command must preserve the requested static interaction set."""

from __future__ import annotations

import hashlib
import json

import pytest

import export_system as api


def spec(profile=api.FULL, rank=0, polar=False, cloud=False):
    base = dict(
        profile=profile,
        electrostatics=dict(permanent_rank=rank, polarization=polar, penetration=cloud),
    )
    if profile == api.FULL:
        base.update(mode="direct", interactions=["electrostatics"])
    return base


@pytest.mark.parametrize("model", ("b8m", "b8m-physical"))
def test_periodic_medium_has_only_native_monopoles_and_clouds(model):
    assert api.choose(spec(), model, has_input=True) == "fixed"
    assert api.choose(spec(cloud=True), model, has_input=True, compact=True) == "periodic_cloud"
    for item in [spec(polar=True), spec(rank=1), spec(rank=2, cloud=True), spec(api.RESPONSE)]:
        with pytest.raises(ValueError):
            api.choose(item, model, has_input=True)
    with pytest.raises(ValueError):
        api.choose(spec(), model, compact=True, has_input=True)
    with pytest.raises(ValueError):
        api.choose(spec(), model)


def test_medium_cluster_profiles_are_explicitly_physical():
    for requested, mode in [
        (spec(api.BENT, rank=2), "bent"),
        (spec(api.BENT, rank=1, polar=True), "bent"),
        (spec(api.RESPONSE, polar=True), "response"),
        (spec(api.SPHERICAL, cloud=True), "spherical"),
    ]:
        assert api.choose(requested, "b8m-physical") == mode
        with pytest.raises(ValueError):
            api.choose(requested, "b8m")
    for invalid in [
        spec(api.BENT, rank=2, cloud=True),
        spec(api.RESPONSE, rank=1, polar=True),
        spec(api.SPHERICAL, polar=True, cloud=True),
    ]:
        with pytest.raises(ValueError):
            api.choose(invalid, "b8m-physical")


def test_supported_forms():
    for m in ("b7s", "b7e", "b5all"):
        assert api.choose(spec(), m, has_input=True) == "fixed"
    assert api.choose(spec(cloud=True), "b5all", has_input=True, compact=True) == "periodic_cloud"
    assert api.choose(spec(api.BENT, rank=2, polar=True), "b5all") == "bent"
    assert api.choose(spec(api.RESPONSE, polar=True), "b5all") == "response"
    assert api.choose(spec(api.SPHERICAL, cloud=True), "b5all") == "spherical"


@pytest.mark.parametrize(
    ("request_spec", "model", "has_input", "compact"),
    [
        (spec(), "b7s", False, False),
        (spec(), "b5all", True, True),
        (spec(cloud=True), "b7s", True, False),
        (spec(polar=True), "b7e", True, False),
        (spec(rank=2), "b5all", True, False),
        (spec(rank=False), "b5all", True, False),
        (spec(api.BENT, cloud=True), "b5all", False, False),
        (spec(api.BENT, rank=2), "b5all", True, False),
        (spec(api.RESPONSE, polar=True, cloud=True), "b5all", False, False),
        (spec(api.SPHERICAL, cloud=True), "b7e", False, False),
        (spec(api.SPHERICAL, cloud=1), "b5all", False, False),
        (dict(spec(), interactions=["electrostatics", "vdw"]), "b5all", True, False),
    ],
)
def test_reject_inconsistent_flags(request_spec, model, has_input, compact):
    with pytest.raises(ValueError):
        api.choose(request_spec, model, has_input=has_input, compact=compact)


def test_broken_configuration_never_writes_partial_system(tmp_path, monkeypatch):
    request = tmp_path / "request.json"
    dest = tmp_path / "new"
    request.write_text('{"profile":"x", "profile":"y"}')
    with pytest.raises(ValueError, match="Duplicate"):
        api.build_system(request, tmp_path, "b5all", dest)
    assert not dest.exists()
    request.write_text(json.dumps(spec(api.SPHERICAL)))
    monkeypatch.setattr(api, "checkpoint", lambda *args: tmp_path / "model.pt")

    def invalid(variant, spec, request, parent, target, source, weights, compact):
        target.mkdir()
        (target / "system.in").write_text("bad")
        return dict(
            engine_files=["system.in", "system.data"],
            files={"system.in": "0" * 64, "system.data": "1" * 64},
        )

    monkeypatch.setattr(api, "render", invalid)
    with pytest.raises(ValueError, match="Invalid engine file"):
        api.build_system(request, tmp_path, "b5all", dest)
    assert not dest.exists()
    dest.mkdir()
    file = dest / "user.data"
    file.write_text("keep")
    with pytest.raises(FileExistsError):
        api.build_system(request, tmp_path, "b5all", dest)
    assert file.read_text() == "keep"


def test_no_extra_dependencies():
    sha = hashlib.sha256(b"file").hexdigest()
    files = {"system.in": sha, "system.data": sha}
    meta = dict(files=files, engine_files=list(files))
    assert api.dependencies(meta, "bent") == files
    for name in ("../leak", "weights.pt", "system.key", "run.py"):
        with pytest.raises(ValueError):
            api.dependencies(dict(meta, engine_files=[*files, name]), "bent")
    with pytest.raises(ValueError):
        api.dependencies(dict(engine_files=files, exported_types=1), "periodic_cloud")
