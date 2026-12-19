"""Count model parameters, not serialized checkpoint values or optimizer state."""

from __future__ import annotations

import argparse
import os
from collections import Counter
from pathlib import Path

import torch

from nonbonded.identity import digest, read, save

SOURCE = "c31f8bbba550ca8b5065f98bd0239d3e838b0ebab06615b8b6aa0f827a0b1bf0"
R1 = "8cafd3f977f7c2135bc3fcc7345cc0038124b968cbf0d30903fc7834be78b055"
SPEC = "9429421b429f49f7b9bd01066d725dbcba97736f23222019895dc0dba77ab2e6"
HUB = "cd37e8b8dcc54e4f6279cdcd5312de01047fe6ef6891a7a288af4edc5a0900e0"


def require(check, why):
    if not check:
        raise ValueError(why)


def count(model, seen):
    parts = Counter()
    dtypes = Counter()
    total = 0
    for name, p in model.named_parameters():
        storage = p.untyped_storage()
        key = (str(p.device), storage.data_ptr())
        require(
            key not in seen and p.numel() > 0 and torch.isfinite(p).all(),
            "Shared or invalid storage " + name,
        )
        seen.add(key)
        parts[name.split(".")[0]] += p.numel()
        dtypes[str(p.dtype)] += p.numel()
        total += p.numel()
    require(total == sum(p.numel() for p in model.parameters()), "Miscounted tensors")
    return dict(
        parameters=total,
        blocks=parts,
        dtype=dtypes,
        buffers=sum(v.numel() for v in model.buffers()),
    )


def official_weights(root):
    from compare import official

    require(digest(root / "resources/hf.json") == HUB, "Wrong public release")
    source = official.provenance(root)
    reported = official.load()
    seen = set()
    results = {}
    for branch, (obj, domain) in official.MODELS.items():
        nets = obj.models if branch == "ff" else [obj]
        info = []
        for i, net in enumerate(nets, 1):
            sub = f"ByteFF-26/models/member-{i:02d}" if branch == "ff" else "ByteFF-Pol-25/model"
            filename = Path(os.environ["BYTEFF2_ASSET_ROOT"]) / sub / "optimal.pt"
            row = count(net, seen)
            data = torch.load(filename, map_location="cpu", weights_only=True)
            state = data["model_state_dict"]
            require(
                state.keys() == net.state_dict().keys()
                and all(torch.equal(p, state[k]) for k, p in net.named_parameters()),
                "Wrong member",
            )
            require(
                row["parameters"] == reported[branch]["parameters"][i - 1], "Different loaded model"
            )
            row.update(checkpoint_fields=sorted(data), file_bytes=filename.stat().st_size)
            info.append(row)
        results[official.VERSIONS[branch]] = dict(
            members=info, elements=sorted(domain), total=sum(r["parameters"] for r in info)
        )
    return dict(release=source, models=results)


def internal(run):
    from medium import shards
    from reference import ELEMENTS

    original = read(run / "evidence/architecture.json", SPEC)
    folder = run / "shards/b8m"
    book = read(folder / "manifest.json", R1)
    require(
        book["step"] == 110760 and book["elements"] == original["elements"] == list(ELEMENTS),
        "Wrong R1",
    )
    profiles = {}
    for domain, z in (("all", ELEMENTS), ("HCNO", (1, 6, 7, 8)), ("HO", (1, 8))):
        profiles[domain] = {}
        for profile in ("joint", "effective", "point", "dipole", "quadrupole", "physical"):
            net, meta = shards.load(folder, z, profile, expected_hash=R1)
            row = count(net, set())
            require(
                row["parameters"]
                == meta["retained"]
                == sum(book["files"][k]["parameters"] for k in meta["used"]),
                "Subnet mismatch",
            )
            if domain == "all" and profile == "joint":
                require(
                    row["parameters"] == original["parameters"] == book["parameters"],
                    "Total mismatch",
                )
                trained = sum(
                    v.numel() for k, v in net.named_parameters() if original["state"][k][2]
                )
                require(trained == original["trainable"], "Freeze mask mismatch")
            profiles[domain][profile] = row
    return dict(
        weights=R1,
        architecture=SPEC,
        elements=book["elements"],
        trainable=trained,
        frozen=original["frozen"],
        profiles=profiles,
        files={k: v["parameters"] for k, v in book["files"].items()},
    )


def run(a):
    require(digest(a.root / "evidence/spec.md") == SOURCE, "Unrecognized scope")
    output = a.root / "records" / (a.mode + ".json")
    require(not output.exists(), "Already counted")
    if a.mode == "external":
        result = official_weights(a.root)
    elif a.mode == "internal":
        result = internal(a.model)
    else:
        org, ext = [read(a.root / "records" / (k + ".json")) for k in ("internal", "external")]
        require(
            org["source"] == ext["source"] == digest(__file__)
            and org["spec"] == ext["spec"] == SOURCE,
            "Mixed runs",
        )
        total = org["profiles"]["all"]["joint"]["parameters"]
        ratios = {}
        for label, m in ext["models"].items():
            member = {v["parameters"] for v in m["members"]}
            require(len(member) == 1, "Unequal member sizes")
            ratios[label] = dict(
                relative_to_one=total / member.pop(), relative_to_release=total / m["total"]
            )
        result = dict(ours=org, official=ext, ratios=ratios)
        print(ratios)
    print(
        save(output, dict(**result, spec=SOURCE, source=digest(__file__), torch=torch.__version__))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("mode", choices=("external", "internal", "compare"))
    p.add_argument("--model", type=Path)
    run(p.parse_args())
