"""Allow trajectory checks only on the complete validated lattice of native inputs."""

from __future__ import annotations

import argparse
from pathlib import Path

from extended_box import audit, export, fixtures, reference
from fixed_fit.contract import require
from nonbonded.identity import digest, read, save


def review(s):
    cases = {f"{n}-{m}" for n in fixtures.BASE for m in fixtures.SETTINGS}
    shifts = {
        f"{n}-{m}-{op}"
        for n in audit.MD
        for m in fixtures.SETTINGS
        for op in ("translate", "reorder")
    }
    require(
        s["passed"]
        and not s["failed"]
        and s["permit"] is None
        and set(s["cases"]) == {key + "-initial" for key in cases} | shifts
        and set(s["symmetry"]) == set(audit.MD)
        and set(s["maxima"]) == set(audit.LIMITS),
        "Missing profiles or symmetry checks",
    )
    for body in audit.MD:
        require(
            len(s["symmetry"][body]) == 2 * len(fixtures.SETTINGS), "Missing transformed samples"
        )
    for key, r in s["cases"].items():
        require(
            r["passed"]
            and r["frames"] == 1
            and all(0 <= v < audit.LIMITS[k] for k, v in r["errors"].items()),
            "Failed native check " + key,
        )
    for k, v in s["maxima"].items():
        require(
            v == max(r["errors"].get(k, 0.0) for r in s["cases"].values()) and v < audit.LIMITS[k],
            "Invalid maximum",
        )
    for mode in ("S2", "P2"):
        require(
            s["cases"]["butane-" + mode + "-initial"]["checks"]["initial"]["compiled"] == [1, 0],
            "Graph check",
        )
    for name, n, p in (("methanol", 0, 0), ("ethanol", 6, 0), ("butane", 54, 18)):
        r = s["cases"][name + "-P2-initial"]
        c = r["checks"]["initial"]
        require(
            c["radial_pairs"] == n
            and c["permanent_pairs"] == p
            and (abs(r["work"][0]) > 1e-6) == (p > 0),
            "Missing intragroup control",
        )
    return sorted(cases)


def run(root, driver, stamp):
    s = read(root / "records/static.json", stamp)
    require(
        len(stamp) == 64
        and s["spec"] == export.SPEC == digest(root / "evidence/spec.md")
        and s["driver"] == digest(driver)
        and all(
            s[k] == digest(Path(m.__file__))
            for k, m in (
                ("analysis", audit),
                ("fixtures", fixtures),
                ("reference", reference),
                ("export", export),
            )
        ),
        "Unverified static protocol or engine",
    )
    out = root / "evidence/permitted.json"
    if out.exists():
        raise FileExistsError(out)
    print(
        save(
            out,
            dict(
                passed=True,
                cases=review(s),
                driver=s["driver"],
                fixtures=s["fixtures"],
                export=s["export"],
                spec=s["spec"],
                static=stamp,
                source=digest(Path(__file__)),
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("driver", type=Path)
    p.add_argument("stamp")
    run(**vars(p.parse_args()))
