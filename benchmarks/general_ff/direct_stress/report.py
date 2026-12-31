"""Pool energy-derivative diagnostics without replacing the original pressure records."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean, median

from direct_stress import control as c
from fixed_fit.contract import require
from molecular_virial import pressure as p
from nonbonded.identity import digest, read, save


def stats(values):
    return dict(
        low=min(values),
        high=max(values),
        mean=mean(values),
        median=median(values),
        absolute=max(map(abs, values)),
    )


def summary(rows):
    result = {}
    for field in ("S", "M", "D", "M-S", "D-S", "M-D"):
        items = [r["measure"][field] for r in rows]
        result[field] = {
            k: stats([x[k] for x in items])
            for k in ("energy", "pressure", "extrap", "error", "spread", "raw", "rigid")
        }
        result[field]["failures"] = sum(not t["ok"] for t in items)
    for row in rows:
        for k in ("energy", "extrap", "pressure"):
            m = row["measure"]
            require(abs(m["M-S"][k] - m["D-S"][k] - m["M-D"][k]) < 1e-5, "Unclosed terms")
    return result


def summarize_control(entries):
    def across(field, key):
        return stats([row["fields"][field][key] for row in entries])

    return dict(
        fields={
            f: {k: across(f, k) for k in ("energy", "force", "before", "after", "pressure_change")}
            for f in p.FIELDS
        },
        pairs={f: stats([row["pairs"][f] for row in entries]) for f in ("M-S", "D-S", "M-D")},
    )


def run(a):
    original = {}
    terms = {}
    controls = {}
    origins = {}
    entry = {}
    audits = {}
    for tag, stamp, patch, source in a.trial:
        require(tag not in entry and tag in c.TAGS, "Duplicate or missing arm")
        path = a.control / f"records/batch-{tag}.json"
        raw = c.records(a.original, tag, stamp)
        actual = read(a.original / f"records/energy-{tag}.json", stamp)
        require(actual["origin"] == source, "Unpaired intervention")
        trial = read(path, patch)
        require(
            trial["passed"]
            and trial["source"] == stamp
            and trial["tag"] == tag
            and trial["header"]["plan"] == c.PLAN
            and trial["header"]["control"] == c.BINARY
            and trial["header"]["analysis"] == digest(c.SOURCE)
            and set(trial["results"]) == set(raw),
            "Mismatched validation data",
        )
        origins[tag] = source
        terms[tag] = stamp
        controls[tag] = patch
        entry[tag] = list(raw.values())
        audits[tag] = list(trial["results"].values())
        for k, v in trial["results"].items():
            require(v["passed"] and raw[k]["pass_energy"], "Failed paired consistency")
            for f in p.FIELDS:
                require(
                    v["fields"][f]["before"] == raw[k]["measure"][f]["error"],
                    "Mismatched derivative",
                )
    require(
        set(entry) == c.TAGS and all(len(t) == 8 for t in entry.values()), "Incomplete fixed panel"
    )
    for m in "SP":
        original[m] = summary([r for tag in sorted(entry) if tag[0] == m for r in entry[tag]])
    all_rows = [r for tag in sorted(entry) for r in entry[tag]]
    checks = summary(all_rows)
    original.update(pooled=checks)
    body = dict(
        spec=p.SPEC,
        terms=origins,
        records=terms,
        program=digest(__file__),
        frames=len(all_rows),
        native=sum(r["pass_native"] for r in all_rows),
        summary=original,
        seeds={k: summary(v) for k, v in entry.items()},
    )
    validated = [r for tag in sorted(audits) for r in audits[tag]]
    report = dict(
        spec=c.PLAN,
        program=digest(__file__),
        records=controls,
        frames=len(validated),
        checks=summarize_control(validated),
    )
    dst = a.original / "records/results.json"
    dst2 = a.control / "records/results.json"
    require(not dst.exists() and not dst2.exists(), "Archived")
    report["parent"] = save(dst, body)
    print(report["parent"], save(dst2, report))
    for m in original:
        print(m, {f: round(x["extrap"]["mean"], 3) for f, x in original[m].items()})
    print(
        "Comparison",
        {
            f: (r["before"]["absolute"], r["after"]["absolute"])
            for f, r in report["checks"]["fields"].items()
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("--trial", action="append", nargs=4, required=True)
    run(parser.parse_args())
