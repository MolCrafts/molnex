"""Read only the prespecified joint iteration from the live atomic restart file."""

import time

import torch

from bonded_profiles import fit, joint, scan_design
from field_response.common import digest, read, require, save

EPOCH = 96


def capture(a):
    run = a.root / "primary"
    stamp = digest(run / "verified.json")
    proof = read(run / "verified.json", stamp)
    cfg = proof["signature"]["setup"]["config"]
    require(
        proof["passed"] and proof["signature"] == joint.signature(a, fit.Recipe(**cfg)), "Preflight"
    )
    target = a.base / "late.pt"
    require(not target.exists(), "Already captured")
    while True:
        if (run / "result.json").exists():
            raise ValueError("Missed iteration")
        if (run / "restart.pt").exists():
            state = torch.load(run / "restart.pt", map_location="cpu", weights_only=True)
            require(state["stamp"] == stamp, "Unexpected training run")
            epoch = state["state"]["iteration"]
            require(epoch <= EPOCH, "Late capture")
            if epoch == EPOCH:
                h = fit.atomic(
                    target, dict(network=state["network"], config=cfg, iteration=epoch, stamp=stamp)
                )
                print(
                    save(
                        a.root / "records/endpoint.json",
                        dict(
                            iteration=epoch,
                            model=h,
                            stamp=stamp,
                            protocol=digest(a.root / "evidence/mixture.md"),
                        ),
                    )
                )
                return
        time.sleep(3)


if __name__ == "__main__":
    capture(scan_design.arguments(__doc__).parse_args())
