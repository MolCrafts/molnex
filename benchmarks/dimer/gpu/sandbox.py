"""One labelled single-GPU Lavas sandbox: ``up`` / ``run`` / ``down`` / ``status``.

Run with the Lavas tool interpreter (``/root/.local/share/uv/tools/lavas/bin/python``).
The sandbox mounts the personal volume, so the code, the ``.venv-cu128``
environment and the run directory are shared with the devbox. Every sandbox
has a TTL; ``down`` deletes the sandbox and its template and verifies both.
"""

from __future__ import annotations

import argparse
import os
import json
import shlex
import sys
import time
import uuid
from pathlib import Path

from lavas import LavasClient
from lavas.models.agent_sandbox import (
    AgentSandboxSpec,
    PreemptionClass,
    Resources,
    SandboxTemplateSpec,
    StorageSpec,
    TemplateSpec,
)

STATE = Path(os.environ.get("DIMER_SANDBOX_STATE", Path(__file__).parent / "active.json"))  # a second sandbox uses its own state file
NS = "lijichen"
IMAGE = "harbor.will/personal-lijichen/devbox:cpu-20261224-wagent88"
LABELS = {"managed-by": "molnex-dimer", "project": "configurable-mlip"}
ROUTES = {
    "G5090-1T": "g5090-1t-base",
    "G5090": "g5090-base",
    "A100-80G-PLUS": "a100-base",
}
EXCLUDES = ["/mdata/RL", "/mdata/llm", "/mdata_posttrain", "/mdata_ec", "/WillRawData4"]


def up(a):
    if STATE.exists():
        sys.exit("active sandbox already recorded; run `down` first")
    name = "molnex-dimer-" + uuid.uuid4().hex[:10]
    with LavasClient() as c:
        hits = c.agent_sandbox.sandbox.list(namespace=NS, label_selector=LABELS)
        live = [s for s in hits.sandboxes or [] if s.state.value not in ("DELETED", "EXPIRED")]
        if live and "DIMER_SANDBOX_STATE" not in os.environ:  # a second one is deliberate: own state file
            sys.exit(f"live sandbox exists: {[s.id for s in live]}")
        t = c.agent_sandbox.template.create(
            SandboxTemplateSpec(
                name=name,
                namespace=NS,
                replicas=0,
                is_public=False,
                labels=LABELS,
                preemption_class=PreemptionClass.from_short("normal"),
                spec=TemplateSpec(
                    image=IMAGE,
                    resources=Resources(
                        cpu=a.cpu, memory=a.memory, gpu=1, machine_types=[a.machine],
                        user_group="reproduction", resource_group=ROUTES[a.machine],
                    ),
                    env={},
                    storage=StorageSpec(with_storage_types=["all-flash"], exclude_mount_paths=EXCLUDES),
                    port=0,
                    network_policy="default",
                ),
            ),
            retry=False,
        )
        STATE.write_text(json.dumps({"template": name, "template_id": t.id, "created": time.time(), "ttl": a.ttl}))
        s = c.agent_sandbox.sandbox.create(
            AgentSandboxSpec(namespace=NS, template_ref=name, labels=LABELS, ttl_seconds=a.ttl),
            wait_for_ready=False, retry=False,
        )
        rec = json.loads(STATE.read_text()) | {"id": s.id}
        STATE.write_text(json.dumps(rec))
        for _ in range(180):
            cur = c.agent_sandbox.sandbox.list(id=s.id, namespace=NS).sandboxes[0]
            if cur.state.value == "RUNNING":
                break
            if cur.state.value in ("FAILED", "DELETED", "EXPIRED"):
                sys.exit("sandbox state " + cur.state.value)
            time.sleep(5)
        print(json.dumps(rec | {"state": cur.state.value}))


def run(a):
    rec = json.loads(STATE.read_text())
    with LavasClient() as c:
        h = c.agent_sandbox.sandbox.connect(rec["id"], namespace=NS, timeout_seconds=90)
        res = h.commands.run(shlex.join(["bash", "-c", a.command]), timeout=a.timeout)
        sys.stdout.write(res.stdout or "")
        sys.stderr.write(res.stderr or "")
        if res.runtime_error is not None:
            sys.exit(f"runtime error: {res.runtime_error}")
        sys.exit(res.exit_code)


def status(a):
    with LavasClient() as c:
        hits = c.agent_sandbox.sandbox.list(namespace=NS, label_selector=LABELS)
        for s in hits.sandboxes or []:
            if s.state.value not in ("DELETED", "EXPIRED"):
                print(s.id, s.state.value, s.template_ref, s.create_time, s.shutdown_time)
        for t in c.agent_sandbox.template.list(namespace=NS, label_selector=LABELS).templates or []:
            print("template", t.name, t.id)
    print("recorded:", STATE.read_text() if STATE.exists() else None)


def down(a):
    rec = json.loads(STATE.read_text())
    with LavasClient() as c:
        api = c.agent_sandbox.sandbox
        if "id" in rec:
            cur = api.list(id=rec["id"], namespace=NS).sandboxes or []
            if cur and cur[0].state.value not in ("DELETED", "EXPIRED"):
                api.delete(rec["id"], namespace=NS, retry=False)
            for _ in range(60):
                cur = api.list(id=rec["id"], namespace=NS).sandboxes or []
                if not cur or cur[0].state.value in ("DELETED", "EXPIRED"):
                    break
                time.sleep(2)
            else:
                sys.exit("sandbox not released")
        c.agent_sandbox.template.delete(id=rec["template_id"], namespace=NS, retry=False)
        for _ in range(40):
            if not c.agent_sandbox.template.list(namespace=NS, name=rec["template"]).templates:
                break
            time.sleep(2)
        else:
            sys.exit("template not removed")
    minutes = (time.time() - rec["created"]) / 60
    with Path(__file__).with_name("ledger.jsonl").open("a") as f:
        f.write(json.dumps(rec | {"released": time.time(), "gpu_minutes": round(minutes, 2)}) + "\n")
    STATE.unlink()
    print(f"released after {minutes:.1f} min")


p = argparse.ArgumentParser()
sub = p.add_subparsers(dest="cmd", required=True)
q = sub.add_parser("up")
q.add_argument("--machine", default="G5090-1T", choices=list(ROUTES))
q.add_argument("--ttl", type=int, default=1800)
q.add_argument("--cpu", type=int, default=8)
q.add_argument("--memory", type=int, default=48)
q = sub.add_parser("run")
q.add_argument("command")
q.add_argument("--timeout", type=int, default=120)
sub.add_parser("status")
sub.add_parser("down")
a = p.parse_args()
{"up": up, "run": run, "status": status, "down": down}[a.cmd](a)
