"""Keep the authenticated training tensors on the host, with bounded CUDA copies."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor

import torch


class HostBatches:
    """Use the unchanged graph packer. Only complete graph batches cross the device boundary."""

    def __init__(self, host, device):
        self.device = torch.device(device)
        if torch.device(host.device).type != "cpu" or self.device.type not in ("cuda", "cpu"):
            raise ValueError("Expected a CPU source and CPU or CUDA target")
        self.host = host
        self.data = host.data
        self.sizes = host.sizes
        self.train = host.train
        self.held = host.held
        self.sentinel = host.sentinel

    def indices(self, ids, size):
        return self.host.indices(ids, size)

    def sample(self, i):
        return self.host.sample(i)

    def layout(self, batch):
        return batch

    def prepare(self, row, caps):
        row = torch.as_tensor(row, dtype=torch.long, device="cpu")
        if (
            row.ndim != 1
            or not len(row)
            or row.min() < 0
            or row.max() > self.sentinel
            or len(caps) != 2
            or min(caps) <= 0
        ):
            raise ValueError("Invalid batch or capacity")
        real = row[row != self.sentinel]
        if (
            len(real) == 0
            or not torch.equal(row[: len(real)], real)
            or (self.sizes[real.numpy()].sum(0) >= caps).any()
        ):
            raise ValueError("Invalid sentinel or graph capacity")
        batch = self.layout(self.host.batch(row, caps))
        if self.device.type == "cpu":
            return batch
        return {k: v.pin_memory() if torch.is_tensor(v) else v for k, v in batch.items()}

    def send(self, host):
        return {
            k: v.to(self.device, non_blocking=True) if torch.is_tensor(v) else v
            for k, v in host.items()
        }

    def batch(self, row, caps):
        """Serial API compatible with fit.Run, including validation and restart."""
        return self.send(self.prepare(row, caps))

    def stream(self, slots, caps, *, start=0, stop=None):
        """Yield the exact selected rows, with at most two training steps in flight."""
        finish = len(slots) if stop is None else stop
        if not 0 <= start <= finish <= len(slots):
            raise ValueError("Invalid step interval")
        if start == finish:
            return
        if isinstance(slots, torch.Tensor) and slots.device.type != "cpu":
            raise ValueError("Keep batch indices on the CPU when prefetching")
        target = self.device
        copy = torch.cuda.Stream(device=target) if target.type == "cuda" else None
        current = torch.cuda.current_stream(target) if copy is not None else None
        events = deque()
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(self.prepare, slots[start], caps)
            try:
                for j in range(start, finish):
                    host = future.result()
                    if j + 1 < finish:
                        future = pool.submit(self.prepare, slots[j + 1], caps)
                    if copy is None:
                        yield j, host
                        continue
                    if len(events) >= 2:
                        events.popleft().synchronize()
                    with torch.cuda.stream(copy):
                        data = self.send(host)
                    current.wait_stream(copy)
                    for value in data.values():
                        if torch.is_tensor(value):
                            value.record_stream(current)
                    yield j, data
                    events.append(current.record_event())
            finally:
                if copy is not None:
                    copy.synchronize()
