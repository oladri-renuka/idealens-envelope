"""Progress lines for long jobs: stage headers, then count / percent / elapsed / ETA, flushed so Slurm logs show them live."""
from __future__ import annotations

import sys
import time


def _hms(seconds: float) -> str:
    s = int(max(0, seconds))
    return f"{s // 3600:d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def stage(k: int, n: int, title: str) -> None:
    print(f"== [{k}/{n}] {title}", flush=True)


class Progress:
    """Call .tick(done) as work completes; a line is printed at most every `every` seconds and at the end."""

    def __init__(self, total: int, label: str, every: float = 30.0, stream=sys.stdout):
        self.total, self.label, self.every, self.stream = max(0, total), label, every, stream
        self.t0 = self.last = time.time()
        self.done = 0
        self._print()

    def _print(self) -> None:
        el = time.time() - self.t0
        pct = 100.0 * self.done / self.total if self.total else 100.0
        eta = el / self.done * (self.total - self.done) if self.done else float("nan")
        eta_s = _hms(eta) if eta == eta else "?"
        print(f"   {self.label}: {self.done}/{self.total} ({pct:5.1f}%)  elapsed {_hms(el)}  ETA {eta_s}",
              file=self.stream, flush=True)

    def tick(self, done: int) -> None:
        self.done = done
        now = time.time()
        if now - self.last >= self.every or done >= self.total:
            self.last = now
            self._print()
