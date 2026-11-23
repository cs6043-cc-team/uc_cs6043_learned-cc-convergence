"""Real-network capacity traces.

Mahimahi format (Netravali et al., USENIX ATC 2015; the LTE traces were
recorded for Sprout, Winstein et al., NSDI 2013): one integer per line, the
millisecond at which the link could deliver one 1,500-byte packet.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def load_mahimahi(
    path: str,
    bin_s: float = 0.2,
    seconds: Optional[float] = None,
    scale_to_mean: Optional[float] = None,
) -> tuple[float, list[float]]:
    """Return ``(bin_s, [pkt/s per bin])``, optionally rescaled to a given mean."""
    ms = np.loadtxt(path, dtype=np.int64)
    n = int(np.ceil((ms[-1] + 1) / (bin_s * 1000)))
    counts = np.bincount((ms // int(bin_s * 1000)).astype(int), minlength=n)[:n]
    bw = counts / bin_s
    if seconds:
        bw = bw[: int(seconds / bin_s)]
    if scale_to_mean:
        bw = bw * (scale_to_mean / bw.mean())
    return bin_s, [float(x) for x in bw]
