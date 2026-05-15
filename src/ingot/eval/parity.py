"""Equal-FLOPs parity protocol (SPEC §9.2).

Two runs are compared at matched cumulative FLOPs. The protocol is
**direction-agnostic**: whichever run is cheaper at the last shared eval row
is the candidate to extend, regardless of whether that's the variant or the
baseline. SPEC §9.2 v1.1 fixed the v1.0 bug that hard-coded "extend B0".

Usage by the trainer / launcher (sketch)::

    info = extend_to_match_flops("metrics_self.jsonl", "metrics_peer.jsonl")
    if info["extension_needed"]:
        cfg.train.max_steps += extra_steps_to_reach_target(info)
"""

from __future__ import annotations

import json
from pathlib import Path


def _read_jsonl(path: Path) -> list[dict]:
    """Read a metrics.jsonl file into a list of dicts (one row per line)."""
    rows: list[dict] = []
    with Path(path).open("r") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def find_match_step(peer_metrics: list[dict], target_flops: float) -> int | None:
    """Return the earliest step at which cumulative ``flops`` >= ``target_flops``.

    Walks ``peer_metrics`` (a list of metrics.jsonl rows) in order and returns
    the ``step`` of the first row whose ``flops`` field meets the target.

    Args:
        peer_metrics: Rows from a peer run's ``metrics.jsonl``. Each row must
            have ``step`` and ``flops`` keys (SPEC §7.3 / §8.3).
        target_flops: Cumulative FLOP target.

    Returns:
        The step index, or ``None`` if the run never reached ``target_flops``
        in its logged rows.
    """
    for row in peer_metrics:
        if row.get("flops", 0) >= target_flops:
            return int(row["step"])
    return None


def extend_to_match_flops(
    my_metrics_path: Path | str,
    peer_metrics_path: Path | str,
) -> dict:
    """Direction-agnostic equal-FLOPs comparison (SPEC §9.2).

    Reads two metrics.jsonl files, takes the cumulative FLOPs at the LAST
    recorded eval row of each, and identifies the cheaper run. The cheaper
    run is the candidate to extend so its cumulative FLOPs catch up to the
    denser run.

    Args:
        my_metrics_path: Path to the local run's ``metrics.jsonl``.
        peer_metrics_path: Path to the peer run's ``metrics.jsonl``.

    Returns:
        A dict with keys::

            cheaper:                "self" | "peer"
            self_total_flops:       float (last-row cum flops on self)
            peer_total_flops:       float (last-row cum flops on peer)
            match_step_in_cheaper:  int | None  (earliest step where cheaper
                                                run reaches the dense total)
            extension_needed:       bool  (True iff cheaper run hasn't yet
                                           reached the dense total in its
                                           logged rows)

        Ties are resolved as ``cheaper="self"`` with
        ``match_step_in_cheaper = self.last_step`` and
        ``extension_needed=False``.

    Raises:
        ValueError: if either metrics file is empty.
    """
    my = _read_jsonl(Path(my_metrics_path))
    peer = _read_jsonl(Path(peer_metrics_path))
    if not my or not peer:
        raise ValueError("both metrics files must have at least one row")

    self_total = float(my[-1].get("flops", 0))
    peer_total = float(peer[-1].get("flops", 0))

    if self_total < peer_total:
        cheaper = "self"
        match_step = find_match_step(my, peer_total)
    elif peer_total < self_total:
        cheaper = "peer"
        match_step = find_match_step(peer, self_total)
    else:
        # Tie: nothing to extend; pick "self" arbitrarily.
        cheaper = "self"
        match_step = int(my[-1]["step"])

    return {
        "cheaper": cheaper,
        "self_total_flops": self_total,
        "peer_total_flops": peer_total,
        "match_step_in_cheaper": match_step,
        "extension_needed": match_step is None,
    }
