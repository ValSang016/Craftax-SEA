"""Hindsight labels for the abstraction probe.

Conventions (row ``t`` = state ``s_t`` and transition ``s_t -> s_{t+1}``):

* An event at row ``u`` happened on the transition out of ``s_u``.
* Event-segment target for ``s_t``:
    - next event step ``u = min{u >= t : events[u].any()}``
    - ``y(t)``   = the achievement(s) at ``u``; ``tau(t) = u - t + 1``
    - if no event before the episode ends by death at row ``T-1``:
      ``y = death``, ``tau = T - t``  (an event on the death step wins)
    - if ``tau > cap``: ``y = none`` and tau is censored
    - if the episode ends by timeout before an event / death and before
      ``cap`` steps were observed: the row is censored (no y, no tau)
    - several achievements at ``u``: ``y`` is a uniform soft target over them
* ``g_prev(t)``: achievement multi-hot of the latest event row ``u < t``, or
  "start" if none (23-dim: 22 achievements + start).
* Fixed window ``H``: ``y_j^H(t)`` = event j within rows ``t..t+H-1``;
  ``tau_j^H`` = first such offset + 1; ``d^H(t)`` = death within the window.
  Censored when the episode ends by timeout before ``t+H`` (a death inside
  the window makes the row fully observed).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from craftax.abstraction_probe.config import (
    DEATH_CLASS,
    NONE_CLASS,
    NUM_ACHIEVEMENTS,
    NUM_SEGMENT_CLASSES,
    SEGMENT_CLASS_NAMES,
    LabelConfig,
)


def segment_labels(events: np.ndarray, died: bool, cap: int):
    """Event-segment labels for one episode.

    Args:
      events: [T, 22] bool, achievement events of each transition.
      died: whether the episode ended by death on its last transition.
      cap: maximum horizon.

    Returns dict with
      y        [T, 24] float32 soft target (zeros where censored)
      y_valid  [T] bool
      tau      [T] int32 (steps to next event/death; 0 if unknown)
      tau_valid[T] bool
      g_prev   [T, 23] bool (22 achievements + start)
      raw_tau  [T] int32 uncapped steps to next event/death (-1 if timeout)
    """

    events = np.asarray(events, dtype=bool)
    T = events.shape[0]
    has_event = events.any(-1)

    # next_u[t]: first row u >= t with an event, else T (none).
    next_u = np.full(T, T, dtype=np.int64)
    nxt = T
    for t in range(T - 1, -1, -1):
        if has_event[t]:
            nxt = t
        next_u[t] = nxt

    t_idx = np.arange(T)
    y = np.zeros((T, NUM_SEGMENT_CLASSES), np.float32)
    y_valid = np.zeros(T, bool)
    tau = np.zeros(T, np.int32)
    tau_valid = np.zeros(T, bool)
    raw_tau = np.full(T, -1, np.int32)

    found = next_u < T
    raw_tau[found] = (next_u[found] - t_idx[found] + 1).astype(np.int32)
    if died:
        raw_tau[~found] = (T - t_idx[~found]).astype(np.int32)
    known = raw_tau >= 0

    within = known & (raw_tau <= cap)
    # Event or death within cap.
    ev_rows = within & found
    counts = events[next_u[ev_rows]].sum(-1, keepdims=True)
    y[ev_rows, :NUM_ACHIEVEMENTS] = events[next_u[ev_rows]] / counts
    death_rows = within & ~found
    y[death_rows, DEATH_CLASS] = 1.0
    tau[within] = raw_tau[within]
    tau_valid[within] = True
    # Nothing within cap but cap steps were observed -> none.
    observed = T - t_idx  # rows t..T-1 observed
    none_rows = ~within & (observed >= cap)
    y[none_rows, NONE_CLASS] = 1.0
    y_valid = within | none_rows

    g_prev = np.zeros((T, NUM_ACHIEVEMENTS + 1), bool)
    last = None
    for t in range(T):
        if last is None:
            g_prev[t, NUM_ACHIEVEMENTS] = True
        else:
            g_prev[t, :NUM_ACHIEVEMENTS] = events[last]
        if has_event[t]:
            last = t

    return dict(y=y, y_valid=y_valid, tau=tau, tau_valid=tau_valid,
                g_prev=g_prev, raw_tau=raw_tau)


def window_labels(events: np.ndarray, died: bool, window: int):
    """Fixed-window multi-label targets for one episode."""

    events = np.asarray(events, dtype=bool)
    T = events.shape[0]
    t_idx = np.arange(T)
    # first_j[t] = first row u >= t with event j (T if none).
    first = np.full((T + 1, NUM_ACHIEVEMENTS), T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        first[t] = np.where(events[t], t, first[t + 1])
    first = first[:T]
    offset = first - t_idx[:, None] + 1  # steps until first occurrence
    y = (first < T) & (offset <= window)
    tau = np.where(y, offset, 0).astype(np.int32)
    death = np.zeros(T, bool)
    if died:
        death = (T - t_idx) <= window
    valid = ((T - t_idx) >= window) | died
    return dict(y=y, tau=tau, death=death, valid=valid)


def segment_lengths(events: np.ndarray, died: bool):
    """Lengths of event-delimited segments of one episode.

    A segment runs from the state after an event (or episode start) up to
    and including the next event row.  Returns (lengths, kind) with kind 0 =
    ends in event, 1 = ends in death, 2 = ends in timeout (right-censored).
    """

    rows = np.flatnonzero(np.asarray(events).any(-1))
    T = len(events)
    starts = np.concatenate([[0], rows + 1])
    ends = np.concatenate([rows + 1, [T]])
    lengths = ends - starts
    kind = np.zeros(len(lengths), np.int8)
    kind[-1] = 1 if died else 2
    keep = lengths > 0
    return lengths[keep], kind[keep]


def iter_episodes(data):
    offsets = data["episode_offsets"]
    for i in range(len(offsets) - 1):
        yield i, slice(offsets[i], offsets[i + 1])


def label_dataset(data_dir: str, config: LabelConfig, write: bool = True):
    """Compute labels for every shard and summarise segment lengths."""

    data_dir = Path(data_dir)
    all_lengths, all_kinds, all_raw_tau = [], [], []
    class_counts = np.zeros(NUM_SEGMENT_CLASSES)
    n_rows = n_seg_valid = n_tau_valid = n_win_valid = n_multi = 0
    for shard in sorted(data_dir.glob("shard_*.npz")):
        data = np.load(shard)
        events, death = data["events"], data["death"]
        out = {k: [] for k in (
            "seg_y", "seg_y_valid", "seg_tau", "seg_tau_valid", "g_prev",
            "win_y", "win_tau", "win_death", "win_valid")}
        for _, sl in iter_episodes(data):
            ev = events[sl]
            died = bool(death[sl][-1])
            seg = segment_labels(ev, died, config.cap)
            win = window_labels(ev, died, config.window)
            lengths, kinds = segment_lengths(ev, died)
            all_lengths.append(lengths)
            all_kinds.append(kinds)
            all_raw_tau.append(seg["raw_tau"])
            class_counts += seg["y"].sum(0)
            n_multi += int((ev.sum(-1) > 1).sum())
            for k, v in (("seg_y", seg["y"]), ("seg_y_valid", seg["y_valid"]),
                         ("seg_tau", seg["tau"]), ("seg_tau_valid", seg["tau_valid"]),
                         ("g_prev", seg["g_prev"]), ("win_y", win["y"]),
                         ("win_tau", win["tau"]), ("win_death", win["death"]),
                         ("win_valid", win["valid"])):
                out[k].append(v)
        out = {k: np.concatenate(v) for k, v in out.items()}
        n_rows += len(events)
        n_seg_valid += int(out["seg_y_valid"].sum())
        n_tau_valid += int(out["seg_tau_valid"].sum())
        n_win_valid += int(out["win_valid"].sum())
        if write:
            out["seg_y"] = out["seg_y"].astype(np.float16)
            out["win_tau"] = out["win_tau"].astype(np.int16)
            np.savez(shard.with_name(shard.stem + f"_labels_cap{config.cap}_H{config.window}.npz"), **out)

    lengths = np.concatenate(all_lengths)
    kinds = np.concatenate(all_kinds)
    raw_tau = np.concatenate(all_raw_tau)

    def pct(x):
        if len(x) == 0:
            return {}
        return {f"p{q}": float(np.percentile(x, q)) for q in (50, 75, 90, 95, 99)} | {
            "mean": float(x.mean()), "max": int(x.max()), "n": int(len(x))}

    observed = lengths[kinds < 2]
    summary = {
        "cap": config.cap,
        "window": config.window,
        "rows": n_rows,
        "multi_event_rows": n_multi,
        "segments": {
            "all_ending_in_event_or_death": pct(observed),
            "ending_in_event": pct(lengths[kinds == 0]),
            "ending_in_death": pct(lengths[kinds == 1]),
            "censored_by_timeout": int((kinds == 2).sum()),
        },
        # Per-state steps to next event/death (state-weighted view).
        "state_steps_to_next": pct(raw_tau[raw_tau >= 0]),
        "frac_segments_le_cap": float((observed <= config.cap).mean()) if len(observed) else None,
        "frac_states_tau_le_cap": float(((raw_tau >= 0) & (raw_tau <= config.cap)).mean()),
        "seg_y_valid_frac": n_seg_valid / max(1, n_rows),
        "seg_tau_valid_frac": n_tau_valid / max(1, n_rows),
        "win_valid_frac": n_win_valid / max(1, n_rows),
        "segment_class_freq": {
            name: float(c / max(1, class_counts.sum()))
            for name, c in zip(SEGMENT_CLASS_NAMES, class_counts)
        },
        "histogram": {
            "bin_edges": [1, 2, 3, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500, 1000, 10001],
            "counts": np.histogram(
                observed, [1, 2, 3, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500, 1000, 10001]
            )[0].tolist(),
        },
    }
    if write:
        (data_dir / f"label_summary_cap{config.cap}_H{config.window}.json").write_text(
            json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir")
    parser.add_argument("--cap", type=int, default=LabelConfig.cap)
    parser.add_argument("--window", type=int, default=LabelConfig.window)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    summary = label_dataset(
        args.data_dir, LabelConfig(cap=args.cap, window=args.window),
        write=not args.no_write)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
