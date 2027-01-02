"""Conclusions shown on the dashboard, computed from the saved benchmark JSON.

The page promises that every number comes from benchmarks/results/. These used to be fixed
sentences ("reduced p50 latency 27%", "PLD was slower on every prompt type", "not the smallest
one") that stayed the same whatever the files said, so a re-run with different results would
have been described wrongly. Kept free of streamlit/pandas so it can be unit tested.
"""


def _num(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def pct_change(old, new):
    """Percent change from old to new, or None when it cannot be computed (missing or zero old)."""
    old, new = _num(old), _num(new)
    if old is None or new is None or old == 0:
        return None
    return (new - old) / old * 100


def _describe(label, change, lower_is_better):
    if abs(change) < 0.5:
        return f"{label} unchanged"
    better = change < 0 if lower_is_better else change > 0
    return f"{label} {change:+.0f}% ({'better' if better else 'worse'})"


def latest_usable(files):
    """Parsed JSON of the newest file that holds data, or None.

    `files` are paths, any order. Newest is by modification time. A file that cannot be parsed,
    or that holds nothing ([] / {} / null), is skipped so the next newest one is used.
    """
    import json

    def mtime(p):
        try:
            return p.stat().st_mtime
        except OSError:
            return 0

    for path in sorted(files, key=mtime, reverse=True):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if data:
            return data
    return None


def batching_note(lock_report: dict, batch_report: dict) -> str:
    """How the batching scheduler compares with the naive lock, from the two saved reports."""
    parts = []
    for label, key, lower_is_better in (
        ("p50 latency", "p50_ms", True),
        ("throughput", "throughput_req_per_sec", False),
        ("p99 latency", "p99_ms", True),
    ):
        change = pct_change(lock_report.get(key), batch_report.get(key))
        if change is not None:
            parts.append(_describe(label, change, lower_is_better))
    if not parts:
        return "The saved reports have no comparable metrics."
    return "Batching scheduler vs. naive lock under concurrent load: " + ", ".join(parts) + "."


def fastest_variant_note(rows: list) -> str:
    """Which quantization variant was fastest, and whether that was also the smallest."""
    timed = [r for r in rows if _num(r.get("p50_latency_ms")) is not None]
    if not timed:
        return "No timed variants in the saved results."
    fastest = min(timed, key=lambda r: r["p50_latency_ms"])
    sized = [r for r in rows if _num(r.get("file_size_mb")) is not None]
    smallest = min(sized, key=lambda r: r["file_size_mb"]) if sized else None
    if smallest is None or len(timed) == 1:
        return f"**{fastest['variant']}** was the fastest variant on this hardware."
    if smallest["variant"] == fastest["variant"]:
        return f"**{fastest['variant']}** was both the fastest and the smallest variant on this hardware."
    return (
        f"**{fastest['variant']}** was the fastest variant on this hardware, not the smallest "
        f"(**{smallest['variant']}**). More aggressive quantization can add per-token CPU "
        f"dequantization overhead that outweighs the smaller memory footprint."
    )


def speedup(baseline_tps, pld_tps):
    """PLD tokens/sec divided by baseline tokens/sec, or None if the baseline is missing or 0."""
    baseline_tps, pld_tps = _num(baseline_tps), _num(pld_tps)
    if baseline_tps is None or pld_tps is None or baseline_tps <= 0:
        return None
    return pld_tps / baseline_tps


def pld_rows(baseline: dict, pld: dict) -> list:
    rows = []
    for label in baseline:
        if label not in pld:
            continue
        b = baseline[label].get("tokens_per_sec")
        p = pld[label].get("tokens_per_sec")
        s = speedup(b, p)
        rows.append({
            "Prompt type": label.replace("_", " ").title(),
            "Baseline (tok/s)": b,
            "PLD (tok/s)": p,
            "Speedup": None if s is None else round(s, 2),
        })
    return rows


def pld_note(rows: list):
    """(level, text) summarising prompt lookup decoding; level is 'negative', 'positive', 'mixed' or 'none'."""
    speedups = [(r["Prompt type"], r["Speedup"]) for r in rows if r.get("Speedup") is not None]
    if not speedups:
        return "none", "No prompt type has a usable baseline to compare against."
    values = [s for _, s in speedups]
    low, high = min(values), max(values)
    span = f"{low:.2f}x" if f"{low:.2f}" == f"{high:.2f}" else f"{low:.2f}x to {high:.2f}x"
    n = len(speedups)
    scope = "the 1 prompt type" if n == 1 else f"all {n} prompt types"
    slower = [name for name, s in speedups if s < 1]
    if len(slower) == n:
        return "negative", (
            f"PLD was slower than baseline on {scope} tested ({span}). Any savings from "
            f"speculative proposals were outweighed by the n-gram search and verification overhead on "
            f"this CPU setup, so its benefit is hardware- and workload-dependent."
        )
    if not slower:
        return "positive", f"PLD was at least as fast as baseline on {scope} tested ({span})."
    return "mixed", (
        f"PLD was slower than baseline on {len(slower)} of {n} prompt types ({', '.join(slower)}) "
        f"and faster or equal on the rest ({span} overall)."
    )
