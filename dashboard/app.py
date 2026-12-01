"""
dashboard/app.py
Reads the actual saved benchmark JSON files from benchmarks/results/ and
renders them as charts. No live computation, no fabricated numbers — this
is a visualization layer over real results you already generated.

Usage:
    streamlit run dashboard/app.py
"""

import json
import sys
from pathlib import Path

import streamlit as st
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from insights import batching_note, fastest_variant_note, pld_note, pld_rows

RESULTS_DIR = Path(__file__).parent.parent / "benchmarks" / "results"

st.set_page_config(page_title="Local Inference Engine — Benchmarks", layout="wide")
st.title("Local LLM Inference Optimization Engine")
st.caption(
    "Qwen2.5-3B-Instruct, GGUF, served via llama.cpp — all benchmarks run "
    "on CPU (Windows, RTX 2050 4GB VRAM, no GPU offload). "
    "No API keys, no external calls — fully local."
)


def load_latest(pattern: str):
    files = sorted(RESULTS_DIR.glob(pattern), key=lambda p: p.stat().st_mtime)
    if not files:
        return None
    return json.loads(files[-1].read_text())


# ---------------------------------------------------------------------------
# Concurrency: naive lock vs batching scheduler
# ---------------------------------------------------------------------------
st.header("Concurrency: naive lock vs. request batching")

c1_result = load_latest("loadtest_c1_*.json")
c5_files = sorted(RESULTS_DIR.glob("loadtest_c5_*.json"), key=lambda p: p.stat().st_mtime)

if c1_result and len(c5_files) >= 2:
    # NOTE: this assumes exactly two c5 result files exist, in the order
    # they were generated: the FIRST c5 run (naive lock, before batcher
    # was added) and the LAST c5 run (after the batching scheduler was
    # wired in). If you re-run benchmarks and end up with more than two
    # c5_*.json files, delete the older/irrelevant ones from
    # benchmarks/results/ so this picks the right two.
    lock_result = json.loads(c5_files[0].read_text())
    batch_result = json.loads(c5_files[-1].read_text())

    st.caption(
        f"Comparing: naive lock run from `{c5_files[0].name}` vs. "
        f"batching scheduler run from `{c5_files[-1].name}`. If these "
        f"labels look wrong, check file timestamps in `benchmarks/results/` — "
        f"the lock result should be the OLDER file, batcher result the NEWER one."
    )

    df = pd.DataFrame({
        "Config": ["Baseline (c=1)", "Naive lock (c=5)", "Batching scheduler (c=5)"],
        "p50 latency (s)": [
            c1_result["report"]["p50_ms"] / 1000,
            lock_result["report"]["p50_ms"] / 1000,
            batch_result["report"]["p50_ms"] / 1000,
        ],
        "Throughput (req/s)": [
            c1_result["report"]["throughput_req_per_sec"],
            lock_result["report"]["throughput_req_per_sec"],
            batch_result["report"]["throughput_req_per_sec"],
        ],
    })

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("p50 Latency")
        st.bar_chart(df.set_index("Config")["p50 latency (s)"])
    with col2:
        st.subheader("Throughput")
        st.bar_chart(df.set_index("Config")["Throughput (req/s)"])

    st.dataframe(df, use_container_width=True, hide_index=True)
    st.info(batching_note(lock_result["report"], batch_result["report"]))
else:
    st.warning("Run `run_load_test.py` at concurrency=1 and concurrency=5 (twice — "
               "once with the lock, once with the batcher) to populate this section.")

st.divider()

# ---------------------------------------------------------------------------
# Quantization comparison
# ---------------------------------------------------------------------------
st.header("Quantization: Q3_K_M vs Q4_K_M vs Q8_0")

quant_result = load_latest("quant_compare_*.json")
if quant_result:
    df = pd.DataFrame(quant_result)[["variant", "file_size_mb", "p50_latency_ms", "tokens_per_sec"]]
    df["p50_latency_s"] = df["p50_latency_ms"] / 1000
    df = df.rename(columns={
        "variant": "Variant",
        "file_size_mb": "Size (MB)",
        "p50_latency_s": "p50 latency (s)",
        "tokens_per_sec": "Tokens/sec",
    })

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Latency by quantization")
        st.bar_chart(df.set_index("Variant")["p50 latency (s)"])
    with col2:
        st.subheader("Throughput by quantization")
        st.bar_chart(df.set_index("Variant")["Tokens/sec"])

    st.dataframe(
        df[["Variant", "Size (MB)", "p50 latency (s)", "Tokens/sec"]],
        use_container_width=True, hide_index=True,
    )

    st.info(fastest_variant_note(quant_result))
else:
    st.warning("Run `quantization_compare.py` to populate this section.")

st.divider()

# ---------------------------------------------------------------------------
# Speculative decoding (prompt lookup decoding)
# ---------------------------------------------------------------------------
st.header("Speculative decoding: prompt lookup decoding (PLD)")

spec_result = load_latest("speculative_compare_*.json")
if spec_result:
    baseline = spec_result["baseline"]
    pld = spec_result["pld"]

    rows = pld_rows(baseline, pld)  # Speedup is None where the baseline has no usable tokens/sec
    df = pd.DataFrame(rows)

    st.bar_chart(df.set_index("Prompt type")[["Baseline (tok/s)", "PLD (tok/s)"]])
    st.dataframe(df, use_container_width=True, hide_index=True)

    level, text = pld_note(rows)
    (st.warning if level in ("negative", "none") else st.info)(text)
else:
    st.warning("Run `speculative_compare.py` to populate this section.")

st.divider()
st.caption(
    "All numbers on this page are read directly from JSON files in "
    "`benchmarks/results/` — nothing here is computed live or fabricated. "
    "Re-run any benchmark script to refresh a section."
)