"""Dashboard conclusions come from the data, and the speculative benchmark's tokens/sec is per run."""
import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name, rel, extra_modules=None):
    for mod_name, mod in (extra_modules or {}).items():
        sys.modules[mod_name] = mod
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ins = load("dashboard_insights", "dashboard/insights.py")


# ── batching ─────────────────────────────────────────────────────────────────────

def report(p50, tput, p99):
    return {"p50_ms": p50, "throughput_req_per_sec": tput, "p99_ms": p99}


def test_batching_note_reports_the_actual_changes():
    note = ins.batching_note(report(10000, 0.5, 20000), report(7300, 0.595, 21600))
    assert "p50 latency -27% (better)" in note
    assert "throughput +19% (better)" in note
    assert "p99 latency +8% (worse)" in note


def test_batching_note_does_not_claim_an_improvement_when_batching_is_worse():
    note = ins.batching_note(report(10000, 0.5, 20000), report(12000, 0.4, 25000))
    assert "p50 latency +20% (worse)" in note
    assert "throughput -20% (worse)" in note
    assert "better" not in note


def test_batching_note_says_unchanged_for_a_negligible_difference():
    note = ins.batching_note(report(10000, 0.5, 20000), report(10010, 0.5, 20000))
    assert "p50 latency unchanged" in note


def test_batching_note_skips_metrics_it_cannot_compare():
    note = ins.batching_note({"p50_ms": 0, "throughput_req_per_sec": None}, {"p50_ms": 5})
    assert note == "The saved reports have no comparable metrics."


def test_pct_change_handles_zero_and_missing():
    assert ins.pct_change(0, 5) is None
    assert ins.pct_change(None, 5) is None
    assert ins.pct_change(100, True) is None
    assert ins.pct_change(100, 150) == pytest.approx(50.0)


# ── quantization ─────────────────────────────────────────────────────────────────

ROWS = [
    {"variant": "Q3_K_M", "file_size_mb": 1644.3, "p50_latency_ms": 9294.4},
    {"variant": "Q4_K_M", "file_size_mb": 2007.4, "p50_latency_ms": 7708.8},
    {"variant": "Q8_0", "file_size_mb": 3448.6, "p50_latency_ms": 11647.9},
]


def test_fastest_variant_that_is_not_the_smallest_says_so():
    note = ins.fastest_variant_note(ROWS)
    assert "**Q4_K_M** was the fastest" in note and "not the smallest" in note and "**Q3_K_M**" in note


def test_fastest_variant_that_is_also_the_smallest_does_not_say_it_is_not():
    rows = [dict(r) for r in ROWS]
    rows[0]["p50_latency_ms"] = 5000.0
    note = ins.fastest_variant_note(rows)
    assert "both the fastest and the smallest" in note and "not the smallest" not in note


def test_fastest_variant_with_one_row_or_missing_sizes():
    assert "fastest variant" in ins.fastest_variant_note(ROWS[:1])
    assert "fastest variant" in ins.fastest_variant_note([{"variant": "A", "p50_latency_ms": 1.0}])
    assert ins.fastest_variant_note([]) == "No timed variants in the saved results."


# ── speculative decoding ─────────────────────────────────────────────────────────

def tps(b, p):
    return {"x": {"tokens_per_sec": b}}, {"x": {"tokens_per_sec": p}}


def test_speedup_is_none_for_a_zero_or_missing_baseline():
    assert ins.speedup(0, 5) is None
    assert ins.speedup(None, 5) is None
    assert ins.speedup(10, 5) == 0.5


def test_pld_rows_no_longer_divide_by_a_zero_baseline():
    baseline = {"a": {"tokens_per_sec": 0}, "b": {"tokens_per_sec": 10.0}}
    pld = {"a": {"tokens_per_sec": 5.0}, "b": {"tokens_per_sec": 8.0}}
    rows = ins.pld_rows(baseline, pld)
    assert [r["Speedup"] for r in rows] == [None, 0.8]


def test_pld_rows_skip_prompt_types_missing_from_one_side():
    rows = ins.pld_rows({"a": {"tokens_per_sec": 1.0}, "b": {"tokens_per_sec": 1.0}}, {"a": {"tokens_per_sec": 2.0}})
    assert [r["Prompt type"] for r in rows] == ["A"]


def test_pld_note_negative_when_slower_everywhere():
    rows = ins.pld_rows({"a": {"tokens_per_sec": 10}, "b": {"tokens_per_sec": 10}},
                        {"a": {"tokens_per_sec": 8}, "b": {"tokens_per_sec": 9}})
    level, text = ins.pld_note(rows)
    assert level == "negative" and "all 2 prompt types" in text and "0.80x to 0.90x" in text


def test_pld_note_positive_when_not_slower_anywhere():
    rows = ins.pld_rows({"a": {"tokens_per_sec": 10}}, {"a": {"tokens_per_sec": 15}})
    level, text = ins.pld_note(rows)
    assert level == "positive" and "slower" not in text.replace("at least as fast", "")


def test_pld_note_mixed_names_the_slower_prompt_types():
    rows = ins.pld_rows({"a": {"tokens_per_sec": 10}, "b": {"tokens_per_sec": 10}},
                        {"a": {"tokens_per_sec": 20}, "b": {"tokens_per_sec": 5}})
    level, text = ins.pld_note(rows)
    assert level == "mixed" and "1 of 2" in text and "B" in text


def test_pld_note_with_nothing_usable():
    level, _ = ins.pld_note(ins.pld_rows({"a": {"tokens_per_sec": 0}}, {"a": {"tokens_per_sec": 3}}))
    assert level == "none"


# ── speculative_compare.summarize_runs ───────────────────────────────────────────

@pytest.fixture(scope="module")
def spec():
    saved = {k: sys.modules.get(k) for k in ("llama_cpp", "llama_cpp.llama_speculative")}
    llama_cpp = types.ModuleType("llama_cpp")
    llama_cpp.Llama = MagicMock()
    speculative = types.ModuleType("llama_cpp.llama_speculative")
    speculative.LlamaPromptLookupDecoding = MagicMock()
    module = load("speculative_compare", "benchmarks/speculative_compare.py",
                  {"llama_cpp": llama_cpp, "llama_cpp.llama_speculative": speculative})
    yield module
    for k, v in saved.items():
        if v is None:
            sys.modules.pop(k, None)
        else:
            sys.modules[k] = v


def test_tokens_per_sec_uses_each_runs_own_token_count(spec):
    # the last run stopped early (40 tokens in 3 s). The old code reported 40 / median(9 s) = 4.44.
    out = spec.summarize_runs([9000, 12000, 3000], [128, 128, 40])
    assert out["p50_ms"] == 9000.0
    assert out["tokens_per_sec"] == pytest.approx(13.33, abs=0.01)
    assert out["tokens"] == 128


def test_tokens_per_sec_with_identical_runs_is_unchanged(spec):
    out = spec.summarize_runs([10000, 10000, 10000], [100, 100, 100])
    assert out["tokens_per_sec"] == 10.0 and out["tokens"] == 100


def test_zero_latency_runs_do_not_divide_by_zero(spec):
    assert spec.summarize_runs([0, 0, 0], [10, 10, 10])["tokens_per_sec"] is None
    assert spec.summarize_runs([0, 2000, 2000], [10, 10, 10])["tokens_per_sec"] == 5.0
