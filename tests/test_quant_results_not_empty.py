"""An empty quantization run must not be saved, and the dashboard skips empty or damaged files."""
import importlib.util
import os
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


@pytest.fixture(scope="module")
def quant():
    saved = sys.modules.get("llama_cpp")
    stub = types.ModuleType("llama_cpp")
    stub.Llama = MagicMock()
    module = load("quantization_compare", "benchmarks/quantization_compare.py", {"llama_cpp": stub})
    yield module
    if saved is None:
        sys.modules.pop("llama_cpp", None)
    else:
        sys.modules["llama_cpp"] = saved


ins = load("dashboard_insights_latest", "dashboard/insights.py")


def touch(path, text, mtime):
    path.write_text(text)
    os.utime(path, (mtime, mtime))
    return path


# -- quantization_compare.save_results ------------------------------------------------

def test_empty_results_write_no_file(quant, tmp_path):
    assert quant.save_results([], tmp_path / "results") is None
    assert not list(tmp_path.rglob("*.json"))


def test_real_results_are_written_and_round_trip(quant, tmp_path):
    import json
    rows = [{"variant": "Q4_K_M", "file_size_mb": 1800.0, "p50_latency_ms": 5000.0,
             "mean_latency_ms": 5100.0, "tokens_per_sec": 12.5, "outputs": []}]
    out = quant.save_results(rows, tmp_path / "results")
    assert out.name.startswith("quant_compare_") and out.suffix == ".json"
    assert json.loads(out.read_text()) == rows


def test_script_exits_non_zero_when_no_models_exist(quant, tmp_path, monkeypatch):
    # run the real __main__ block with an empty models dir and check nothing is saved
    import runpy
    models = tmp_path / "models"
    models.mkdir()
    (tmp_path / "benchmarks" / "results").mkdir(parents=True)
    monkeypatch.setattr(quant, "MODELS_DIR", models)
    src = (ROOT / "benchmarks" / "quantization_compare.py").read_text()
    ns = dict(vars(quant))
    ns["__name__"] = "__main__"
    ns["__file__"] = str(tmp_path / "benchmarks" / "quantization_compare.py")
    with pytest.raises(SystemExit) as exc:
        exec(compile(src, ns["__file__"], "exec"), ns)
    assert exc.value.code == 1
    assert not list(tmp_path.rglob("quant_compare_*.json"))


# -- dashboard.insights.latest_usable ---------------------------------------------------

def test_newest_usable_file_wins(tmp_path):
    touch(tmp_path / "a.json", '[{"variant": "old"}]', 100)
    touch(tmp_path / "b.json", '[{"variant": "new"}]', 200)
    assert ins.latest_usable(list(tmp_path.glob("*.json"))) == [{"variant": "new"}]


def test_empty_newest_file_does_not_hide_the_real_results(tmp_path):
    touch(tmp_path / "real.json", '[{"variant": "Q4_K_M"}]', 100)
    touch(tmp_path / "empty.json", "[]", 200)
    assert ins.latest_usable(list(tmp_path.glob("*.json"))) == [{"variant": "Q4_K_M"}]


def test_damaged_newest_file_is_skipped_instead_of_crashing(tmp_path):
    touch(tmp_path / "real.json", '{"p50_ms": 1}', 100)
    touch(tmp_path / "half_written.json", '{"p50_ms": ', 200)
    assert ins.latest_usable(list(tmp_path.glob("*.json"))) == {"p50_ms": 1}


def test_nothing_usable_returns_none(tmp_path):
    touch(tmp_path / "e.json", "[]", 100)
    touch(tmp_path / "bad.json", "not json", 200)
    assert ins.latest_usable(list(tmp_path.glob("*.json"))) is None
    assert ins.latest_usable([]) is None


def test_file_removed_between_glob_and_read_is_skipped(tmp_path):
    good = touch(tmp_path / "good.json", '[1]', 100)
    gone = tmp_path / "gone.json"
    assert ins.latest_usable([gone, good]) == [1]
