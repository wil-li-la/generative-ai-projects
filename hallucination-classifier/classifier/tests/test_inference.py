from pathlib import Path

from omegaconf import OmegaConf

import inference


def test_inference_prepares_test_cache_when_missing(tmp_path, monkeypatch):
    cfg = OmegaConf.create(
        {
            "run": {"seed": 1},
            "data": {"cache_dir": str(tmp_path / "cache")},
            "inference": {"prediction_out": str(tmp_path / "out.csv")},
        }
    )
    calls = {"prepare": 0, "predict": 0}

    monkeypatch.setattr(inference, "set_seed", lambda seed: None)
    monkeypatch.setattr(inference, "setup_logging", lambda *args, **kwargs: None)
    monkeypatch.setattr(inference, "load_for_inference", lambda cfg: ("model", "tok"))

    def fake_load_row_evidence(cfg, split):
        assert split == "test"
        return None

    def fake_prepare(cfg, split, overwrite=False):
        assert split == "test"
        assert overwrite is False
        calls["prepare"] += 1

    def fake_predict(model, tokenizer, cfg, split, out_path):
        assert split == "test"
        assert Path(out_path) == tmp_path / "out.csv"
        calls["predict"] += 1
        return {"total": 1, "fallback": 0}

    monkeypatch.setattr(inference.artifacts, "load_row_evidence", fake_load_row_evidence)
    monkeypatch.setattr(inference, "prepare_split", fake_prepare)
    monkeypatch.setattr(inference, "predict_split", fake_predict)

    inference.main(cfg)
    assert calls == {"prepare": 1, "predict": 1}


def test_inference_reuses_existing_test_cache(tmp_path, monkeypatch):
    cfg = OmegaConf.create(
        {
            "run": {"seed": 1},
            "data": {"cache_dir": str(tmp_path / "cache")},
            "inference": {"prediction_out": str(tmp_path / "out.csv")},
        }
    )
    calls = {"prepare": 0, "predict": 0}

    monkeypatch.setattr(inference, "set_seed", lambda seed: None)
    monkeypatch.setattr(inference, "setup_logging", lambda *args, **kwargs: None)
    monkeypatch.setattr(inference, "load_for_inference", lambda cfg: ("model", "tok"))
    monkeypatch.setattr(inference.artifacts, "load_row_evidence", lambda cfg, split: {1: "evidence"})
    monkeypatch.setattr(inference, "prepare_split", lambda *args, **kwargs: calls.__setitem__("prepare", 1))
    monkeypatch.setattr(
        inference,
        "predict_split",
        lambda *args, **kwargs: calls.__setitem__("predict", calls["predict"] + 1)
        or {"total": 1, "fallback": 0},
    )

    inference.main(cfg)
    assert calls == {"prepare": 0, "predict": 1}
