"""Tests for ONNX predictor output handling."""

from __future__ import annotations

from dataclasses import replace
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from plom_model_assets import ModelArtifactError
from plom_digit_service import model


class FakeSession:
    """Fake ONNX Runtime session returning preconfigured logits."""

    def __init__(self, logits: np.ndarray) -> None:
        self.logits = logits

    def run(self, output_names, inputs):
        assert output_names == ["output"]
        assert "input" in inputs
        return [self.logits]


def _fake_predictor(logits: np.ndarray) -> model.DigitPredictor:
    predictor = model.DigitPredictor.__new__(model.DigitPredictor)
    predictor.session = FakeSession(logits)
    predictor.input_name = "input"
    predictor.output_name = "output"
    return predictor


def test_softmax_outputs_probability_distribution() -> None:
    probabilities = model._softmax(np.array([1.0, 2.0, 3.0]))

    assert np.all(probabilities > 0)
    assert np.isclose(np.sum(probabilities), 1.0)
    assert int(np.argmax(probabilities)) == 2


def test_softmax_is_stable_for_large_logits() -> None:
    probabilities = model._softmax(np.array([1000.0, 1001.0, 1002.0]))

    assert np.all(np.isfinite(probabilities))
    assert np.isclose(np.sum(probabilities), 1.0)


def test_predict_probabilities_handles_one_dimensional_logits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        model,
        "preprocess_digit_crop",
        lambda _: np.zeros((1, 1, 28, 28), dtype=np.float32),
    )
    predictor = _fake_predictor(
        np.array([0.0, 1.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    )

    probabilities = predictor.predict_probabilities(b"image")

    assert len(probabilities) == 11
    assert np.isclose(sum(probabilities), 1.0)
    assert int(np.argmax(probabilities)) == 2


def test_predict_probabilities_handles_two_dimensional_logits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        model,
        "preprocess_digit_crop",
        lambda _: np.zeros((1, 1, 28, 28), dtype=np.float32),
    )
    predictor = _fake_predictor(
        np.array([[0.0, 1.0, 0.0, 9.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    )

    probabilities = predictor.predict_probabilities(b"image")

    assert len(probabilities) == 11
    assert int(np.argmax(probabilities)) == 3


def test_predict_probabilities_rejects_wrong_output_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        model,
        "preprocess_digit_crop",
        lambda _: np.zeros((1, 1, 28, 28), dtype=np.float32),
    )
    predictor = _fake_predictor(np.zeros(10))

    with pytest.raises(RuntimeError, match="Expected 11 model outputs"):
        predictor.predict_probabilities(b"image")


def test_predict_probabilities_rejects_unexpected_output_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        model,
        "preprocess_digit_crop",
        lambda _: np.zeros((1, 1, 28, 28), dtype=np.float32),
    )
    predictor = _fake_predictor(np.zeros((1, 1, 11)))

    with pytest.raises(RuntimeError, match="Unexpected model output shape"):
        predictor.predict_probabilities(b"image")


def test_verified_model_path_accepts_expected_checksum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with TemporaryDirectory() as tmp_dir:
        cache_dir = Path(tmp_dir)
        model_path = cache_dir / "digit.onnx"
        model_bytes = b"cached-model"
        model_path.write_bytes(model_bytes)
        monkeypatch.setattr(
            model,
            "settings",
            replace(
                model.settings,
                model_cache=cache_dir,
                model_filename="digit.onnx",
                model_sha256=hashlib.sha256(model_bytes).hexdigest(),
            ),
        )

        assert model._verified_model_path() == model_path


def test_verified_model_path_rejects_missing_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with TemporaryDirectory() as tmp_dir:
        cache_dir = Path(tmp_dir)
        monkeypatch.setattr(
            model,
            "settings",
            replace(
                model.settings,
                model_cache=cache_dir,
                model_filename="digit.onnx",
                model_sha256="0" * 64,
            ),
        )

        with pytest.raises(ModelArtifactError, match="artifact is missing"):
            model._verified_model_path()


def test_verified_model_path_rejects_checksum_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with TemporaryDirectory() as tmp_dir:
        cache_dir = Path(tmp_dir)
        (cache_dir / "digit.onnx").write_bytes(b"unexpected-model")
        monkeypatch.setattr(
            model,
            "settings",
            replace(
                model.settings,
                model_cache=cache_dir,
                model_filename="digit.onnx",
                model_sha256="0" * 64,
            ),
        )

        with pytest.raises(ModelArtifactError, match="checksum mismatch"):
            model._verified_model_path()


def test_get_predictor_returns_cached_instance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model.get_predictor.cache_clear()
    fake_predictor = object()
    monkeypatch.setattr(model, "DigitPredictor", lambda: fake_predictor)

    try:
        assert model.get_predictor() is fake_predictor
        assert model.get_predictor() is fake_predictor
    finally:
        model.get_predictor.cache_clear()
