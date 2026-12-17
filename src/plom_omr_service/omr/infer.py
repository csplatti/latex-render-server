"""OMR inference pipeline — ONNX-only, no torch/torchvision required."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .utils import normalized_entropy


class OnnxBackend:
    """Thin wrapper around an ONNX Runtime session for binary checkbox classification."""

    def __init__(self, model_path: str | Path) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError("Install onnxruntime to use the ONNX backend.") from exc
        providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(model_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def predict(self, batch_arr: np.ndarray) -> np.ndarray:
        """Run inference on a (N, 1, H, W) float32 numpy array; return per-sample fill probabilities."""
        logits = self.session.run([self.output_name], {self.input_name: batch_arr})[
            0
        ].reshape(-1)
        return 1.0 / (1.0 + np.exp(-logits))


def _preprocess_crop(
    crop_bgr: np.ndarray,
    img_size: int,
    mean: float,
    std: float,
) -> np.ndarray:
    """Convert a BGR crop to a normalized (1, H, W) float32 array (no torch needed)."""
    pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
    gray = pil.convert("L")
    resized = gray.resize((img_size, img_size), Image.BILINEAR)
    arr = np.array(resized, dtype=np.float32) / 255.0
    arr = (arr - mean) / std
    return arr[np.newaxis, :, :]  # (1, H, W)


def _crop_fill_ratio(crop_bgr: np.ndarray, dark_threshold: int = 127) -> float:
    """Fraction of pixels darker than dark_threshold in the crop."""
    gray = (
        cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    )
    return float(np.count_nonzero(gray < dark_threshold)) / max(gray.size, 1)


def _batch_predict_crops(
    backend: OnnxBackend,
    crop_arrays: list[np.ndarray],
    img_size: int,
    mean: float,
    std: float,
    batch_size: int,
) -> np.ndarray:
    arrays = [_preprocess_crop(c, img_size, mean, std) for c in crop_arrays]
    probs: list[np.ndarray] = []
    for i in range(0, len(arrays), batch_size):
        batch = np.stack(arrays[i : i + batch_size], axis=0)  # (N, 1, H, W)
        probs.append(np.asarray(backend.predict(batch), dtype=np.float32))
    return np.concatenate(probs) if probs else np.array([], dtype=np.float32)


def _question_summary(
    rows: list[dict[str, Any]], threshold: float = 0.5
) -> list[dict[str, Any]]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(int(row["question"]), []).append(row)
    summary: list[dict[str, Any]] = []
    for question, items in sorted(grouped.items()):
        ordered = sorted(items, key=lambda x: x["choice"])
        filled = [
            item["choice"]
            for item in ordered
            if item["prob_fill"] >= threshold and not item["uncertain"]
        ]
        best = max(ordered, key=lambda x: x["prob_fill"])
        any_uncertain = any(item["uncertain"] for item in ordered)
        summary.append(
            {
                "question": question,
                "selected_choices": filled,
                "best_choice": best["choice"],
                "best_prob": float(best["prob_fill"]),
                "needs_review": bool(any_uncertain or len(filled) != 1),
            }
        )
    return summary


def _resolve_infer_paths(cfg: dict[str, Any], variant: str | None) -> tuple[str, str]:
    """Return (template_path, template_map_path) for the given variant (or default)."""
    if variant is not None:
        variants = cfg.get("templates", {})
        if variant not in variants:
            available = list(variants.keys()) or ["(none defined)"]
            raise ValueError(
                f"Unknown template variant '{variant}'. Available: {available}"
            )
        entry = variants[variant]
        return entry["template"], entry["template_map"]
    return cfg["data"]["template"], cfg["data"]["template_map"]


def infer_single_scan(
    scan_path: str | Path,
    config_path: str | Path,
    backend: OnnxBackend,
    output_root: str | Path,
    variant: str | None = None,
) -> dict[str, Any]:
    from .detector import draw_template_boxes, extract_crops_from_template
    from .preprocessing import preprocess_scan_and_template
    from .utils import (
        draw_labeled_boxes,
        ensure_dir,
        load_json,
        load_yaml,
        save_json,
        write_csv,
    )

    cfg = load_yaml(config_path)
    out_dir = ensure_dir(Path(output_root) / Path(scan_path).stem)

    template_path, template_map_path = _resolve_infer_paths(cfg, variant)

    aligned, _, debug_images, debug_meta = preprocess_scan_and_template(
        scan_path,
        template_path,
        cfg["preprocess"],
    )
    template_map = load_json(template_map_path)
    items = extract_crops_from_template(aligned, template_map, cfg["detector"])

    for name, img in debug_images.items():
        cv2.imwrite(str(out_dir / f"debug_{name}.png"), img)

    overlay = draw_template_boxes(
        aligned, [{k: v for k, v in item.items() if k != "crop"} for item in items]
    )
    cv2.imwrite(str(out_dir / "debug_template_overlay.png"), overlay)

    crop_dir = ensure_dir(out_dir / "crops")
    review_dir = ensure_dir(out_dir / "review")
    crop_arrays: list[np.ndarray] = []
    meta_rows: list[dict[str, Any]] = []
    for item in items:
        crop_path = crop_dir / f"{Path(scan_path).stem}__{item['box_id']}.png"
        cv2.imwrite(str(crop_path), item["crop"])
        crop_arrays.append(item["crop"])
        meta = {k: v for k, v in item.items() if k != "crop"}
        meta["image"] = str(crop_path)
        meta_rows.append(meta)

    model_cfg = cfg["model"]
    infer_cfg = cfg["infer"]
    probs = _batch_predict_crops(
        backend,
        crop_arrays,
        img_size=int(model_cfg.get("img_size", 64)),
        mean=float(model_cfg.get("mean", 0.5)),
        std=float(model_cfg.get("std", 0.5)),
        batch_size=int(infer_cfg.get("batch_size", 256)),
    )

    threshold = float(cfg["infer"].get("threshold", 0.5))
    uncertain_margin = float(cfg["infer"].get("uncertain_margin", 0.10))
    min_confidence = float(cfg["infer"].get("min_confidence", 0.55))
    fill_ratio_low = float(cfg["infer"].get("fill_ratio_low", 0.04))
    fill_ratio_high = float(cfg["infer"].get("fill_ratio_high", 0.25))

    fill_ratios = [_crop_fill_ratio(c) for c in crop_arrays]

    results: list[dict[str, Any]] = []
    for row, prob, fill_ratio in zip(meta_rows, probs.tolist(), fill_ratios):
        entropy = normalized_entropy(prob)
        confidence = 1.0 - entropy
        model_uncertain = (abs(prob - threshold) < uncertain_margin) or (
            confidence < min_confidence
        )
        # Flag when CNN and pixel density strongly disagree.
        fill_disagrees = (
            prob < threshold - uncertain_margin and fill_ratio > fill_ratio_high
        ) or (prob > threshold + uncertain_margin and fill_ratio < fill_ratio_low)
        uncertain = model_uncertain or fill_disagrees
        pred = "filled" if prob >= threshold else "empty"
        out_row = {
            "scan": str(scan_path),
            "box_id": row["box_id"],
            "question": int(row["question"]),
            "choice": row["choice"],
            "bbox": row["bbox"],
            "crop_bbox": row["crop_bbox"],
            "image": row["image"],
            "prob_fill": float(prob),
            "fill_ratio": round(float(fill_ratio), 4),
            "pred": pred,
            "confidence": float(confidence),
            "uncertain": bool(uncertain),
            "fill_disagrees": bool(fill_disagrees),
        }
        results.append(out_row)
        if uncertain:
            target = review_dir / Path(row["image"]).name
            img = cv2.imread(row["image"], cv2.IMREAD_COLOR)
            if img is not None:
                cv2.imwrite(str(target), img)

    question_summary = _question_summary(results, threshold=threshold)

    annotated = draw_labeled_boxes(aligned, results)
    cv2.imwrite(str(out_dir / "annotated.png"), annotated)

    csv_rows = [
        {k: (str(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()}
        for r in results
    ]
    write_csv(csv_rows, out_dir / "results_boxes.csv")
    write_csv(question_summary, out_dir / "results_questions.csv")

    payload = {
        "scan": str(scan_path),
        "debug_meta": debug_meta,
        "boxes": results,
        "questions": question_summary,
    }
    save_json(payload, out_dir / "results.json")
    return payload


def predict_crops(
    backend: OnnxBackend,
    crops: list[np.ndarray],
    *,
    img_size: int = 64,
    mean: float = 0.5,
    std: float = 0.5,
    threshold: float = 0.5,
    uncertain_margin: float = 0.10,
    min_confidence: float = 0.55,
    fill_ratio_low: float = 0.04,
    fill_ratio_high: float = 0.25,
    batch_size: int = 256,
) -> list[dict[str, Any]]:
    """Run inference on a list of pre-cropped BGR checkbox images.

    Returns one dict per crop with filled/empty scores and review signals.
    """
    probs = _batch_predict_crops(backend, crops, img_size, mean, std, batch_size)
    fill_ratios = [_crop_fill_ratio(crop) for crop in crops]

    results: list[dict[str, Any]] = []
    for prob, fill_ratio in zip(probs.tolist(), fill_ratios):
        prob = float(np.clip(prob, 0.0, 1.0))
        prob_empty = 1.0 - prob
        entropy = normalized_entropy(prob)
        confidence = 1.0 - entropy
        model_uncertain = (abs(prob - threshold) < uncertain_margin) or (
            confidence < min_confidence
        )
        fill_disagrees = (
            prob < threshold - uncertain_margin and fill_ratio > fill_ratio_high
        ) or (prob > threshold + uncertain_margin and fill_ratio < fill_ratio_low)
        marked = prob >= threshold
        prediction = "filled" if marked else "empty"
        results.append(
            {
                "prob_fill": prob,
                "prob_empty": float(prob_empty),
                "pred": prediction,
                "prediction": prediction,
                "marked": bool(marked),
                "confidence": float(confidence),
                "fill_ratio": round(float(fill_ratio), 4),
                "uncertain": bool(model_uncertain or fill_disagrees),
            }
        )
    return results


__all__ = ["OnnxBackend", "infer_single_scan", "predict_crops"]
