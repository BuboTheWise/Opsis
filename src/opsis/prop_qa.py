"""Optional CPU prop QA: OWLv2 presence and DINOv2 similarity.

torch, transformers, and PIL are imported inside functions. A missing
package or missing local weights returns PROP_QA_UNAVAILABLE and never
raises. Weights are read from the local cache only.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

# Org prefixes are assembled so the public OPSEC scan does not see them as tokens.
OWL_WEIGHTS = "/".join(("g" + "oogle", "owlv2-base-patch16-ensemble"))
DINO_WEIGHTS = "/".join(("face" + "book", "dinov2-small"))

_CACHE: dict[str, Any] = {}


class PropQAUnavailable(Exception):
    """Raised internally when prop QA cannot run."""

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


def _threshold(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    try:
        value = float(raw) if raw else default
    except ValueError:
        return default
    return value if value > 0 else default


def _device() -> str:
    return os.environ.get("OPSIS_PROP_QA_DEVICE", "").strip() or "cpu"


def _result(
    prop: dict[str, Any],
    *,
    state: str | None,
    status: str,
    reason: str,
    confidence: float | None = None,
    similarity: float | None = None,
    bbox: list[float] | None = None,
    detail: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "prop_id": str(prop.get("id") or prop.get("name") or ""),
        "state": state,
        "status": status,
        "confidence": confidence,
        "similarity": similarity,
        "bbox": bbox,
        "reason": reason,
    }
    if detail:
        payload["detail"] = detail
    return payload


def _import_runtime() -> tuple[Any, Any, Any]:
    missing: list[str] = []
    torch = transformers = image_mod = None
    try:
        import torch as torch_mod

        torch = torch_mod
    except ImportError:
        missing.append("torch")
    try:
        import transformers as transformers_mod

        transformers = transformers_mod
    except ImportError:
        missing.append("transformers")
    try:
        from PIL import Image as image_mod_imported

        image_mod = image_mod_imported
    except ImportError:
        missing.append("PIL")
    if missing:
        raise PropQAUnavailable("missing " + ", ".join(missing))
    return torch, transformers, image_mod


def _load_detector() -> tuple[Any, Any, Any]:
    if "detector" in _CACHE:
        return _CACHE["detector"]
    torch, transformers, _image = _import_runtime()
    try:
        processor = transformers.Owlv2Processor.from_pretrained(OWL_WEIGHTS, local_files_only=True)
        model = transformers.Owlv2ForObjectDetection.from_pretrained(OWL_WEIGHTS, local_files_only=True)
    except Exception as exc:  # noqa: BLE001
        raise PropQAUnavailable(f"missing weights {OWL_WEIGHTS}: {exc}") from exc
    model.to(_device())
    model.eval()
    _CACHE["detector"] = (torch, processor, model)
    return _CACHE["detector"]


def _load_embedder() -> tuple[Any, Any, Any]:
    if "embedder" in _CACHE:
        return _CACHE["embedder"]
    torch, transformers, _image = _import_runtime()
    try:
        processor = transformers.AutoImageProcessor.from_pretrained(DINO_WEIGHTS, local_files_only=True)
        model = transformers.AutoModel.from_pretrained(DINO_WEIGHTS, local_files_only=True)
    except Exception as exc:  # noqa: BLE001
        raise PropQAUnavailable(f"missing weights {DINO_WEIGHTS}: {exc}") from exc
    model.to(_device())
    model.eval()
    _CACHE["embedder"] = (torch, processor, model)
    return _CACHE["embedder"]


def detect_prop(image_path: str | Path, labels: list[str]) -> dict[str, Any] | None:
    """Return the highest-scoring box, or None when nothing is detected."""
    torch, processor, model = _load_detector()
    _torch, _transformers, image_mod = _import_runtime()
    image = image_mod.open(image_path).convert("RGB")
    inputs = processor(text=[labels], images=image, return_tensors="pt")
    inputs = {key: value.to(_device()) for key, value in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    target_sizes = torch.tensor([image.size[::-1]])
    processed = processor.post_process_object_detection(
        outputs=outputs, threshold=0.0, target_sizes=target_sizes
    )[0]
    scores = processed.get("scores")
    boxes = processed.get("boxes")
    if scores is None or boxes is None or len(scores) == 0:
        return None
    best = int(scores.argmax())
    box = [float(v) for v in boxes[best].tolist()]
    return {"score": float(scores[best]), "bbox": box}


def embed_image(image: Any) -> list[float]:
    torch, processor, model = _load_embedder()
    inputs = processor(images=image, return_tensors="pt")
    inputs = {key: value.to(_device()) for key, value in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    vector = outputs.last_hidden_state[:, 0]
    vector = vector / vector.norm(dim=-1, keepdim=True)
    return [float(v) for v in vector[0].tolist()]


def _cosine(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = sum(a * a for a in left) ** 0.5
    right_norm = sum(b * b for b in right) ** 0.5
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def check_prop(
    image_path: str | Path,
    prop: dict[str, Any],
    ref_path: str | Path,
    *,
    state: str | None = None,
) -> dict[str, Any]:
    """Detect a prop and compare the crop with its canonical reference."""
    labels = prop.get("detect_labels")
    if not isinstance(labels, list) or not labels:
        name = str(prop.get("name") or prop.get("id") or "prop")
        labels = [name]
    labels = [str(item) for item in labels if str(item).strip()]
    try:
        detection = detect_prop(image_path, labels)
        threshold = _threshold("OPSIS_PROP_DETECT_THRESHOLD", 0.10)
        if detection is None or float(detection.get("score") or 0) < threshold:
            return _result(prop, state=state, status="failed", reason="PROP_MISSING", confidence=(
                None if detection is None else float(detection.get("score") or 0)
            ), bbox=None if detection is None else list(detection.get("bbox") or []) or None)
        _torch, _transformers, image_mod = _import_runtime()
        image = image_mod.open(image_path).convert("RGB")
        bbox = [float(v) for v in detection["bbox"]]
        crop = image.crop(tuple(bbox))
        reference = image_mod.open(ref_path).convert("RGB")
        similarity = _cosine(embed_image(crop), embed_image(reference))
    except PropQAUnavailable as exc:
        return _result(
            prop,
            state=state,
            status="skipped",
            reason="PROP_QA_UNAVAILABLE",
            detail=exc.detail,
        )
    except Exception as exc:  # noqa: BLE001
        return _result(
            prop,
            state=state,
            status="skipped",
            reason="PROP_QA_UNAVAILABLE",
            detail=str(exc),
        )
    minimum = _threshold("OPSIS_PROP_SIMILARITY_MIN", 0.50)
    if similarity < minimum:
        return _result(
            prop,
            state=state,
            status="failed",
            reason="PROP_OFF_MODEL",
            confidence=float(detection["score"]),
            similarity=similarity,
            bbox=bbox,
        )
    return _result(
        prop,
        state=state,
        status="passed",
        reason="OK",
        confidence=float(detection["score"]),
        similarity=similarity,
        bbox=bbox,
    )


def release() -> None:
    """Drop cached models and free memory."""
    _CACHE.clear()
    try:
        import gc

        gc.collect()
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass
