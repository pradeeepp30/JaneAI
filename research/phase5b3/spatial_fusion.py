"""Experimental Phase 5B.3 spatial evidence contract, region graph, fusion policies, and metrics.

All functions in this module are strictly experimental and isolated from production
verdict/calibration code under ``src/models/`` and ``config/``.
"""
from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

VALID_STATUSES = frozenset(
    {
        "completed",
        "unsupported_format",
        "missing_checkpoint",
        "skipped",
        "failed",
        "cancelled",
        "artifact_unavailable",
    }
)


@dataclass
class SpatialEvidenceRecord:
    """Unified experimental spatial evidence container for one detector on one image."""

    evidence_id: str
    source_digest: str
    detector_id: str
    model_revision: str
    checkpoint_digest: str
    encoded_size: tuple[int, int]
    display_size: tuple[int, int]
    native_input_size: tuple[int, int] | None
    native_output_size: tuple[int, int] | None
    raw_response: np.ndarray | None
    response_semantics: str
    reliability: np.ndarray | None = None
    coordinate_transform: dict[str, Any] = field(default_factory=dict)
    threshold: float = 0.5
    region_mask: np.ndarray | None = None
    status: str = "completed"
    unsupported_reason: str | None = None
    inference_seconds: float | None = None
    artifact_digest: str | None = None

    def __post_init__(self) -> None:
        if self.status not in VALID_STATUSES:
            raise ValueError(f"Invalid execution status: {self.status!r}")
        if self.status == "completed":
            if self.raw_response is None:
                raise ValueError("Completed spatial record requires raw_response.")
            arr = np.asarray(self.raw_response, dtype=np.float32)
            if arr.ndim != 2 or not arr.size or not np.isfinite(arr).all():
                raise ValueError("raw_response must be a non-empty finite 2-D float array.")
            if float(arr.min()) < -1e-6 or float(arr.max()) > 1.0 + 1e-6:
                raise ValueError(f"raw_response out of [0, 1] bounds: [{arr.min()}, {arr.max()}]")
            if self.native_output_size is not None and tuple(self.native_output_size) != arr.shape[::-1]:
                raise ValueError("Declared native output size differs from response.")
            self.raw_response = np.clip(arr, 0.0, 1.0).astype(np.float32)
            if self.reliability is not None:
                rel = np.asarray(self.reliability, dtype=np.float32)
                if rel.shape != self.raw_response.shape or not np.isfinite(rel).all():
                    raise ValueError("reliability shape/finiteness mismatch with raw_response.")
                if float(rel.min()) < -1e-6 or float(rel.max()) > 1.0 + 1e-6:
                    raise ValueError("reliability out of [0, 1] bounds.")
                self.reliability = np.clip(rel, 0.0, 1.0).astype(np.float32)
        else:
            self.raw_response = None
            self.reliability = None
            self.region_mask = None


def sha256_array(arr: np.ndarray) -> str:
    """Deterministic SHA-256 digest of shape, dtype, and contiguous C-order bytes."""
    c_arr = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(f"{c_arr.shape}:{c_arr.dtype.str}:".encode("utf-8"))
    h.update(c_arr.tobytes())
    return h.hexdigest()


def align_continuous_map(arr: np.ndarray, display_size: tuple[int, int]) -> np.ndarray:
    """Restore a continuous [0, 1] native response map to oriented (W, H) display size."""
    w, h = int(display_size[0]), int(display_size[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid display_size: {display_size}")
    src = np.asarray(arr, dtype=np.float32)
    if src.ndim != 2 or not src.size or not np.isfinite(src).all():
        raise ValueError("Continuous map must be a finite 2-D array.")
    if src.shape == (h, w):
        return np.clip(src, 0.0, 1.0).astype(np.float32)
    resized = cv2.resize(src, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(resized, 0.0, 1.0).astype(np.float32)


def align_binary_mask(mask: np.ndarray, display_size: tuple[int, int]) -> np.ndarray:
    """Align a boolean mask to oriented (W, H) display size via nearest-neighbor only."""
    w, h = int(display_size[0]), int(display_size[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid display_size: {display_size}")
    src = np.asarray(mask, dtype=bool)
    if src.ndim != 2 or not src.size:
        raise ValueError("Binary mask must be a non-empty 2-D array.")
    if src.shape == (h, w):
        return src.copy()
    resized = cv2.resize(src.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    return resized > 0


def read_oriented_image(path: str | bytes | Any) -> tuple[Image.Image, tuple[int, int], tuple[int, int], int]:
    """Open image, record encoded dimensions, EXIF orientation, and oriented display size."""
    with Image.open(path) as raw:
        encoded_size = raw.size
        orientation = int(raw.getexif().get(274) or 1)
        oriented = ImageOps.exif_transpose(raw).convert("RGB")
        return oriented, encoded_size, oriented.size, orientation


def extract_region_components(
    mask: np.ndarray,
    response: np.ndarray,
    *,
    detector_id: str,
    source_digest: str,
    native_output_size: tuple[int, int] | None,
    reliability: np.ndarray | None = None,
    connectivity: int = 8,
    min_pixels: int = 1,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Extract connected components and full geometric/response descriptors."""
    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity}")
    bin_mask = np.asarray(mask, dtype=bool)
    resp = np.asarray(response, dtype=np.float32)
    if bin_mask.shape != resp.shape:
        raise ValueError(f"Mask shape {bin_mask.shape} != response shape {resp.shape}")
    if reliability is not None and np.asarray(reliability).shape != bin_mask.shape:
        raise ValueError("Reliability shape mismatch.")

    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        bin_mask.astype(np.uint8), connectivity=connectivity
    )
    h, w = bin_mask.shape
    total_px = float(bin_mask.size)
    components: list[dict[str, Any]] = []

    for lbl_idx in range(1, n_labels):
        x, y, bw, bh, area = map(int, stats[lbl_idx])
        if area < min_pixels:
            continue
        sub_mask = labels[y : y + bh, x : x + bw] == lbl_idx
        sub_resp = resp[y : y + bh, x : x + bw][sub_mask]
        q25, q50, q75, q90 = np.quantile(sub_resp, [0.25, 0.50, 0.75, 0.90]).tolist()

        # Perimeter on local bounding box (1px padded to avoid boundary clipping)
        padded = np.pad(sub_mask.astype(np.uint8), 1, mode="constant", constant_values=0)
        contours, _ = cv2.findContours(padded, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        perim = float(sum(cv2.arcLength(c, True) for c in contours))
        compactness = float((4.0 * math.pi * area) / (perim * perim)) if perim > 0 else 0.0

        rel_stats: dict[str, float] | None = None
        if reliability is not None:
            sub_rel = reliability[y : y + bh, x : x + bw][sub_mask]
            rq25, rq50, rq75 = np.quantile(sub_rel, [0.25, 0.50, 0.75]).tolist()
            rel_stats = {
                "mean": float(sub_rel.mean()),
                "q25": float(rq25),
                "q50": float(rq50),
                "q75": float(rq75),
                "std": float(sub_rel.std()),
            }

        touches_border = x == 0 or y == 0 or (x + bw) >= w or (y + bh) >= h
        comp_id = f"{detector_id}:{lbl_idx}"
        components.append(
            {
                "component_id": comp_id,
                "label_index": lbl_idx,
                "detector_id": detector_id,
                "pixel_count": area,
                "area_fraction": float(area / total_px),
                "bbox": [x, y, x + bw, y + bh],  # half-open oriented display pixels
                "centroid": [float(centroids[lbl_idx][0]), float(centroids[lbl_idx][1])],
                "connectivity": connectivity,
                "mean_response": float(sub_resp.mean()),
                "max_response": float(sub_resp.max()),
                "quantiles": {"q25": float(q25), "q50": float(q50), "q75": float(q75), "q90": float(q90)},
                "perimeter": perim,
                "compactness": compactness,
                "reliability_stats": rel_stats,
                "native_output_size": list(native_output_size) if native_output_size else None,
                "touches_border": touches_border,
                "source_digest": source_digest,
            }
        )
    return components, labels


def _bbox_gap_and_iou(a: Sequence[int], b: Sequence[int]) -> tuple[float, float]:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    bbox_iou = float(inter / union) if union > 0 else 0.0
    dx = max(0, max(ax1 - bx2, bx1 - ax2))
    dy = max(0, max(ay1 - by2, by1 - ay2))
    return float(math.hypot(dx, dy)), bbox_iou


def build_region_evidence_graph(
    components_by_detector: Mapping[str, list[dict[str, Any]]],
    labels_by_detector: Mapping[str, np.ndarray],
    display_size: tuple[int, int],
    *,
    reliability_by_detector: Mapping[str, np.ndarray | None] | None = None,
    max_proximity_norm: float = 0.05,
    max_components_per_detector: int = 256,
) -> dict[str, Any]:
    """Construct a bounded Region Evidence Graph across detector components without transitive merging."""
    w, h = int(display_size[0]), int(display_size[1])
    diag = max(1.0, math.hypot(w, h))
    rel_map = reliability_by_detector or {}

    nodes: list[dict[str, Any]] = []
    trimmed_by_det: dict[str, list[dict[str, Any]]] = {}
    for det_id, comps in sorted(components_by_detector.items()):
        ordered = sorted(comps, key=lambda c: (-c["pixel_count"], c["component_id"]))[:max_components_per_detector]
        trimmed_by_det[det_id] = ordered
        nodes.extend(ordered)

    edges: list[dict[str, Any]] = []
    det_ids = sorted(trimmed_by_det)
    for idx_i in range(len(det_ids)):
        d_a = det_ids[idx_i]
        lbl_a = labels_by_detector[d_a]
        comps_a = trimmed_by_det[d_a]
        if not comps_a:
            continue
        by_lbl_a = {c["label_index"]: c for c in comps_a}

        for idx_j in range(idx_i + 1, len(det_ids)):
            d_b = det_ids[idx_j]
            lbl_b = labels_by_detector[d_b]
            comps_b = trimmed_by_det[d_b]
            if not comps_b:
                continue
            by_lbl_b = {c["label_index"]: c for c in comps_b}

            # Fast exact pixel-overlap matrix via vectorized bincount on overlapping pixels
            both_mask = (lbl_a > 0) & (lbl_b > 0)
            overlap_counts: dict[tuple[int, int], int] = {}
            if both_mask.any():
                la = lbl_a[both_mask].astype(np.int64)
                lb = lbl_b[both_mask].astype(np.int64)
                stride = int(lbl_b.max()) + 1
                pair_codes = la * stride + lb
                uniq, counts = np.unique(pair_codes, return_counts=True)
                for code, cnt in zip(uniq.tolist(), counts.tolist()):
                    ia, ib = divmod(code, stride)
                    if ia in by_lbl_a and ib in by_lbl_b:
                        overlap_counts[(ia, ib)] = int(cnt)

            for ca in comps_a:
                ia = ca["label_index"]
                area_a = ca["pixel_count"]
                for cb in comps_b:
                    ib = cb["label_index"]
                    area_b = cb["pixel_count"]
                    inter = overlap_counts.get((ia, ib), 0)
                    gap_px, bbox_iou = _bbox_gap_and_iou(ca["bbox"], cb["bbox"])
                    norm_dist = gap_px / diag
                    if inter == 0 and bbox_iou <= 0.0 and norm_dist > max_proximity_norm:
                        continue

                    union = area_a + area_b - inter
                    iou = float(inter / union) if union > 0 else 0.0
                    dir_ab = float(inter / area_a) if area_a > 0 else 0.0
                    dir_ba = float(inter / area_b) if area_b > 0 else 0.0
                    sym_ov = float(inter / min(area_a, area_b)) if min(area_a, area_b) > 0 else 0.0

                    if inter > 0 and (dir_ab >= 0.90 or dir_ba >= 0.90):
                        rel_type = "contained"
                    elif inter > 0:
                        rel_type = "pixel_overlap"
                    elif bbox_iou > 0.0:
                        rel_type = "bbox_only"
                    else:
                        rel_type = "adjacent"

                    overlap_rel: float | None = None
                    if inter > 0 and (rel_map.get(d_a) is not None or rel_map.get(d_b) is not None):
                        ax1, ay1, ax2, ay2 = ca["bbox"]
                        bx1, by1, bx2, by2 = cb["bbox"]
                        ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
                        if ix2 > ix1 and iy2 > iy1:
                            ov_slice = (lbl_a[iy1:iy2, ix1:ix2] == ia) & (lbl_b[iy1:iy2, ix1:ix2] == ib)
                            rel_vals = []
                            for det_k in (d_a, d_b):
                                rk = rel_map.get(det_k)
                                if rk is not None:
                                    rel_vals.append(float(rk[iy1:iy2, ix1:ix2][ov_slice].mean()))
                            if rel_vals:
                                overlap_rel = float(np.mean(rel_vals))

                    edges.append(
                        {
                            "source": ca["component_id"],
                            "target": cb["component_id"],
                            "detector_a": d_a,
                            "detector_b": d_b,
                            "relationship_type": rel_type,
                            "intersection_pixels": inter,
                            "iou": iou,
                            "directional_support_ab": dir_ab,
                            "directional_support_ba": dir_ba,
                            "symmetric_overlap": sym_ov,
                            "bbox_iou": bbox_iou,
                            "normalized_distance": float(norm_dist),
                            "overlap_reliability_mean": overlap_rel,
                        }
                    )

    return {
        "nodes": nodes,
        "edges": edges,
        "node_count": len(nodes),
        "edge_count": len(edges),
    }


def _rank_map(field: np.ndarray) -> np.ndarray:
    return ((rankdata(field, method="average").reshape(field.shape) - 0.5) / field.size).astype(np.float32)


def _select_components_mask(
    components_by_detector: Mapping[str, list[dict[str, Any]]],
    labels_by_detector: Mapping[str, np.ndarray],
    selected_ids: set[str],
    shape: tuple[int, int],
) -> np.ndarray:
    out = np.zeros(shape, dtype=bool)
    by_det: dict[str, list[int]] = {}
    for det_id, comps in components_by_detector.items():
        lbls = [c["label_index"] for c in comps if c["component_id"] in selected_ids]
        if lbls:
            by_det[det_id] = lbls
    for det_id, lbl_ids in by_det.items():
        out |= np.isin(labels_by_detector[det_id], lbl_ids)
    return out


def _supported_components_from_masks(mask: np.ndarray, support: np.ndarray, connectivity: int = 8) -> np.ndarray:
    _, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=connectivity)
    ids = np.unique(labels[mask & support])
    ids = ids[ids > 0]
    return np.isin(labels, ids)


def _component_support_fraction(mask: np.ndarray, support: np.ndarray, minimum: int, fraction: float, connectivity: int = 8) -> np.ndarray:
    n, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=connectivity)
    counts = np.bincount(labels.ravel(), minlength=n)
    inter = np.bincount(labels[support], minlength=n)
    keep = (inter >= minimum) & (inter >= fraction * counts)
    keep[0] = False
    return keep[labels]


def _refine_morphology(
    mask: np.ndarray,
    *,
    op: str,
    radius: int = 1,
    iterations: int = 1,
    min_fragment_px: int = 16,
    support_union: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Conservative boundary refinement with explicit operation provenance."""
    ksize = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    record = {
        "operation": op,
        "structuring_element": "ellipse",
        "radius": radius,
        "kernel_size": [ksize, ksize],
        "iterations": iterations,
        "min_fragment_px": min_fragment_px,
        "coordinate_scale": "display_oriented_pixels",
    }
    arr = np.asarray(mask, dtype=bool)
    if not arr.any():
        return arr.copy(), record

    if op == "close_and_fill_and_prune":
        closed = cv2.morphologyEx(arr.astype(np.uint8), cv2.MORPH_CLOSE, kernel, iterations=iterations) > 0
        filled = ndimage.binary_fill_holes(closed)
        if min_fragment_px > 1:
            n, lbl, stats, _ = cv2.connectedComponentsWithStats(filled.astype(np.uint8), connectivity=8)
            keep = np.zeros(n, dtype=bool)
            for idx in range(1, n):
                if stats[idx, cv2.CC_STAT_AREA] >= min_fragment_px:
                    keep[idx] = True
            return keep[lbl], record
        return filled, record

    if op == "support_constrained_dilate":
        if support_union is None:
            raise ValueError("support_constrained_dilate requires support_union mask.")
        dilated = cv2.dilate(arr.astype(np.uint8), kernel, iterations=iterations) > 0
        return (dilated & support_union), record

    raise ValueError(f"Unsupported morphological operation: {op}")


def run_spatial_policy(
    policy_id: str,
    records: Mapping[str, SpatialEvidenceRecord],
    display_size: tuple[int, int],
    *,
    source_digest: str = "",
    threshold: float = 0.5,
    connectivity: int = 8,
    precomputed: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one baseline or experimental spatial policy on completed detector records.

    Handles missing/unsupported streams explicitly without substituting zero maps.
    """
    t0 = time.perf_counter()
    completed = {k: r for k, r in records.items() if r.status == "completed" and r.raw_response is not None}
    unavailable = {
        k: {"status": r.status, "reason": r.unsupported_reason}
        for k, r in records.items()
        if r.status != "completed"
    }
    w, h = int(display_size[0]), int(display_size[1])
    shape = (h, w)

    needs_pair = policy_id not in completed and not policy_id.startswith("cand_c_") and policy_id not in ("union", "mean_rank", "max_rank")
    needs_reliability = policy_id.startswith("cand_b_") or policy_id == "reliability_rank"
    missing_rel = "trufor" not in completed or completed["trufor"].reliability is None
    for k, r in records.items():
        if k != r.detector_id or tuple(r.display_size) != tuple(display_size) or (source_digest and r.source_digest != source_digest):
            raise ValueError("Incompatible detector identity, source or display geometry")
    if len({r.source_digest for r in records.values()}) > 1:
        raise ValueError("Cannot combine different source images")
    if not completed or (needs_pair and len(completed) < 2) or (needs_reliability and missing_rel):
        return {
            "policy": policy_id, "mask": None, "continuous": None,
            "multi_stream_mask": None, "single_stream_mask": None,
            "evidence_category": "insufficient_evidence",
            "available_detectors": sorted(completed), "unavailable_detectors": unavailable,
            "rationale": "Required detector maps or genuine reliability unavailable.",
            "graph_stats": {"nodes": 0, "edges": 0},
            "timings": {"total_postprocess_s": time.perf_counter() - t0},
        }

    # Build or reuse aligned maps, components, and bounded Region Evidence Graph
    if precomputed is not None:
        aligned_maps = precomputed["aligned_maps"]
        aligned_rel = precomputed["aligned_rel"]
        masks = precomputed["masks"]
        comps_by_det = precomputed["comps_by_det"]
        labels_by_det = precomputed["labels_by_det"]
        graph = precomputed["graph"]
        align_s = 0.0
        comp_s = 0.0
        graph_s = 0.0
    else:
        ta = time.perf_counter()
        aligned_maps = {k: align_continuous_map(r.raw_response, display_size) for k, r in completed.items()}
        aligned_rel = {
            k: (align_continuous_map(r.reliability, display_size) if r.reliability is not None else None)
            for k, r in completed.items()
        }
        masks = {k: (m >= threshold) for k, m in aligned_maps.items()}
        align_s = time.perf_counter() - ta

        tc = time.perf_counter()
        comps_by_det = {}
        labels_by_det = {}
        for k, r in completed.items():
            comps, lbls = extract_region_components(
                masks[k],
                aligned_maps[k],
                detector_id=k,
                source_digest=source_digest or r.source_digest,
                native_output_size=r.native_output_size,
                reliability=aligned_rel[k],
                connectivity=connectivity,
            )
            comps_by_det[k] = comps
            labels_by_det[k] = lbls
        comp_s = time.perf_counter() - tc

        tg = time.perf_counter()
        graph = build_region_evidence_graph(
            comps_by_det,
            labels_by_det,
            display_size,
            reliability_by_detector=aligned_rel,
        )
        graph_s = time.perf_counter() - tg

    tf = time.perf_counter()
    avail_ids = sorted(completed)
    nodes_by_id = {n["component_id"]: n for n in graph["nodes"]}

    # Single-detector baselines
    if policy_id in completed:
        mask = masks[policy_id]
        return {
            "policy": policy_id,
            "mask": mask,
            "continuous": aligned_maps[policy_id],
            "multi_stream_mask": np.zeros(shape, dtype=bool),
            "single_stream_mask": mask,
            "evidence_category": "single_detector_response",
            "available_detectors": avail_ids,
            "unavailable_detectors": unavailable,
            "rationale": f"Standalone {policy_id} thresholded at {threshold:.2f}.",
            "graph_stats": {"nodes": graph["node_count"], "edges": graph["edge_count"]},
            "timings": {"alignment_s": align_s, "components_s": comp_s, "graph_s": graph_s, "fusion_s": time.perf_counter() - tf, "total_postprocess_s": time.perf_counter() - t0},
        }
    if policy_id in records and policy_id not in completed:
        return {
            "policy": policy_id,
            "mask": None,
            "continuous": None,
            "evidence_category": "insufficient_evidence",
            "available_detectors": avail_ids,
            "unavailable_detectors": unavailable,
            "rationale": f"{policy_id} status={records[policy_id].status}.",
            "graph_stats": {"nodes": graph["node_count"], "edges": graph["edge_count"]},
            "timings": {"total_postprocess_s": time.perf_counter() - t0},
        }

    # Missing-evidence single-stream fallback when only 1 detector completed
    if len(avail_ids) == 1:
        only_id = avail_ids[0]
        only_mask = masks[only_id]
        continuous = None
        strong_ids = set()
        if policy_id.startswith("cand_c"):
            peak, mean, pixels, rel = (0.90, 0.72, 48, 0.60) if policy_id == "cand_c_high_only" else (0.85, 0.65, 32, 0.55)
            strong_ids = {
                c["component_id"]
                for c in comps_by_det[only_id]
                if c["max_response"] >= peak
                and c["mean_response"] >= mean
                and c["pixel_count"] >= pixels
                and (c["reliability_stats"] is None or c["reliability_stats"]["mean"] >= rel)
            }
            out_mask = _select_components_mask(comps_by_det, labels_by_det, strong_ids, shape)
        elif policy_id in ("union", "mean_rank", "max_rank", "reliability_rank"):
            if policy_id == "union":
                out_mask = only_mask
            else:
                continuous = _rank_map(aligned_maps[only_id])
                out_mask = continuous >= 0.95
        else:
            # Multi-detector agreement policy cannot fabricate consensus from 1 detector
            out_mask = np.zeros(shape, dtype=bool)
        return {
            "policy": policy_id,
            "mask": out_mask,
            "continuous": continuous,
            "selected_multi": [], "selected_single": sorted(strong_ids),
            "multi_stream_mask": np.zeros(shape, dtype=bool),
            "single_stream_mask": out_mask,
            "evidence_category": ("strong_single_stream" if strong_ids else "single_detector_response") if out_mask.any() else "no_strong_spatial_response",
            "available_detectors": avail_ids,
            "unavailable_detectors": unavailable,
            "rationale": f"Only {only_id} completed ({len(unavailable)} stream(s) unavailable); no consensus fabricated.",
            "graph_stats": {"nodes": graph["node_count"], "edges": graph["edge_count"]},
            "timings": {"alignment_s": align_s, "components_s": comp_s, "graph_s": graph_s, "fusion_s": time.perf_counter() - tf, "total_postprocess_s": time.perf_counter() - t0},
        }

    # Two or more completed detectors
    mask_list = [masks[k] for k in avail_ids]
    union_mask = np.logical_or.reduce(mask_list)
    inter_mask = np.logical_and.reduce(mask_list)
    # Pairwise intersection (any pixel supported by >=2 detectors)
    vote_count = np.sum([m.astype(np.int32) for m in mask_list], axis=0)
    pair_inter_mask = vote_count >= 2

    cont_out: np.ndarray | None = None
    multi_mask = np.zeros(shape, dtype=bool)
    single_mask = np.zeros(shape, dtype=bool)
    morph_record: dict[str, Any] | None = None
    rationale = ""

    if policy_id == "intersection":
        out_mask = inter_mask
        multi_mask = out_mask
        rationale = "Strict pixelwise intersection across all available detectors."
    elif policy_id == "pairwise_intersection":
        out_mask = pair_inter_mask
        multi_mask = out_mask
        rationale = "Pixels highlighted by at least two available detectors."
    elif policy_id == "union":
        out_mask = union_mask
        multi_mask = pair_inter_mask
        single_mask = union_mask & ~pair_inter_mask
        rationale = "Pixelwise union across all available detectors."
    elif policy_id in ("mean_rank", "max_rank", "reliability_rank"):
        ranks = {k: _rank_map(aligned_maps[k]) for k in avail_ids}
        if policy_id == "mean_rank":
            cont_out = np.mean(list(ranks.values()), axis=0)
        elif policy_id == "max_rank":
            cont_out = np.max(list(ranks.values()), axis=0)
        else:
            # Weight TruFor rank by genuine reliability where available, uniform 1.0 otherwise
            num = np.zeros(shape, dtype=np.float32)
            den = np.zeros(shape, dtype=np.float32)
            for k in avail_ids:
                rk = ranks[k]
                rel = aligned_rel.get(k)
                w_arr = rel if rel is not None else np.ones(shape, dtype=np.float32)
                num += w_arr * rk
                den += w_arr
            cont_out = num / np.maximum(den, 1e-6)
        out_mask = cont_out >= 0.95
        multi_mask = out_mask & pair_inter_mask
        single_mask = out_mask & ~pair_inter_mask
        rationale = f"{policy_id} top 5% rank pooling."
    elif policy_id == "supported_components":
        out_mask = np.zeros(shape, dtype=bool)
        for i in range(len(avail_ids)):
            for j in range(i + 1, len(avail_ids)):
                ma, mb = masks[avail_ids[i]], masks[avail_ids[j]]
                out_mask |= _supported_components_from_masks(ma, mb, connectivity)
                out_mask |= _supported_components_from_masks(mb, ma, connectivity)
        multi_mask = out_mask
        rationale = "8-connected components with >=1 overlapping pixel in another detector."
    elif policy_id in ("support_4_0", "support_4_0.1"):
        frac = 0.1 if policy_id == "support_4_0.1" else 0.0
        out_mask = np.zeros(shape, dtype=bool)
        for i in range(len(avail_ids)):
            for j in range(i + 1, len(avail_ids)):
                ma, mb = masks[avail_ids[i]], masks[avail_ids[j]]
                out_mask |= _component_support_fraction(ma, mb, 4, frac, connectivity)
                out_mask |= _component_support_fraction(mb, ma, 4, frac, connectivity)
        multi_mask = out_mask
        rationale = f"Components with >=4 overlapping pixels and fraction >= {frac}."
    elif policy_id.startswith("cand_a_") or policy_id.startswith("cand_b_") or policy_id.startswith("cand_c_") or policy_id.startswith("cand_d_"):
        selected_multi_ids: set[str] = set()
        selected_single_ids: set[str] = set()

        def _select_by_edges(
            min_inter: int = 4,
            min_sym: float = 0.0,
            min_dir: float = 0.0,
            min_comp_px: int = 1,
            min_mean_resp: float = 0.5,
            require_trufor_rel: float | None = None,
            min_rel_weighted_sym: float | None = None,
        ) -> set[str]:
            chosen: set[str] = set()
            for edge in graph["edges"]:
                inter = edge["intersection_pixels"]
                if inter < min_inter:
                    continue
                na = nodes_by_id[edge["source"]]
                nb = nodes_by_id[edge["target"]]
                sym_ok = edge["symmetric_overlap"] >= min_sym
                if min_rel_weighted_sym is not None:
                    # Only TruFor reliability modulates edge support; otherwise weight=1.0
                    rel_factor = edge["overlap_reliability_mean"] if edge["overlap_reliability_mean"] is not None else 1.0
                    sym_ok = edge["symmetric_overlap"] >= 0.20 and (edge["symmetric_overlap"] * rel_factor) >= min_rel_weighted_sym
                if not sym_ok:
                    continue

                # Check each endpoint individually for directional support, size, response, and genuine reliability
                for node, dir_sup in ((na, edge["directional_support_ab"]), (nb, edge["directional_support_ba"])):
                    if dir_sup < min_dir:
                        continue
                    if node["pixel_count"] < min_comp_px or node["mean_response"] < min_mean_resp:
                        continue
                    if require_trufor_rel is not None:
                        rel_st = node["reliability_stats"]
                        ov_rel = edge["overlap_reliability_mean"]
                        if rel_st is not None and rel_st["mean"] < require_trufor_rel:
                            continue
                        if ov_rel is not None and ov_rel < require_trufor_rel:
                            continue
                    chosen.add(node["component_id"])
            return chosen

        if policy_id == "cand_a_proximity":
            selected_multi_ids = _select_by_edges(min_inter=4, min_sym=0.20)
            for edge in graph["edges"]:
                if edge["relationship_type"] == "adjacent" and edge["normalized_distance"] <= .005:
                    endpoints = [nodes_by_id[edge[k]] for k in ("source", "target")]
                    if all(n["pixel_count"] >= 16 and n["mean_response"] >= .6 for n in endpoints):
                        selected_multi_ids.update(n["component_id"] for n in endpoints)
            rationale = "Direct adjacent bounding boxes within 0.5% of the diagonal; preserve component masks."
        elif policy_id == "cand_a_sym20_min16":
            selected_multi_ids = _select_by_edges(min_inter=4, min_sym=.20, min_comp_px=16)
            rationale = "Symmetric 20% support with a minimum endpoint size of 16 pixels."
        elif policy_id == "cand_a_sym20":
            selected_multi_ids = _select_by_edges(min_inter=4, min_sym=0.20)
            rationale = "Candidate A: >=4 px overlap and symmetric overlap >= 0.20."
        elif policy_id == "cand_a_dir15_px16":
            selected_multi_ids = _select_by_edges(min_inter=16, min_dir=0.15, min_comp_px=16)
            rationale = "Candidate A: >=16 px overlap, directional support >= 0.15, component >= 16 px."
        elif policy_id == "cand_a_sym25_px16":
            selected_multi_ids = _select_by_edges(min_inter=16, min_sym=0.25, min_comp_px=16)
            rationale = "Candidate A: >=16 px overlap, symmetric overlap >= 0.25, component >= 16 px."
        elif policy_id == "cand_a_resp60":
            selected_multi_ids = _select_by_edges(min_inter=4, min_sym=0.15, min_comp_px=4, min_mean_resp=0.60)
            rationale = "Candidate A: >=4 px overlap, symmetric overlap >= 0.15, mean response >= 0.60."
        elif policy_id == "cand_b_rel_gate":
            selected_multi_ids = _select_by_edges(min_inter=4, min_sym=0.0, require_trufor_rel=0.50)
            rationale = "Candidate B: >=4 px overlap gated by genuine TruFor reliability >= 0.50 where available."
        elif policy_id == "cand_b_rel_weighted":
            selected_multi_ids = _select_by_edges(min_inter=4, min_rel_weighted_sym=0.15)
            rationale = "Candidate B: TruFor reliability-weighted symmetric overlap >= 0.15."
        elif policy_id in ("cand_c_peak_compact", "cand_c_high_only"):
            selected_multi_ids = _select_by_edges(min_inter=4, min_sym=0.20)
            p_max, p_mean, p_px, p_rel = (0.85, 0.65, 32, 0.55) if policy_id == "cand_c_peak_compact" else (0.90, 0.72, 48, 0.60)
            for node in graph["nodes"]:
                cid = node["component_id"]
                if cid in selected_multi_ids:
                    continue
                if (
                    node["max_response"] >= p_max
                    and node["mean_response"] >= p_mean
                    and node["pixel_count"] >= p_px
                    and (node["reliability_stats"] is None or node["reliability_stats"]["mean"] >= p_rel)
                ):
                    selected_single_ids.add(cid)
            rationale = f"Candidate C ({policy_id}): multi-stream sym>=0.20 + strong single-stream (max>={p_max}, mean>={p_mean}, px>={p_px})."
        elif policy_id == "cand_d_open_fill":
            selected_multi_ids = _select_by_edges(min_inter=4, min_sym=0.20)
            base_mask = _select_components_mask(comps_by_det, labels_by_det, selected_multi_ids, shape)
            out_mask, morph_record = _refine_morphology(
                base_mask, op="close_and_fill_and_prune", radius=1, iterations=1, min_fragment_px=16
            )
            multi_mask = out_mask
            rationale = "Candidate D: close(ellipse r=1), fill holes, prune <16px on cand_a_sym20."
        elif policy_id == "cand_d_support_dilate":
            out_mask, morph_record = _refine_morphology(
                pair_inter_mask, op="support_constrained_dilate", radius=2, iterations=1, support_union=union_mask
            )
            multi_mask = out_mask
            rationale = "Candidate D: support-constrained dilation (r=2) of intersection within union mask."

        if not policy_id.startswith("cand_d_"):
            multi_mask = _select_components_mask(comps_by_det, labels_by_det, selected_multi_ids, shape)
            single_mask = _select_components_mask(comps_by_det, labels_by_det, selected_single_ids, shape) & ~multi_mask
            out_mask = multi_mask | single_mask
    else:
        raise ValueError(f"Unknown spatial policy: {policy_id!r}")

    if multi_mask.any() and single_mask.any():
        category = "complementary_and_single_stream"
    elif multi_mask.any():
        category = "complementary_support"
    elif single_mask.any():
        category = "strong_single_stream" if policy_id.startswith("cand_c") else "single_stream_response"
    elif union_mask.any():
        category = "conflicting_or_weak"
    else:
        category = "no_strong_spatial_response"

    return {
        "policy": policy_id,
        "mask": out_mask,
        "continuous": cont_out,
        "multi_stream_mask": multi_mask,
        "single_stream_mask": single_mask,
        "evidence_category": category,
        "available_detectors": avail_ids,
        "unavailable_detectors": unavailable,
        "rationale": rationale,
        "morph_record": morph_record,
        "selected_multi": sorted(selected_multi_ids) if policy_id.startswith("cand_") else [],
        "selected_single": sorted(selected_single_ids) if policy_id.startswith("cand_") else [],
        "graph_stats": {"nodes": graph["node_count"], "edges": graph["edge_count"]},
        "timings": {
            "alignment_s": align_s,
            "components_s": comp_s,
            "graph_s": graph_s,
            "fusion_s": time.perf_counter() - tf,
            "total_postprocess_s": time.perf_counter() - t0,
        },
    }


def compute_spatial_metrics(
    pred_mask: np.ndarray,
    truth_mask: np.ndarray,
    *,
    continuous_map: np.ndarray | None = None,
    connectivity: int = 8,
) -> dict[str, Any]:
    """Compute pixel-level and region-level metrics without reporting undefined metrics as 0."""
    pred = np.asarray(pred_mask, dtype=bool)
    truth = np.asarray(truth_mask, dtype=bool)
    if pred.shape != truth.shape:
        raise ValueError(f"Prediction mask {pred.shape} != truth mask {truth.shape}")

    tp = int(np.count_nonzero(pred & truth))
    fp = int(np.count_nonzero(pred & ~truth))
    fn = int(np.count_nonzero(~pred & truth))

    n_pred, pred_lbl = cv2.connectedComponents(pred.astype(np.uint8), connectivity=connectivity)
    pred_comps = max(0, n_pred - 1)
    overlapping_pred = np.unique(pred_lbl[truth & pred])
    hit_pred_comps = int(overlapping_pred[overlapping_pred > 0].size)
    false_regions = int(pred_comps - hit_pred_comps)

    has_truth = bool(truth.any())
    n_truth, truth_lbl = cv2.connectedComponents(truth.astype(np.uint8), connectivity=connectivity)
    truth_comps = max(0, n_truth - 1)
    if has_truth:
        hit_truth = np.unique(truth_lbl[truth & pred])
        hit_truth_comps = int(hit_truth[hit_truth > 0].size)
        region_recall: float | None = float(hit_truth_comps / truth_comps) if truth_comps > 0 else None
    else:
        region_recall = None

    region_precision: float | None = float(hit_pred_comps / pred_comps) if pred_comps > 0 else None

    pixel_auroc: float | None = None
    pixel_ap: float | None = None
    if continuous_map is not None and has_truth and not truth.all():
        cont = np.asarray(continuous_map, dtype=np.float32)
        if cont.shape == truth.shape and np.isfinite(cont).all():
            # Downsample uniformly if huge so per-image AUC stays fast on CPU
            y_flat = truth.ravel()
            s_flat = cont.ravel()
            if y_flat.size > 262_144:
                step = max(1, y_flat.size // 262_144)
                y_flat = y_flat[::step]
                s_flat = s_flat[::step]
            if len(np.unique(y_flat)) == 2:
                pixel_auroc = float(roc_auc_score(y_flat, s_flat))
                pixel_ap = float(average_precision_score(y_flat, s_flat))

    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else None
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else None
    dice = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else None
    iou = float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else None

    return {
        "iou": iou if has_truth else None,
        "dice": dice if has_truth else None,
        "precision": prec if has_truth else None,
        "recall": rec if has_truth else None,
        "pixel_f1": dice if has_truth else None,
        "pixel_auroc": pixel_auroc,
        "pixel_ap": pixel_ap,
        "highlighted": float(pred.mean()),
        "component_count": pred_comps,
        "false_regions": false_regions,
        "truth_components": truth_comps,
        "region_recall": region_recall,
        "region_precision": region_precision,
    }


def paired_family_bootstrap(
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    n_resamples: int = 2000,
    seed: int = 2028,
) -> dict[str, float]:
    """Paired bootstrap 95% confidence interval for mean(values_a - values_b)."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("Paired bootstrap requires non-empty arrays of identical length.")
    diffs = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diffs.size, size=(n_resamples, diffs.size))
    boot_means = diffs[idx].mean(axis=1)
    lo, hi = np.quantile(boot_means, [0.025, 0.975]).tolist()
    return {
        "n": int(diffs.size),
        "mean_diff": float(diffs.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
    }
