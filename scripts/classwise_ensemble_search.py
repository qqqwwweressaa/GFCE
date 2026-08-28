# -*- coding: utf-8 -*-
import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
from scipy import ndimage


DEFAULT_LABELS = [1, 2, 3, 4]
DEFAULT_ALC_WEIGHTS = {1: 0.5, 2: 0.4, 3: 0.7, 4: 0.1}
DEFAULT_THRESHOLDS = {1: 0.35, 2: 0.30, 3: 0.25, 4: 0.20}
DEFAULT_MIN_VOXELS = {1: 0, 2: 0, 3: 6, 4: 8}
DEFAULT_KEEP_TOPK = {1: 0, 2: 0, 3: 0, 4: 3}
REGION_TO_ATOMIC_LABEL = {"WT": 2, "TC": 1, "ET": 3, "RC": 4}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Class-wise ensemble for BraTS-MET probabilities: "
            "fused_prob = (1-w)*baseline + w*alc."
        )
    )
    parser.add_argument("--baseline-prob-dir", type=Path, required=True, help="Baseline .npz probabilities directory.")
    parser.add_argument("--alc-prob-dir", type=Path, required=True, help="ALC .npz probabilities directory.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory.")
    parser.add_argument(
        "--gt-dir",
        type=Path,
        default=None,
        help="Optional GT directory for search/eval. Supports flat or case-folder styles.",
    )
    parser.add_argument(
        "--labels",
        type=str,
        default="1,2,3,4",
        help="Comma-separated foreground labels.",
    )
    parser.add_argument(
        "--label-channels",
        type=str,
        default="",
        help=(
            "Optional mapping from label id to probability channel index, "
            "e.g. 1:0,2:1,3:2,4:3. "
            "If empty, script auto-infers."
        ),
    )
    parser.add_argument(
        "--from-regions",
        action="store_true",
        help=(
            "Interpret probability channels as region heads (WT/TC/ET/RC), "
            "then decode to atomic labels (2,1,3,4 overwrite order)."
        ),
    )
    parser.add_argument(
        "--region-channels",
        type=str,
        default="WT:0,TC:1,ET:2,RC:3",
        help="Region-to-channel mapping when --from-regions is enabled.",
    )
    parser.add_argument(
        "--prob-key",
        type=str,
        default="probabilities",
        help="Key name in .npz file.",
    )
    parser.add_argument(
        "--prob-spatial-order",
        type=str,
        default="auto",
        choices=["auto", "xyz", "zyx"],
        help=(
            "Spatial axis order of probability map after channel dim. "
            "'xyz' means [C,X,Y,Z], 'zyx' means [C,Z,Y,X]. "
            "'auto' aligns against reference NIfTI shape."
        ),
    )
    parser.add_argument(
        "--alc-weights",
        type=str,
        default="1:0.5,2:0.4,3:0.7,4:0.1",
        help="Class-wise ALC blending weights, e.g. 1:0.5,2:0.4,3:0.7,4:0.1",
    )
    parser.add_argument(
        "--thresholds",
        type=str,
        default="1:0.35,2:0.30,3:0.25,4:0.20",
        help="Class-wise binarization thresholds.",
    )
    parser.add_argument(
        "--min-voxels",
        type=str,
        default="1:0,2:0,3:6,4:8",
        help="Class-wise minimum component voxels (0 disables).",
    )
    parser.add_argument(
        "--keep-topk",
        type=str,
        default="1:0,2:0,3:0,4:3",
        help="Class-wise top-k components to keep (0 keeps all).",
    )
    parser.add_argument(
        "--search",
        action="store_true",
        help="Enable class-wise search on OOF validation GT.",
    )
    parser.add_argument(
        "--weight-candidates",
        type=str,
        default="0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0",
        help="Candidate ALC weights when --search is enabled.",
    )
    parser.add_argument(
        "--threshold-candidates",
        type=str,
        default="0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50",
        help="Candidate thresholds when --search is enabled.",
    )
    parser.add_argument(
        "--strict-input-files",
        action="store_true",
        help="Fail on any missing baseline/ALC/GT case file. Default: warn and skip.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=1,
        help="Print progress every N cases (>=1).",
    )
    parser.add_argument(
        "--save-fused-probabilities",
        action="store_true",
        help="Save fused probabilities as per-case .npz files.",
    )
    parser.add_argument(
        "--fused-prob-dir",
        type=Path,
        default=None,
        help="Output directory for fused probability .npz files. Default: <output-dir>/fused_prob",
    )
    parser.add_argument(
        "--fused-prob-key",
        type=str,
        default="probabilities",
        help="Key name used when saving fused .npz probabilities.",
    )
    return parser.parse_args()


def parse_int_list(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def parse_float_list(raw: str) -> List[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def parse_class_map_float(raw: str, labels: Sequence[int], default_map: Dict[int, float]) -> Dict[int, float]:
    out = dict(default_map)
    if raw.strip() == "":
        return out
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        if ":" not in token:
            raise ValueError(f"Invalid class map item: {token}")
        k, v = token.split(":", 1)
        out[int(k.strip())] = float(v.strip())
    return {lb: float(out[lb]) for lb in labels}


def parse_class_map_int(raw: str, labels: Sequence[int], default_map: Dict[int, int]) -> Dict[int, int]:
    out = dict(default_map)
    if raw.strip() == "":
        return out
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        if ":" not in token:
            raise ValueError(f"Invalid class map item: {token}")
        k, v = token.split(":", 1)
        out[int(k.strip())] = int(v.strip())
    return {lb: int(out[lb]) for lb in labels}


def parse_optional_class_map_int(raw: str) -> Dict[int, int]:
    out: Dict[int, int] = {}
    if raw.strip() == "":
        return out
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        if ":" not in token:
            raise ValueError(f"Invalid class map item: {token}")
        k, v = token.split(":", 1)
        out[int(k.strip())] = int(v.strip())
    return out


def parse_region_channel_map(raw: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    if raw.strip() == "":
        return out
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        if ":" not in token:
            raise ValueError(f"Invalid region map item: {token}")
        k, v = token.split(":", 1)
        out[k.strip().upper()] = int(v.strip())
    required = ["WT", "TC", "ET", "RC"]
    missing = [k for k in required if k not in out]
    if missing:
        raise ValueError(
            f"--region-channels missing keys: {missing}. Expected keys: WT,TC,ET,RC"
        )
    return out


def resolve_label_channels(
    labels: Sequence[int],
    num_channels: int,
    user_mapping: Dict[int, int],
) -> Dict[int, int]:
    # User-specified mapping has highest priority.
    if user_mapping:
        missing = [lb for lb in labels if lb not in user_mapping]
        if missing:
            raise ValueError(
                f"--label-channels is missing mappings for labels: {missing}. "
                f"Current labels={list(labels)}"
            )
        for lb in labels:
            ch = int(user_mapping[lb])
            if ch < 0 or ch >= num_channels:
                raise ValueError(
                    f"Label {lb} maps to channel {ch}, out of range 0..{num_channels-1}"
                )
        return {lb: int(user_mapping[lb]) for lb in labels}

    # Auto mode #1: label id itself is channel id (common for 5-channel probs with background at 0).
    if all(0 <= lb < num_channels for lb in labels):
        return {lb: lb for lb in labels}

    # Auto mode #2: channels only for foreground classes.
    # NOTE: 4-channel probabilities with labels [1,2,3,4] are ambiguous in practice:
    # they may mean [NETC,SNFH,ET,RC] OR [BG,NETC,SNFH,ET].
    # To prevent silent label corruption, require explicit mapping for this pattern.
    if num_channels == len(labels):
        sorted_labels = sorted(int(x) for x in labels)
        if num_channels == 4 and sorted_labels == [1, 2, 3, 4]:
            raise ValueError(
                "Ambiguous 4-channel probabilities for labels [1,2,3,4]. "
                "Please pass --label-channels explicitly. "
                "If channels are [NETC,SNFH,ET,RC], use 1:0,2:1,3:2,4:3. "
                "If channels are [BG,NETC,SNFH,ET], use labels 1,2,3 only (or provide a valid RC source)."
            )
        return {lb: idx for idx, lb in enumerate(labels)}

    raise ValueError(
        "Cannot auto-infer label-to-channel mapping. "
        f"labels={list(labels)}, num_channels={num_channels}. "
        "Please pass --label-channels explicitly, e.g. 1:0,2:1,3:2,4:3"
    )


def get_gt_path(gt_dir: Path, case_id: str) -> Optional[Path]:
    candidates = [
        gt_dir / f"{case_id}.nii.gz",
        gt_dir / f"{case_id}.nii",
        gt_dir / case_id / f"{case_id}-seg.nii.gz",
        gt_dir / case_id / f"{case_id}-seg.nii",
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def load_npz_prob(path: Path, key: str) -> np.ndarray:
    data = np.load(path)
    if key in data:
        arr = data[key]
    else:
        arr = data[list(data.keys())[0]]
    if arr.ndim != 4:
        raise RuntimeError(f"Unexpected probability shape at {path}: {arr.shape}")
    return arr.astype(np.float32)


def align_prob_spatial_axes(
    probs: np.ndarray,
    target_shape_xyz: Tuple[int, int, int],
    prob_spatial_order: str,
    case_id: str,
) -> np.ndarray:
    if probs.ndim != 4:
        raise RuntimeError(f"{case_id}: expected 4D probabilities, got {probs.shape}")
    spatial = tuple(int(x) for x in probs.shape[1:])

    if prob_spatial_order == "xyz":
        aligned = probs
    elif prob_spatial_order == "zyx":
        aligned = np.transpose(probs, (0, 3, 2, 1))
    else:
        # auto
        if spatial == tuple(target_shape_xyz):
            aligned = probs
        elif spatial[::-1] == tuple(target_shape_xyz):
            # common nnUNet .npz convention [C,Z,Y,X] -> [C,X,Y,Z]
            aligned = np.transpose(probs, (0, 3, 2, 1))
        else:
            aligned = None
            for perm in [(1, 2, 3), (1, 3, 2), (2, 1, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1)]:
                cand = np.transpose(probs, (0, *perm))
                if tuple(int(x) for x in cand.shape[1:]) == tuple(target_shape_xyz):
                    aligned = cand
                    break
            if aligned is None:
                raise RuntimeError(
                    f"{case_id}: cannot align prob shape {probs.shape} to target XYZ shape {target_shape_xyz}. "
                    "Try --prob-spatial-order xyz or --prob-spatial-order zyx"
                )

    if tuple(int(x) for x in aligned.shape[1:]) != tuple(target_shape_xyz):
        raise RuntimeError(
            f"{case_id}: aligned probability shape mismatch: {aligned.shape[1:]} vs target {target_shape_xyz}"
        )
    return aligned


def load_gt(gt_path: Path) -> Tuple[np.ndarray, nib.Nifti1Image]:
    gt_img = nib.load(str(gt_path))
    gt_arr = np.asanyarray(gt_img.dataobj).astype(np.int16)
    return gt_arr, gt_img


def find_reference_nifti(case_id: str, baseline_prob_dir: Path, alc_prob_dir: Path) -> Optional[Path]:
    candidates = [
        baseline_prob_dir / f"{case_id}.nii.gz",
        baseline_prob_dir / f"{case_id}.nii",
        alc_prob_dir / f"{case_id}.nii.gz",
        alc_prob_dir / f"{case_id}.nii",
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def connected_components(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    structure = ndimage.generate_binary_structure(3, 2)
    labeled, n = ndimage.label(mask.astype(bool), structure=structure)
    return labeled, int(n)


def keep_components(mask: np.ndarray, min_voxels: int, keep_topk: int) -> np.ndarray:
    labeled, n = connected_components(mask)
    if n == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = ndimage.sum(mask.astype(np.uint8), labels=labeled, index=np.arange(1, n + 1))
    pairs = [(int(i + 1), int(s)) for i, s in enumerate(sizes)]
    pairs.sort(key=lambda x: x[1], reverse=True)
    kept = []
    for comp_id, size in pairs:
        if size < min_voxels:
            continue
        kept.append(comp_id)
        if keep_topk > 0 and len(kept) >= keep_topk:
            break
    if not kept:
        return np.zeros_like(mask, dtype=bool)
    return np.isin(labeled, kept)


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    p = int(pred.sum())
    g = int(gt.sum())
    if p == 0 and g == 0:
        return 1.0
    if p == 0 or g == 0:
        return 0.0
    inter = int(np.logical_and(pred, gt).sum())
    return float(2.0 * inter / (p + g))


def build_case_segmentation_lowmem(
    probs_base: np.ndarray,
    probs_alc: np.ndarray,
    labels: Sequence[int],
    label_channels: Dict[int, int],
    weights: Dict[int, float],
    thresholds: Dict[int, float],
    min_voxels: Dict[int, int],
    keep_topk: Dict[int, int],
) -> np.ndarray:
    if probs_base.shape != probs_alc.shape:
        raise RuntimeError(f"Shape mismatch: baseline={probs_base.shape}, alc={probs_alc.shape}")
    c = probs_base.shape[0]
    spatial_shape = probs_base.shape[1:]
    best_prob = np.full(spatial_shape, -1.0, dtype=np.float32)
    best_label = np.zeros(spatial_shape, dtype=np.int16)
    claim_any = np.zeros(spatial_shape, dtype=bool)

    for lb in labels:
        ch = int(label_channels[lb])
        if ch < 0 or ch >= c:
            raise IndexError(f"Label {lb} maps to channel {ch}, out of range 0..{c-1}")
        w = float(weights[lb])
        p = (1.0 - w) * probs_base[ch] + w * probs_alc[ch]
        kept = keep_components(
            p >= float(thresholds[lb]),
            min_voxels=min_voxels[lb],
            keep_topk=keep_topk[lb],
        )
        claim_any |= kept
        better = kept & (p > best_prob)
        best_prob[better] = p[better]
        best_label[better] = np.int16(lb)

    seg = np.zeros(spatial_shape, dtype=np.int16)
    seg[claim_any] = best_label[claim_any]
    return seg


def build_case_segmentation_from_regions_lowmem(
    probs_base: np.ndarray,
    probs_alc: np.ndarray,
    region_channels: Dict[str, int],
    weights: Dict[int, float],
    thresholds: Dict[int, float],
    min_voxels: Dict[int, int],
    keep_topk: Dict[int, int],
) -> np.ndarray:
    """
    Decode region heads to atomic labels:
      SNFH(2) from WT
      NETC(1) from TC
      ET(3)   from ET
      RC(4)   from RC
    Overwrite order: 2 -> 1 -> 3 -> 4
    """
    if probs_base.shape != probs_alc.shape:
        raise RuntimeError(f"Shape mismatch: baseline={probs_base.shape}, alc={probs_alc.shape}")
    c = probs_base.shape[0]
    for name, ch in region_channels.items():
        if ch < 0 or ch >= c:
            raise IndexError(f"Region {name} maps to channel {ch}, out of range 0..{c-1}")

    wt_ch = int(region_channels["WT"])
    tc_ch = int(region_channels["TC"])
    et_ch = int(region_channels["ET"])
    rc_ch = int(region_channels["RC"])

    # Reuse existing per-label hyperparameters:
    # label 2 -> WT path, label 1 -> TC path, label 3 -> ET path, label 4 -> RC path
    p_wt = (1.0 - float(weights[2])) * probs_base[wt_ch] + float(weights[2]) * probs_alc[wt_ch]
    p_tc = (1.0 - float(weights[1])) * probs_base[tc_ch] + float(weights[1]) * probs_alc[tc_ch]
    p_et = (1.0 - float(weights[3])) * probs_base[et_ch] + float(weights[3]) * probs_alc[et_ch]
    p_rc = (1.0 - float(weights[4])) * probs_base[rc_ch] + float(weights[4]) * probs_alc[rc_ch]

    m_wt = keep_components(
        p_wt >= float(thresholds[2]),
        min_voxels=min_voxels[2],
        keep_topk=keep_topk[2],
    )
    m_tc = keep_components(
        p_tc >= float(thresholds[1]),
        min_voxels=min_voxels[1],
        keep_topk=keep_topk[1],
    )
    m_et = keep_components(
        p_et >= float(thresholds[3]),
        min_voxels=min_voxels[3],
        keep_topk=keep_topk[3],
    )
    m_rc = keep_components(
        p_rc >= float(thresholds[4]),
        min_voxels=min_voxels[4],
        keep_topk=keep_topk[4],
    )

    seg = np.zeros(probs_base.shape[1:], dtype=np.int16)
    seg[m_wt] = 2
    seg[m_tc] = 1
    seg[m_et] = 3
    seg[m_rc] = 4
    return seg


def fuse_region_probabilities(
    probs_base: np.ndarray,
    probs_alc: np.ndarray,
    region_channels: Dict[str, int],
    weights: Dict[int, float],
) -> Tuple[np.ndarray, List[str]]:
    wt_ch = int(region_channels["WT"])
    tc_ch = int(region_channels["TC"])
    et_ch = int(region_channels["ET"])
    rc_ch = int(region_channels["RC"])

    p_wt = (1.0 - float(weights[2])) * probs_base[wt_ch] + float(weights[2]) * probs_alc[wt_ch]
    p_tc = (1.0 - float(weights[1])) * probs_base[tc_ch] + float(weights[1]) * probs_alc[tc_ch]
    p_et = (1.0 - float(weights[3])) * probs_base[et_ch] + float(weights[3]) * probs_alc[et_ch]
    p_rc = (1.0 - float(weights[4])) * probs_base[rc_ch] + float(weights[4]) * probs_alc[rc_ch]
    fused = np.stack([p_wt, p_tc, p_et, p_rc], axis=0).astype(np.float32)
    return fused, ["WT", "TC", "ET", "RC"]


def fuse_label_probabilities(
    probs_base: np.ndarray,
    probs_alc: np.ndarray,
    labels: Sequence[int],
    label_channels: Dict[int, int],
    weights: Dict[int, float],
) -> Tuple[np.ndarray, List[str]]:
    fused_list = []
    channel_names = []
    for lb in labels:
        ch = int(label_channels[lb])
        p = (1.0 - float(weights[lb])) * probs_base[ch] + float(weights[lb]) * probs_alc[ch]
        fused_list.append(p.astype(np.float32))
        channel_names.append(f"L{lb}")
    fused = np.stack(fused_list, axis=0).astype(np.float32)
    return fused, channel_names


def summarize_casewise_rows(rows: List[Dict[str, object]], labels: Sequence[int]) -> Dict[str, object]:
    per_label_scores: Dict[int, List[float]] = {lb: [] for lb in labels}
    mean_scores: List[float] = []
    for row in rows:
        mean_scores.append(float(row["dice_mean"]))
        for lb in labels:
            per_label_scores[lb].append(float(row[f"dice_label_{lb}"]))
    return {
        "num_cases": len(rows),
        "mean_dice": float(np.mean(mean_scores)) if mean_scores else 0.0,
        "per_label_mean_dice": {
            str(lb): float(np.mean(per_label_scores[lb])) if per_label_scores[lb] else 0.0 for lb in labels
        },
    }


def search_label_weight_threshold(
    label: int,
    label_channel: int,
    case_meta: List[Dict[str, object]],
    prob_key: str,
    prob_spatial_order: str,
    min_voxels: int,
    keep_topk: int,
    weight_candidates: Sequence[float],
    threshold_candidates: Sequence[float],
    progress_every: int = 1,
) -> Tuple[float, float, float]:
    scores_sum = np.zeros((len(weight_candidates), len(threshold_candidates)), dtype=np.float64)
    total_cases = len(case_meta)
    search_start = time.time()

    for case_idx, meta in enumerate(case_meta, start=1):
        gt_arr, _ = load_gt(meta["gt_path"])
        base_all = align_prob_spatial_axes(
            probs=load_npz_prob(meta["base_path"], prob_key),
            target_shape_xyz=tuple(int(x) for x in gt_arr.shape),
            prob_spatial_order=prob_spatial_order,
            case_id=meta["case_id"],
        )
        alc_all = align_prob_spatial_axes(
            probs=load_npz_prob(meta["alc_path"], prob_key),
            target_shape_xyz=tuple(int(x) for x in gt_arr.shape),
            prob_spatial_order=prob_spatial_order,
            case_id=meta["case_id"],
        )
        base = base_all[label_channel]
        alc = alc_all[label_channel]
        gt = gt_arr == label
        for wi, w in enumerate(weight_candidates):
            fused = (1.0 - w) * base + w * alc
            for ti, thr in enumerate(threshold_candidates):
                pred = keep_components(
                    fused >= thr,
                    min_voxels=min_voxels,
                    keep_topk=keep_topk,
                )
                scores_sum[wi, ti] += dice(pred, gt)
        del gt_arr, base_all, alc_all, base, alc, gt
        if case_idx % progress_every == 0 or case_idx == total_cases:
            log_progress(
                prefix=f"[SEARCH][label={label}]",
                done=case_idx,
                total=total_cases,
                start_time=search_start,
            )

    if len(case_meta) == 0:
        return 0.0, 0.0, 0.0
    mean_scores = scores_sum / float(len(case_meta))
    best_flat_idx = int(np.argmax(mean_scores))
    best_wi, best_ti = np.unravel_index(best_flat_idx, mean_scores.shape)
    best_w = float(weight_candidates[best_wi])
    best_thr = float(threshold_candidates[best_ti])
    best_score = float(mean_scores[best_wi, best_ti])
    return best_w, best_thr, best_score


def resolve_region_search_items(
    labels: Sequence[int],
    region_channels: Dict[str, int],
) -> List[Tuple[int, str, int]]:
    label_set = set(int(lb) for lb in labels)
    items: List[Tuple[int, str, int]] = []
    for region_name, atomic_label in REGION_TO_ATOMIC_LABEL.items():
        if atomic_label not in label_set:
            continue
        if region_name not in region_channels:
            raise ValueError(
                f"--region-channels missing '{region_name}' required for atomic label {atomic_label}"
            )
        items.append((int(atomic_label), region_name, int(region_channels[region_name])))
    if not items:
        raise ValueError(
            f"No searchable region channels for labels={list(labels)}. "
            f"Expected overlap with atomic labels {sorted(REGION_TO_ATOMIC_LABEL.values())}."
        )
    return items


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def format_duration(seconds: float) -> str:
    s = int(max(0, round(seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{sec:02d}"
    return f"{m:02d}:{sec:02d}"


def log_progress(prefix: str, done: int, total: int, start_time: float, extra: str = "") -> None:
    if total <= 0:
        msg = f"{prefix} {done}/{total}"
        if extra:
            msg += f" | {extra}"
        print(msg, flush=True)
        return
    elapsed = time.time() - start_time
    rate = done / elapsed if elapsed > 1e-9 else 0.0
    remain = (total - done) / rate if rate > 1e-9 else float("inf")
    pct = 100.0 * done / total
    msg = (
        f"{prefix} {done}/{total} ({pct:.1f}%) "
        f"| elapsed={format_duration(elapsed)} "
        f"| eta={format_duration(remain) if np.isfinite(remain) else '--:--'}"
    )
    if extra:
        msg += f" | {extra}"
    print(msg, flush=True)


def main() -> None:
    args = parse_args()
    if args.progress_every < 1:
        raise ValueError("--progress-every must be >= 1")
    overall_start = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pred_out_dir = args.output_dir / "predictions"
    pred_out_dir.mkdir(parents=True, exist_ok=True)
    fused_prob_out_dir: Optional[Path] = None
    if args.save_fused_probabilities:
        fused_prob_out_dir = args.fused_prob_dir if args.fused_prob_dir is not None else (args.output_dir / "fused_prob")
        fused_prob_out_dir.mkdir(parents=True, exist_ok=True)

    labels = parse_int_list(args.labels)
    for lb in labels:
        if lb not in DEFAULT_LABELS:
            raise ValueError(f"Unsupported label {lb}. Expected subset of {DEFAULT_LABELS}")

    weights = parse_class_map_float(args.alc_weights, labels=labels, default_map=DEFAULT_ALC_WEIGHTS)
    thresholds = parse_class_map_float(args.thresholds, labels=labels, default_map=DEFAULT_THRESHOLDS)
    min_voxels = parse_class_map_int(args.min_voxels, labels=labels, default_map=DEFAULT_MIN_VOXELS)
    keep_topk = parse_class_map_int(args.keep_topk, labels=labels, default_map=DEFAULT_KEEP_TOPK)
    user_label_channels = parse_optional_class_map_int(args.label_channels)
    region_channels = parse_region_channel_map(args.region_channels) if args.from_regions else {}

    baseline_paths = sorted(args.baseline_prob_dir.glob("*.npz"))
    alc_paths = sorted(args.alc_prob_dir.glob("*.npz"))
    if not baseline_paths:
        raise RuntimeError(f"No .npz files found in {args.baseline_prob_dir}")
    if not alc_paths:
        raise RuntimeError(f"No .npz files found in {args.alc_prob_dir}")

    baseline_map = {p.name: p for p in baseline_paths}
    alc_map = {p.name: p for p in alc_paths}
    baseline_names = set(baseline_map.keys())
    alc_names = set(alc_map.keys())
    common_names = sorted(baseline_names & alc_names)
    baseline_only = sorted(baseline_names - alc_names)
    alc_only = sorted(alc_names - baseline_names)

    if len(common_names) == 0:
        raise RuntimeError(
            f"No shared .npz cases between baseline={args.baseline_prob_dir} and alc={args.alc_prob_dir}"
        )
    print(
        f"[INFO] baseline_npz={len(baseline_paths)} alc_npz={len(alc_paths)} shared_npz={len(common_names)}",
        flush=True,
    )
    if baseline_only:
        msg = f"[WARN] baseline-only npz cases (missing in alc): {len(baseline_only)}"
        if args.strict_input_files:
            raise RuntimeError(msg)
        print(msg, flush=True)
    if alc_only:
        msg = f"[WARN] alc-only npz cases (missing in baseline): {len(alc_only)}"
        if args.strict_input_files:
            raise RuntimeError(msg)
        print(msg, flush=True)

    case_meta: List[Dict[str, object]] = []
    case_ids: List[str] = []

    prep_start = time.time()
    for idx, npz_name in enumerate(common_names, start=1):
        base_path = baseline_map[npz_name]
        alc_path = alc_map[npz_name]
        case_id = Path(npz_name).stem
        if not base_path.is_file() or not alc_path.is_file():
            msg = (
                f"[WARN] skip case {case_id}: file disappeared before enqueue "
                f"(base_exists={base_path.is_file()}, alc_exists={alc_path.is_file()})"
            )
            if args.strict_input_files:
                raise FileNotFoundError(msg)
            print(msg, flush=True)
            continue
        gt_path: Optional[Path] = None
        if args.gt_dir is not None:
            gt_path = get_gt_path(args.gt_dir, case_id)
            if gt_path is None:
                msg = f"[WARN] skip case {case_id}: GT not found in {args.gt_dir}"
                if args.strict_input_files:
                    raise FileNotFoundError(msg)
                print(msg, flush=True)
                continue
        case_meta.append(
            {
                "case_id": case_id,
                "base_path": base_path,
                "alc_path": alc_path,
                "gt_path": gt_path,
            }
        )
        case_ids.append(case_id)
        if idx % args.progress_every == 0 or idx == len(common_names):
            log_progress(
                prefix="[PREP]",
                done=idx,
                total=len(common_names),
                start_time=prep_start,
                extra=f"valid_cases={len(case_meta)}",
            )

    if len(case_meta) == 0:
        raise RuntimeError("No valid cases remain after input file checks.")
    print(f"[INFO] valid cases to process: {len(case_meta)}", flush=True)

    first_probs = load_npz_prob(case_meta[0]["base_path"], args.prob_key)
    label_channels: Dict[int, int] = {}
    if args.from_regions:
        n_ch = int(first_probs.shape[0])
        for name, ch in region_channels.items():
            if ch < 0 or ch >= n_ch:
                raise ValueError(f"Region {name} channel {ch} out of range 0..{n_ch-1}")
        print(f"[INFO] region_channels={region_channels}", flush=True)
    else:
        label_channels = resolve_label_channels(
            labels=labels,
            num_channels=int(first_probs.shape[0]),
            user_mapping=user_label_channels,
        )
        print(f"[INFO] label_channels={label_channels}", flush=True)
    del first_probs

    if args.search:
        if args.gt_dir is None:
            raise ValueError("--search requires --gt-dir")
        weight_candidates = parse_float_list(args.weight_candidates)
        threshold_candidates = parse_float_list(args.threshold_candidates)
        print(
            f"[INFO] search enabled: labels={labels}, "
            f"weights={len(weight_candidates)}, thresholds={len(threshold_candidates)}",
            flush=True,
        )
        if args.from_regions:
            region_items = resolve_region_search_items(labels=labels, region_channels=region_channels)
            for lb_idx, (lb, region_name, region_ch) in enumerate(region_items, start=1):
                label_search_start = time.time()
                best_w, best_thr, best_score = search_label_weight_threshold(
                    label=lb,
                    label_channel=region_ch,
                    case_meta=case_meta,
                    prob_key=args.prob_key,
                    prob_spatial_order=args.prob_spatial_order,
                    min_voxels=min_voxels[lb],
                    keep_topk=keep_topk[lb],
                    weight_candidates=weight_candidates,
                    threshold_candidates=threshold_candidates,
                    progress_every=args.progress_every,
                )
                weights[lb], thresholds[lb] = best_w, best_thr
                print(
                    f"[SEARCH] label={lb} region={region_name} region_ch={region_ch} "
                    f"best_weight={best_w:.3f} best_thr={best_thr:.3f} "
                    f"mean_dice={best_score:.5f} elapsed={format_duration(time.time() - label_search_start)} "
                    f"({lb_idx}/{len(region_items)})",
                    flush=True,
                )
        else:
            for lb_idx, lb in enumerate(labels, start=1):
                label_search_start = time.time()
                best_w, best_thr, best_score = search_label_weight_threshold(
                    label=lb,
                    label_channel=label_channels[lb],
                    case_meta=case_meta,
                    prob_key=args.prob_key,
                    prob_spatial_order=args.prob_spatial_order,
                    min_voxels=min_voxels[lb],
                    keep_topk=keep_topk[lb],
                    weight_candidates=weight_candidates,
                    threshold_candidates=threshold_candidates,
                    progress_every=args.progress_every,
                )
                weights[lb], thresholds[lb] = best_w, best_thr
                print(
                    f"[SEARCH] label={lb} best_weight={best_w:.3f} best_thr={best_thr:.3f} "
                    f"mean_dice={best_score:.5f} elapsed={format_duration(time.time() - label_search_start)} "
                    f"({lb_idx}/{len(labels)})",
                    flush=True,
                )

    casewise_rows: List[Dict[str, object]] = []
    processed_case_ids: List[str] = []
    skipped_runtime_missing = 0

    fuse_start = time.time()
    for case_idx, meta in enumerate(case_meta, start=1):
        case_id = meta["case_id"]
        if (not meta["base_path"].is_file()) or (not meta["alc_path"].is_file()):
            msg = (
                f"[WARN] skip case {case_id}: missing npz at runtime "
                f"(base_exists={meta['base_path'].is_file()}, alc_exists={meta['alc_path'].is_file()})"
            )
            if args.strict_input_files:
                raise FileNotFoundError(msg)
            print(msg, flush=True)
            skipped_runtime_missing += 1
            continue
        ref_path = meta["gt_path"]
        if ref_path is None:
            ref_path = find_reference_nifti(case_id, args.baseline_prob_dir, args.alc_prob_dir)
            if ref_path is None:
                msg = f"[WARN] skip case {case_id}: cannot find reference NIfTI for spatial alignment."
                if args.strict_input_files:
                    raise FileNotFoundError(msg)
                print(msg, flush=True)
                continue
        ref_img = nib.load(str(ref_path))
        target_shape_xyz = tuple(int(x) for x in ref_img.shape[:3])

        probs_base_raw = load_npz_prob(meta["base_path"], args.prob_key)
        probs_alc_raw = load_npz_prob(meta["alc_path"], args.prob_key)
        probs_base = align_prob_spatial_axes(
            probs=probs_base_raw,
            target_shape_xyz=target_shape_xyz,
            prob_spatial_order=args.prob_spatial_order,
            case_id=case_id,
        )
        probs_alc = align_prob_spatial_axes(
            probs=probs_alc_raw,
            target_shape_xyz=target_shape_xyz,
            prob_spatial_order=args.prob_spatial_order,
            case_id=case_id,
        )
        if args.from_regions:
            fused_probs_to_save, fused_channel_names = fuse_region_probabilities(
                probs_base=probs_base,
                probs_alc=probs_alc,
                region_channels=region_channels,
                weights=weights,
            )
            seg = build_case_segmentation_from_regions_lowmem(
                probs_base=probs_base,
                probs_alc=probs_alc,
                region_channels=region_channels,
                weights=weights,
                thresholds=thresholds,
                min_voxels=min_voxels,
                keep_topk=keep_topk,
            )
        else:
            fused_probs_to_save, fused_channel_names = fuse_label_probabilities(
                probs_base=probs_base,
                probs_alc=probs_alc,
                labels=labels,
                label_channels=label_channels,
                weights=weights,
            )
            seg = build_case_segmentation_lowmem(
                probs_base=probs_base,
                probs_alc=probs_alc,
                labels=labels,
                label_channels=label_channels,
                weights=weights,
                thresholds=thresholds,
                min_voxels=min_voxels,
                keep_topk=keep_topk,
            )
        gt_path = meta["gt_path"]
        if gt_path is not None:
            gt_arr, ref = load_gt(gt_path)
            if gt_arr.shape != seg.shape:
                raise RuntimeError(f"GT shape mismatch for {case_id}: gt={gt_arr.shape} vs pred={seg.shape}")
            header = ref.header.copy()
            header.set_data_dtype(np.int16)
            out_img = nib.Nifti1Image(seg.astype(np.int16), ref.affine, header)
        else:
            header = ref_img.header.copy()
            header.set_data_dtype(np.int16)
            out_img = nib.Nifti1Image(seg.astype(np.int16), ref_img.affine, header)
        nib.save(out_img, str(pred_out_dir / f"{case_id}.nii.gz"))
        if args.save_fused_probabilities and fused_prob_out_dir is not None:
            np.savez_compressed(
                fused_prob_out_dir / f"{case_id}.npz",
                **{
                    args.fused_prob_key: fused_probs_to_save.astype(np.float32),
                    "channel_names": np.asarray(fused_channel_names, dtype="U16"),
                },
            )
        processed_case_ids.append(case_id)

        if gt_path is not None:
            row: Dict[str, object] = {"case_id": case_id}
            label_scores = []
            for lb in labels:
                d = dice(seg == lb, gt_arr == lb)
                row[f"dice_label_{lb}"] = d
                label_scores.append(d)
            row["dice_mean"] = float(np.mean(label_scores))
            casewise_rows.append(row)
        del probs_base_raw, probs_alc_raw, probs_base, probs_alc, fused_probs_to_save, seg
        if case_idx % args.progress_every == 0 or case_idx == len(case_meta):
            log_progress(
                prefix="[FUSE]",
                done=case_idx,
                total=len(case_meta),
                start_time=fuse_start,
                extra=f"saved={len(processed_case_ids)} skipped={skipped_runtime_missing}",
            )

    report: Dict[str, object] = {
        "labels": labels,
        "from_regions": bool(args.from_regions),
        "label_channels": {str(k): int(v) for k, v in label_channels.items()},
        "region_channels": {str(k): int(v) for k, v in region_channels.items()},
        "save_fused_probabilities": bool(args.save_fused_probabilities),
        "fused_prob_dir": str(fused_prob_out_dir) if fused_prob_out_dir is not None else None,
        "fused_prob_key": args.fused_prob_key,
        "weights": {str(k): float(v) for k, v in weights.items()},
        "thresholds": {str(k): float(v) for k, v in thresholds.items()},
        "min_voxels": {str(k): int(v) for k, v in min_voxels.items()},
        "keep_topk": {str(k): int(v) for k, v in keep_topk.items()},
        "num_cases_planned": len(case_ids),
        "num_cases_processed": len(processed_case_ids),
        "num_cases_skipped_runtime_missing": int(skipped_runtime_missing),
        "num_baseline_only_npz": len(baseline_only),
        "num_alc_only_npz": len(alc_only),
    }

    if args.gt_dir is not None:
        report["eval_summary"] = summarize_casewise_rows(casewise_rows, labels=labels)
        write_csv(args.output_dir / "casewise_dice.csv", casewise_rows)

    with (args.output_dir / "ensemble_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"[OK] predictions -> {pred_out_dir}", flush=True)
    if fused_prob_out_dir is not None:
        print(f"[OK] fused probabilities -> {fused_prob_out_dir}", flush=True)
    print(f"[OK] report -> {args.output_dir / 'ensemble_report.json'}", flush=True)
    if args.gt_dir is not None:
        print(f"[OK] casewise -> {args.output_dir / 'casewise_dice.csv'}", flush=True)
        print(f"[INFO] eval_summary: {report.get('eval_summary')}", flush=True)
    print(f"[DONE] total elapsed={format_duration(time.time() - overall_start)}", flush=True)


if __name__ == "__main__":
    main()
