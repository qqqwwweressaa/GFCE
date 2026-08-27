#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch


MODALITIES: List[Tuple[str, int]] = [("t1c", 0), ("t1n", 1), ("t2f", 2), ("t2w", 3)]


def log(msg: str) -> None:
    print(msg, flush=True)


def bootstrap_nnunet_package_layout(repo_root: Path) -> None:
    """
    Some local copies of nnUNet are pruned and miss __init__.py in package dirs.
    That breaks recursive class discovery in multiprocessing workers
    (for example DefaultPreprocessor cannot be resolved).
    This function restores empty __init__.py files where needed.
    """
    nnunet_pkg = repo_root / "nnunetv2"
    if not nnunet_pkg.is_dir():
        raise FileNotFoundError(f"nnUNet package root not found: {nnunet_pkg}")

    touched = 0
    for d in [nnunet_pkg] + [p for p in nnunet_pkg.rglob("*") if p.is_dir()]:
        init_py = d / "__init__.py"
        if not init_py.exists():
            init_py.write_text("", encoding="utf-8")
            touched += 1
    if touched > 0:
        log(f"[BOOTSTRAP] created missing __init__.py files: {touched}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="BraTS 2026 GFCE Docker inference entrypoint (Task 1-3 segmentation)."
    )
    parser.add_argument("input_dir", nargs="?", default="/input", help="Mounted input root (read-only).")
    parser.add_argument("output_dir", nargs="?", default="/output", help="Mounted output root (flat outputs).")

    # Model folders (must contain dataset.json / plans.json / fold_*/checkpoint_final.pth)
    parser.add_argument(
        "--baseline-model-dir",
        default="/workspace/models/baseline",
        help="Baseline nnUNet trained-model folder. If missing, script will auto-search under /workspace/models.",
    )
    parser.add_argument(
        "--gfce-model-dir",
        default="/workspace/models/gfce",
        help="GFCE nnUNet trained-model folder. If missing, script will auto-search under /workspace/models.",
    )
    parser.add_argument("--baseline-folds", default="all", help='Comma list, e.g. "0" or "0,1,2,3,4" or "all".')
    parser.add_argument("--gfce-folds", default="0", help='Comma list, e.g. "0" or "all".')
    parser.add_argument("--checkpoint-name", default="checkpoint_final.pth")
    parser.add_argument(
        "--auto-search-model-dir",
        action="store_true",
        help="If set, auto-search model folders under /workspace/models when explicit dirs are incomplete.",
    )

    # Inference speed/quality knobs
    parser.add_argument("--tile-step-size", type=float, default=0.5)
    parser.add_argument("--disable-tta", action="store_true", help="Disable mirroring TTA.")
    parser.add_argument("--num-proc-preprocess", type=int, default=2)
    parser.add_argument("--num-proc-export", type=int, default=2)

    # Fusion behavior
    parser.add_argument("--from-regions", dest="from_regions", action="store_true")
    parser.add_argument("--no-from-regions", dest="from_regions", action="store_false")
    parser.set_defaults(from_regions=True)
    parser.add_argument("--region-channels", default="WT:0,TC:1,ET:2,RC:3")
    parser.add_argument("--labels", default="1,2,3,4")
    parser.add_argument("--label-channels", default="")
    parser.add_argument("--prob-spatial-order", default="auto", choices=["auto", "xyz", "zyx"])
    parser.add_argument("--alc-weights", default="1:0.5,2:0.4,3:0.7,4:0.1")
    parser.add_argument("--thresholds", default="1:0.35,2:0.30,3:0.25,4:0.20")
    parser.add_argument("--min-voxels", default="1:0,2:0,3:6,4:8")
    parser.add_argument("--keep-topk", default="1:0,2:0,3:0,4:3")
    parser.add_argument("--progress-every", type=int, default=1)

    return parser.parse_args()


def parse_folds(raw: str) -> Tuple[str, ...]:
    tokens = [x.strip() for x in raw.split(",") if x.strip()]
    if not tokens:
        raise ValueError("Fold list is empty.")
    return tuple(tokens)


def ensure_model_dir(model_dir: Path, checkpoint_name: str) -> None:
    required_files = [model_dir / "dataset.json", model_dir / "plans.json"]
    for f in required_files:
        if not f.is_file():
            raise FileNotFoundError(
                f"Missing required file: {f}. "
                "Model dir must be a nnUNet trained model folder."
            )

    has_checkpoint = any((model_dir / f"fold_{k}" / checkpoint_name).is_file() for k in ["0", "1", "2", "3", "4", "all"])
    if not has_checkpoint:
        raise FileNotFoundError(
            f"No fold_*/{checkpoint_name} found under {model_dir}. "
            "Please place full nnUNet inference model files in this directory."
        )


def looks_like_model_dir(model_dir: Path, checkpoint_name: str) -> bool:
    if not model_dir.is_dir():
        return False
    if not (model_dir / "dataset.json").is_file():
        return False
    if not (model_dir / "plans.json").is_file():
        return False
    for fold_dir in model_dir.glob("fold_*"):
        if fold_dir.is_dir() and (fold_dir / checkpoint_name).is_file():
            return True
    return False


def auto_find_model_dir(models_root: Path, checkpoint_name: str, prefer_keywords: List[str]) -> Optional[Path]:
    if not models_root.is_dir():
        return None
    candidates: List[Path] = []
    for p in models_root.rglob("*"):
        if looks_like_model_dir(p, checkpoint_name):
            candidates.append(p)
    if not candidates:
        return None

    # Prefer keyword-matched paths first (for local folders with custom names).
    lowered_keywords = [k.lower() for k in prefer_keywords if k.strip()]
    scored: List[Tuple[int, int, str, Path]] = []
    for c in candidates:
        lc = str(c).lower()
        kw_score = 0
        for kw in lowered_keywords:
            if kw in lc:
                kw_score += 1
        # sort by keyword score desc, path depth asc, lexical asc
        depth = len(c.parts)
        scored.append((-kw_score, depth, str(c), c))
    scored.sort()
    return scored[0][3]


def resolve_model_dir(explicit_dir: Path, models_root: Path, checkpoint_name: str, role: str) -> Path:
    if looks_like_model_dir(explicit_dir, checkpoint_name):
        return explicit_dir

    if explicit_dir.exists() and explicit_dir.is_dir():
        # Directory exists but not complete nnUNet model folder.
        log(
            f"[WARN] {role} dir exists but incomplete: {explicit_dir}. "
            f"Will try auto-search under {models_root}."
        )

    keywords = [role, "baseline" if role == "baseline" else "gfce", "alc", "step2"]
    found = auto_find_model_dir(models_root=models_root, checkpoint_name=checkpoint_name, prefer_keywords=keywords)
    if found is not None:
        log(f"[MODEL] auto-detected {role} model dir: {found}")
        return found

    raise FileNotFoundError(
        f"Cannot resolve {role} model dir.\n"
        f"Given path: {explicit_dir}\n"
        f"Searched root: {models_root}\n"
        f"Expected a folder containing dataset.json, plans.json, and fold_*/{checkpoint_name}."
    )


def discover_cases(input_dir: Path) -> List[Path]:
    case_dirs = [p for p in sorted(input_dir.iterdir()) if p.is_dir()]
    if case_dirs:
        return case_dirs
    raise RuntimeError(
        f"No case folders found in {input_dir}. "
        "BraTS container mode expects one folder per case under /input."
    )


def list_nifti_files(case_dir: Path) -> List[Path]:
    files = []
    for p in case_dir.rglob("*"):
        if p.is_file() and (str(p).lower().endswith(".nii.gz") or str(p).lower().endswith(".nii")):
            files.append(p)
    return sorted(files)


def pick_modality_file(nifti_files: List[Path], modality: str) -> Path:
    key = modality.lower()
    strong_hits: List[Path] = []
    weak_hits: List[Path] = []

    for p in nifti_files:
        name = p.name.lower()
        if name.endswith(f"-{key}.nii.gz") or name.endswith(f"-{key}.nii"):
            strong_hits.append(p)
            continue
        if name.endswith(f"_{key}.nii.gz") or name.endswith(f"_{key}.nii"):
            strong_hits.append(p)
            continue
        if key in name:
            weak_hits.append(p)

    candidates = strong_hits if strong_hits else weak_hits
    if not candidates:
        raise FileNotFoundError(f"Cannot find modality '{modality}' in case files.")
    if len(candidates) > 1:
        candidates = sorted(candidates, key=lambda x: (len(str(x)), str(x)))
    return candidates[0]


def prepare_imagests(input_dir: Path, images_ts_dir: Path) -> List[str]:
    images_ts_dir.mkdir(parents=True, exist_ok=True)
    case_dirs = discover_cases(input_dir)
    case_ids: List[str] = []

    for idx, case_dir in enumerate(case_dirs, start=1):
        case_id = case_dir.name
        nifti_files = list_nifti_files(case_dir)
        if not nifti_files:
            raise RuntimeError(f"Case {case_id}: no NIfTI files found.")

        selected: Dict[int, Path] = {}
        for mod_name, mod_idx in MODALITIES:
            selected[mod_idx] = pick_modality_file(nifti_files, mod_name)

        for mod_idx, src in selected.items():
            dst = images_ts_dir / f"{case_id}_{mod_idx:04d}.nii.gz"
            shutil.copy2(src, dst)

        case_ids.append(case_id)
        log(f"[INPUT] {idx}/{len(case_dirs)} prepared case={case_id}")

    return case_ids


def run_predict(
    model_dir: Path,
    folds: Tuple[str, ...],
    checkpoint_name: str,
    input_images_ts: Path,
    output_dir: Path,
    tile_step_size: float,
    use_tta: bool,
    num_proc_preprocess: int,
    num_proc_export: int,
    model_tag: str,
) -> None:
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        log("[WARN] CUDA not available, fallback to CPU. This may be slow.")

    predictor = nnUNetPredictor(
        tile_step_size=tile_step_size,
        use_gaussian=True,
        use_mirroring=use_tta,
        perform_everything_on_device=(device.type == "cuda"),
        device=device,
        verbose=False,
        verbose_preprocessing=False,
        allow_tqdm=True,
    )
    log(f"[PRED][{model_tag}] initialize model from {model_dir}")
    predictor.initialize_from_trained_model_folder(
        model_training_output_dir=str(model_dir),
        use_folds=folds,
        checkpoint_name=checkpoint_name,
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    log(f"[PRED][{model_tag}] running prediction, save_probabilities=True")
    start = time.time()
    predictor.predict_from_files(
        list_of_lists_or_source_folder=str(input_images_ts),
        output_folder_or_list_of_truncated_output_files=str(output_dir),
        save_probabilities=True,
        overwrite=True,
        num_processes_preprocessing=max(1, int(num_proc_preprocess)),
        num_processes_segmentation_export=max(1, int(num_proc_export)),
    )
    log(f"[PRED][{model_tag}] done in {time.time() - start:.1f}s")


def run_fusion(args: argparse.Namespace, baseline_pred_dir: Path, gfce_pred_dir: Path, fusion_out_dir: Path) -> None:
    fusion_script = Path("/workspace/scripts/classwise_ensemble_search.py")
    if not fusion_script.is_file():
        raise FileNotFoundError(f"Fusion script not found: {fusion_script}")

    cmd = [
        sys.executable,
        str(fusion_script),
        "--baseline-prob-dir",
        str(baseline_pred_dir),
        "--alc-prob-dir",
        str(gfce_pred_dir),
        "--output-dir",
        str(fusion_out_dir),
        "--labels",
        args.labels,
        "--label-channels",
        args.label_channels,
        "--prob-spatial-order",
        args.prob_spatial_order,
        "--alc-weights",
        args.alc_weights,
        "--thresholds",
        args.thresholds,
        "--min-voxels",
        args.min_voxels,
        "--keep-topk",
        args.keep_topk,
        "--progress-every",
        str(max(1, int(args.progress_every))),
    ]
    if args.from_regions:
        cmd += ["--from-regions", "--region-channels", args.region_channels]

    log("[FUSE] running class-wise fusion")
    subprocess.run(cmd, check=True)
    log("[FUSE] fusion completed")


def export_outputs(case_ids: List[str], fusion_out_dir: Path, output_dir: Path) -> None:
    pred_dir = fusion_out_dir / "predictions"
    if not pred_dir.is_dir():
        raise RuntimeError(f"Fusion output missing predictions dir: {pred_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    missing: List[str] = []
    for case_id in case_ids:
        src = pred_dir / f"{case_id}.nii.gz"
        if not src.is_file():
            missing.append(case_id)
            continue
        dst = output_dir / f"{case_id}.nii.gz"
        shutil.copy2(src, dst)

    if missing:
        raise RuntimeError(f"Missing fused outputs for {len(missing)} case(s): {missing[:10]}")

    # Keep /output flat and only final segmentations.
    for p in output_dir.iterdir():
        if p.is_file() and not p.name.lower().endswith(".nii.gz"):
            p.unlink(missing_ok=True)
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)

    log(f"[OUTPUT] wrote {len(case_ids)} files to {output_dir}")


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    baseline_model_dir = Path(args.baseline_model_dir).resolve()
    gfce_model_dir = Path(args.gfce_model_dir).resolve()
    models_root = Path("/workspace/models").resolve()
    nnunet_repo_root = Path("/workspace/models/nnUNet-master").resolve()

    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input dir not found: {input_dir}")
    bootstrap_nnunet_package_layout(nnunet_repo_root)
    if args.auto_search_model_dir:
        baseline_model_dir = resolve_model_dir(
            explicit_dir=baseline_model_dir,
            models_root=models_root,
            checkpoint_name=args.checkpoint_name,
            role="baseline",
        )
        gfce_model_dir = resolve_model_dir(
            explicit_dir=gfce_model_dir,
            models_root=models_root,
            checkpoint_name=args.checkpoint_name,
            role="gfce",
        )
    ensure_model_dir(baseline_model_dir, args.checkpoint_name)
    ensure_model_dir(gfce_model_dir, args.checkpoint_name)

    baseline_folds = parse_folds(args.baseline_folds)
    gfce_folds = parse_folds(args.gfce_folds)

    log(f"[START] input={input_dir} output={output_dir}")
    log(f"[MODEL] baseline={baseline_model_dir} folds={baseline_folds}")
    log(f"[MODEL] gfce={gfce_model_dir} folds={gfce_folds}")

    with tempfile.TemporaryDirectory(prefix="gfce_runtime_", dir="/workspace/tmp") as tmp_root:
        tmp_root_path = Path(tmp_root)
        images_ts_dir = tmp_root_path / "imagesTs"
        pred_base_dir = tmp_root_path / "pred_baseline"
        pred_gfce_dir = tmp_root_path / "pred_gfce"
        fusion_out_dir = tmp_root_path / "fusion_out"

        prep_start = time.time()
        case_ids = prepare_imagests(input_dir=input_dir, images_ts_dir=images_ts_dir)
        log(f"[INPUT] prepared {len(case_ids)} cases in {time.time() - prep_start:.1f}s")

        run_predict(
            model_dir=baseline_model_dir,
            folds=baseline_folds,
            checkpoint_name=args.checkpoint_name,
            input_images_ts=images_ts_dir,
            output_dir=pred_base_dir,
            tile_step_size=args.tile_step_size,
            use_tta=(not args.disable_tta),
            num_proc_preprocess=args.num_proc_preprocess,
            num_proc_export=args.num_proc_export,
            model_tag="baseline",
        )
        run_predict(
            model_dir=gfce_model_dir,
            folds=gfce_folds,
            checkpoint_name=args.checkpoint_name,
            input_images_ts=images_ts_dir,
            output_dir=pred_gfce_dir,
            tile_step_size=args.tile_step_size,
            use_tta=(not args.disable_tta),
            num_proc_preprocess=args.num_proc_preprocess,
            num_proc_export=args.num_proc_export,
            model_tag="gfce",
        )
        run_fusion(args=args, baseline_pred_dir=pred_base_dir, gfce_pred_dir=pred_gfce_dir, fusion_out_dir=fusion_out_dir)
        export_outputs(case_ids=case_ids, fusion_out_dir=fusion_out_dir, output_dir=output_dir)

    log("[DONE] run_model.py finished successfully.")


if __name__ == "__main__":
    main()
