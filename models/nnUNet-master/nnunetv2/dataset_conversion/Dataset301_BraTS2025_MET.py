import argparse
import os
import shutil
from pathlib import Path
from typing import Dict, Iterable, Tuple

from batchgenerators.utilities.file_and_folder_operations import maybe_mkdir_p

from nnunetv2.dataset_conversion.generate_dataset_json import generate_dataset_json
from nnunetv2.paths import nnUNet_raw


MODALITY_TO_CHANNEL_SUFFIX = {
    "t1c": "0000",
    "t1n": "0001",
    "t2f": "0002",
    "t2w": "0003",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert BraTS 2025/2026 MET training data to nnUNet_raw format."
    )
    parser.add_argument(
        "--source-dir",
        type=str,
        required=True,
        help="Path to the extracted BraTS-MET training directory.",
    )
    parser.add_argument(
        "--dataset-id",
        type=int,
        default=301,
        help="nnU-Net dataset id. Default: 301.",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="BraTS2025MET",
        help="nnU-Net dataset suffix. Final folder will be DatasetXXX_<dataset-name>.",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default=None,
        help="Optional override for nnUNet_raw. Defaults to nnUNet_raw env/path from nnUNet.",
    )
    parser.add_argument(
        "--label-mode",
        type=str,
        default="regions",
        choices=("regions", "raw"),
        help="Use region-based labels (WT/TC/ET/RC) or raw labels (NETC/SNFH/ET/RC).",
    )
    parser.add_argument(
        "--file-op",
        type=str,
        default="copy",
        choices=("copy", "symlink"),
        help="Copy files or create symlinks into nnUNet_raw. Default: copy.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing files in the target dataset folder.",
    )
    return parser.parse_args()


def get_output_base(dataset_id: int, dataset_name: str, output_root: str = None) -> Path:
    base_root = output_root if output_root is not None else nnUNet_raw
    if base_root is None:
        raise RuntimeError(
            "nnUNet_raw is not configured. Set the nnUNet_raw environment variable or use --output-root."
        )
    return Path(base_root) / f"Dataset{dataset_id:03d}_{dataset_name}"


def list_case_dirs(source_dir: Path) -> Iterable[Path]:
    return sorted([p for p in source_dir.iterdir() if p.is_dir() and p.name.startswith("BraTS-MET-")])


def expected_case_files(case_dir: Path) -> Dict[str, Path]:
    case_id = case_dir.name
    files = {m: case_dir / f"{case_id}-{m}.nii.gz" for m in MODALITY_TO_CHANNEL_SUFFIX}
    files["seg"] = case_dir / f"{case_id}-seg.nii.gz"
    return files


def ensure_case_complete(case_dir: Path) -> Dict[str, Path]:
    files = expected_case_files(case_dir)
    missing = [name for name, path in files.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Case {case_dir.name} is missing files: {missing}")
    return files


def transfer_file(src: Path, dst: Path, file_op: str, overwrite: bool) -> None:
    if dst.exists() or dst.is_symlink():
        if not overwrite:
            return
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        else:
            raise RuntimeError(f"Target exists and is not a file: {dst}")

    if file_op == "copy":
        shutil.copy2(src, dst)
    elif file_op == "symlink":
        os.symlink(src, dst)
    else:
        raise ValueError(f"Unsupported file operation: {file_op}")


def get_label_definition(label_mode: str) -> Tuple[Dict[str, object], Tuple[int, ...] | None]:
    if label_mode == "regions":
        labels = {
            "background": 0,
            "WT": (1, 2, 3, 4),
            "TC": (1, 3, 4),
            "ET": 3,
            "RC": 4,
        }
        regions_class_order = (2, 1, 3, 4)
    else:
        labels = {
            "background": 0,
            "NETC": 1,
            "SNFH": 2,
            "ET": 3,
            "RC": 4,
        }
        regions_class_order = None
    return labels, regions_class_order


def convert_dataset(
    source_dir: Path,
    output_base: Path,
    label_mode: str,
    file_op: str,
    overwrite: bool,
) -> int:
    images_tr = output_base / "imagesTr"
    labels_tr = output_base / "labelsTr"
    maybe_mkdir_p(str(images_tr))
    maybe_mkdir_p(str(labels_tr))

    case_dirs = list(list_case_dirs(source_dir))
    if not case_dirs:
        raise RuntimeError(f"No BraTS-MET case folders found in {source_dir}")

    for case_dir in case_dirs:
        case_files = ensure_case_complete(case_dir)
        case_id = case_dir.name

        for modality, channel_suffix in MODALITY_TO_CHANNEL_SUFFIX.items():
            target = images_tr / f"{case_id}_{channel_suffix}.nii.gz"
            transfer_file(case_files[modality], target, file_op=file_op, overwrite=overwrite)

        seg_target = labels_tr / f"{case_id}.nii.gz"
        transfer_file(case_files["seg"], seg_target, file_op=file_op, overwrite=overwrite)

    labels, regions_class_order = get_label_definition(label_mode)
    generate_dataset_json(
        str(output_base),
        channel_names={
            0: "t1c",
            1: "t1n",
            2: "t2f",
            3: "t2w",
        },
        labels=labels,
        num_training_cases=len(case_dirs),
        file_ending=".nii.gz",
        regions_class_order=regions_class_order,
        dataset_name=output_base.name,
        reference="BraTS 2025/2026 MET Task 1",
        license="See BraTS challenge terms",
        description=(
            "Converted from BraTS-MET raw folders. "
            f"label_mode={label_mode}, file_op={file_op}. "
            "Raw labels are 1=NETC, 2=SNFH, 3=ET, 4=RC."
        ),
    )
    return len(case_dirs)


def main() -> None:
    args = parse_args()
    source_dir = Path(args.source_dir)
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {source_dir}")

    output_base = get_output_base(args.dataset_id, args.dataset_name, args.output_root)
    num_cases = convert_dataset(
        source_dir=source_dir,
        output_base=output_base,
        label_mode=args.label_mode,
        file_op=args.file_op,
        overwrite=args.overwrite,
    )
    print(f"Converted {num_cases} cases into: {output_base}")
    print(f"label_mode={args.label_mode}, file_op={args.file_op}")


if __name__ == "__main__":
    main()
