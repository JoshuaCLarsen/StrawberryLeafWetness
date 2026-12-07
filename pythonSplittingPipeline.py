from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
IMAGE_FILENAME_PATTERN = re.compile(
    r"^\d{4}-\d{2}-\d{2}_\d{2}_\d{2}_\d{2}(?:\.[^.]+)?$",
    re.IGNORECASE,
)
CROP_SIZE = 224
SAMPLES_PER_CLASS = 1000
SPLIT_RATIOS = {"Training": 0.70, "Validation": 0.15, "Holdout": 0.15}
CLASS_LABELS = ("Dew", "Dry")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactively generate dew/dry 224x224 training subimages.")
    parser.add_argument("--image-list", type=Path, default=Path("image_paths.txt"),
                        help="Text file containing one source image directory per line.")
    parser.add_argument("--output", type=Path, default=Path("TrainingData"),
                        help="Root directory for generated datasets.")
    parser.add_argument("--state", type=Path, default=Path("splitting_state.json"),
                        help="Persistent JSON file used to retire source images.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Seed used for reproducible source-image split assignment.")
    parser.add_argument("--reset", action="store_true",
                        help="Clear all generated crops and reset the persistent state.")
    parser.add_argument("--yes", action="store_true",
                        help="Skip the confirmation prompt for --reset.")
    return parser.parse_args()


def load_image_list(path: Path) -> list[Path]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Image list not found: {path}. Add one source image directory per line.")

    resolved: set[Path] = set()
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        line = line.strip('"').strip("'")
        directory = Path(line).expanduser()
        if not directory.is_absolute():
            directory = (path.parent / directory).resolve()

        if not directory.is_dir():
            print(f"Warning: image directory not found: {directory}", file=sys.stderr)
            continue

        for image_path in directory.iterdir():
            if not image_path.is_file():
                continue
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            if not IMAGE_FILENAME_PATTERN.fullmatch(image_path.name):
                continue
            resolved.add(image_path.resolve())

    if not resolved:
        raise RuntimeError(
            f"No matching source images were found from directories listed in {path}."
        )

    return sorted(resolved)[:1000]


def load_state(path: Path) -> dict:
    if not path.is_file():
        return {"image_splits": {}, "retired_images": [], "counts": {}}

    with path.open("r", encoding="utf-8") as state_file:
        state = json.load(state_file)

    state.setdefault("image_splits", {})
    state.setdefault("retired_images", [])
    state.setdefault("counts", {})
    return state


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")

    with temporary_path.open("w", encoding="utf-8") as state_file:
        json.dump(state, state_file, indent=2, sort_keys=True)
        state_file.flush()
        os.fsync(state_file.fileno())

    last_error: PermissionError | None = None
    for attempt in range(5):
        try:
            os.replace(temporary_path, path)
            return
        except PermissionError as error:
            last_error = error
            if attempt < 4:
                time.sleep(0.1 * (attempt + 1))

    if last_error is not None:
        raise PermissionError(
            f"Could not replace state file {path}. Close applications that may have it open."
        ) from last_error


def reset_collected_data(output_root: Path, state_path: Path, confirmed: bool) -> bool:
    crop_files = sorted(
        crop_file
        for split_name in SPLIT_RATIO_NAMES
        for label in CLASS_LABELS
        for crop_file in (output_root / split_name / label).glob("*.png")
        if crop_file.is_file()
    )

    if not crop_files:
        print("No generated crop files found.")
    else:
        print(f"This will permanently delete {len(crop_files)} generated crop PNG files.")

    if not confirmed:
        response = input("Continue with a fresh reset? [y/N]: ").strip().lower()
        if response not in {"y", "yes"}:
            print("Reset cancelled.")
            return False

    for crop_file in crop_files:
        crop_file.unlink()

    create_output_directories(output_root)
    fresh_state = {"image_splits": {}, "retired_images": [], "counts": {}}
    save_state(state_path, fresh_state)

    for temporary_file in state_path.parent.glob(f".{state_path.name}.*.tmp"):
        if temporary_file.is_file():
            temporary_file.unlink()

    print(f"Reset complete. State cleared at {state_path}.")
    return True


def initialize_counts() -> dict[str, dict[str, dict[str, int]]]:
    return {
        split_name: {
            label: {"count": 0}
            for label in CLASS_LABELS
        }
        for split_name in SPLIT_RATIO_NAMES
    }


SPLIT_RATIO_NAMES = tuple(SPLIT_RATIOS)


def get_split_counts(state: dict, output_root: Path) -> dict[str, dict[str, dict[str, int]]]:
    counts = initialize_counts()
    persisted = state.get("counts", {})
    for split_name in SPLIT_RATIO_NAMES:
        for label in CLASS_LABELS:
            folder = output_root / split_name / label
            disk_count = sum(1 for file in folder.glob("*.png") if file.is_file())
            counts[split_name][label]["count"] = disk_count
    return counts


def safe_crop(image: np.ndarray, center_x: int, center_y: int) -> tuple[np.ndarray, int, int]:
    height, width = image.shape[:2]
    left = int(np.clip(center_x - CROP_SIZE // 2, 0, max(0, width - CROP_SIZE)))
    top = int(np.clip(center_y - CROP_SIZE // 2, 0, max(0, height - CROP_SIZE)))
    return image[top:top + CROP_SIZE, left:left + CROP_SIZE].copy(), left, top


def split_name_for_image(
    image_path: Path,
    state: dict,
    randomizer: random.Random,
) -> str:
    key = str(image_path.resolve())
    if key in state["image_splits"]:
        return state["image_splits"][key]

    choice = randomizer.choices(
        population=SPLIT_RATIO_NAMES,
        weights=[SPLIT_RATIOS[name] for name in SPLIT_RATIO_NAMES],
        k=1,
    )[0]
    state["image_splits"][key] = choice
    return choice


def get_available_images(image_paths: Iterable[Path], state: dict) -> list[Path]:
    retired = set(state["retired_images"])
    return [path for path in image_paths if str(path.resolve()) not in retired]


def create_output_directories(output_root: Path) -> None:
    for split_name in SPLIT_RATIO_NAMES:
        for label in CLASS_LABELS:
            (output_root / split_name / label).mkdir(parents=True, exist_ok=True)


def all_class_targets_reached(counts: dict) -> bool:
    return not get_missing_targets(counts)


def get_missing_targets(counts: dict) -> list[str]:
    missing: list[str] = []
    for split_name in SPLIT_RATIO_NAMES:
        target = round(SAMPLES_PER_CLASS * SPLIT_RATIOS[split_name])
        for label in CLASS_LABELS:
            count = counts[split_name][label]["count"]
            if count < target:
                missing.append(f"{split_name}/{label}: {count}/{target}")
    return missing


def save_crop(
    image: np.ndarray,
    center_x: int,
    center_y: int,
    original_path: Path,
    label: str,
    split_name: str,
    count: int,
    output_root: Path,
) -> bool:
    crop, left, top = safe_crop(image, center_x, center_y)
    if crop.shape[:2] != (CROP_SIZE, CROP_SIZE):
        return False

    destination = output_root / split_name / label
    filename = f"{original_path.stem}_x{center_x}_y{center_y}_{count + 1:04d}.png"
    return cv2.imwrite(str(destination / filename), crop)


def print_status(counts: dict) -> None:
    print("\nClass and split counts:")
    for split_name in SPLIT_RATIO_NAMES:
        target = round(SAMPLES_PER_CLASS * SPLIT_RATIOS[split_name])
        dew_count = counts[split_name]["Dew"]["count"]
        dry_count = counts[split_name]["Dry"]["count"]
        print(f"  {split_name:10s}: dew {dew_count:4d}/{target:4d}, "
              f"dry {dry_count:4d}/{target:4d}")


def main() -> int:
    args = parse_args()

    if args.reset:
        return 0 if reset_collected_data(args.output, args.state, args.yes) else 1

    create_output_directories(args.output)

    try:
        image_paths = load_image_list(args.image_list)
        state = load_state(args.state)
    except (FileNotFoundError, RuntimeError, json.JSONDecodeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    counts = get_split_counts(state, args.output)
    randomizer = random.Random(args.seed)
    available_images = get_available_images(image_paths, state)
    randomizer.shuffle(available_images)

    print_status(counts)

    missing_targets = get_missing_targets(counts)
    if not missing_targets:
        print("All target samples have already been collected.")
        return 0

    print("Remaining targets:")
    for remaining in missing_targets:
        print(f"  {remaining}")

    window_name = "Leaf Wetness Labeler"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    active_label = "Dew"

    for image_path in available_images:
        split_name = split_name_for_image(image_path, state, randomizer)
        save_state(args.state, state)

        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Could not read image: {image_path}")
            continue

        display = image.copy()
        cv2.putText(display,
                    f"W: dew  D: dry  U: undo  R: retire  N: next  Q: quit",
                    (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2,
                    cv2.LINE_AA)
        cv2.putText(display, f"Mode: {active_label.upper()}  Split: {split_name}",
                    (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2,
                    cv2.LINE_AA)

        cv2.imshow(window_name, display)
        image_undos: list[tuple[str, Path, int, int]] = []

        def on_mouse(event: int, x: int, y: int, _flags: int, _userdata: object) -> None:
            nonlocal active_label
            if event != cv2.EVENT_LBUTTONDOWN:
                return

            split_target = round(SAMPLES_PER_CLASS * SPLIT_RATIOS[split_name])
            if counts[split_name][active_label]["count"] >= split_target:
                print(f"{split_name}/{active_label} target is full.")
                return

            count = counts[split_name][active_label]["count"]
            if save_crop(image, x, y, image_path, active_label, split_name,
                         count, args.output):
                counts[split_name][active_label]["count"] = count + 1
                state["counts"] = counts
                save_state(args.state, state)

                destination = args.output / split_name / active_label
                filename = f"{image_path.stem}_x{x}_y{y}_{count + 1:04d}.png"
                image_undos.append((active_label, destination / filename, x, y))

                cv2.circle(display, (x, y), 5, (0, 255, 0), -1)
                cv2.putText(display, f"{active_label.upper()}", (x + 8, y - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2,
                            cv2.LINE_AA)
                cv2.imshow(window_name, display)
                print_status(counts)

                if all_class_targets_reached(counts):
                    print("All subfolders reached their targets. Close or press Q to finish.")
                else:
                    print("Remaining targets:")
                    for remaining in get_missing_targets(counts):
                        print(f"  {remaining}")

        cv2.setMouseCallback(window_name, on_mouse)

        while True:
            key = cv2.waitKey(20) & 0xFF
            if key == ord("w"):
                active_label = "Dew"
            elif key == ord("d"):
                active_label = "Dry"
            elif key == ord("u"):
                if not image_undos:
                    print("Nothing to undo for this image.")
                else:
                    label, saved_path, _x, _y = image_undos.pop()
                    if saved_path.is_file():
                        saved_path.unlink()
                        counts[split_name][label]["count"] -= 1
                        state["counts"] = counts
                        save_state(args.state, state)

                        display = image.copy()
                        cv2.putText(display,
                                    f"W: dew  D: dry  U: undo  R: retire  N: next  Q: quit",
                                    (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                                    (0, 255, 255), 2, cv2.LINE_AA)
                        for undo_label, _undo_path, undo_x, undo_y in image_undos:
                            cv2.circle(display, (undo_x, undo_y), 5, (0, 255, 0), -1)
                            cv2.putText(display, undo_label.upper(),
                                        (undo_x + 8, undo_y - 8),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                        (0, 255, 0), 2, cv2.LINE_AA)
                        cv2.imshow(window_name, display)
                        print_status(counts)
            elif key == ord("r"):
                retired = str(image_path.resolve())
                if retired not in state["retired_images"]:
                    state["retired_images"].append(retired)
                    save_state(args.state, state)
                print(f"Retired: {image_path}")
                break
            elif key == ord("n"):
                retired = str(image_path.resolve())
                if retired not in state["retired_images"]:
                    state["retired_images"].append(retired)
                    save_state(args.state, state)
                print(f"Retired: {image_path}")
                break
            elif key == ord("q"):
                cv2.destroyAllWindows()
                return 0

            cv2.putText(display, f"Mode: {active_label.upper()}  Split: {split_name}",
                        (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (0, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(window_name, display)

            if all_class_targets_reached(counts):
                break

    cv2.destroyAllWindows()
    print("Finished available source images or reached all targets.")
    print_status(counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
