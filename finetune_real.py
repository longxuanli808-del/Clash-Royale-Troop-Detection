"""Fine-tune both synthetic-data checkpoints on the same real gameplay images."""

import argparse
import csv
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT = PROJECT_ROOT / "output"
REAL_DATA = OUTPUT / "real_yolo"
RUNS = PROJECT_ROOT / "runs"
DEFAULT_RUN_DIR = RUNS / "real_finetune"
SEED = 543
EVAL_SETTINGS = {"device": 0, "imgsz": 640, "batch": 16, "workers": 2}


def read_split(name: str) -> tuple[set[str], int]:
    """Get the video groups assigned to an existing real holdout split."""
    manifest = REAL_DATA / f"real_{name}.txt"
    image_root = (REAL_DATA / "images").resolve()
    images = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        image = (manifest.parent / line.strip()).resolve()
        relative = image.relative_to(image_root)
        if len(relative.parts) < 2 or image in images:
            raise ValueError(f"Invalid or duplicate image in {manifest}: {line}")
        label = REAL_DATA / "labels" / relative.with_suffix(".txt")
        if not image.is_file() or not label.is_file():
            raise FileNotFoundError(f"Missing image or label for {image}")
        images.add(image)

    if not images:
        raise ValueError(f"No images listed in {manifest}")
    return {image.relative_to(image_root).parts[0] for image in images}, len(images)


def select_training_images(negative_count: int) -> list[Path]:
    val_sources, val_count = read_split("val")
    test_sources, test_count = read_split("test")
    if val_sources & test_sources:
        raise ValueError("A source video appears in both real validation and test splits.")

    image_root = REAL_DATA / "images"
    held_out = val_sources | test_sources
    positives = []
    negatives = []
    for source in sorted(image_root.iterdir()):
        if not source.is_dir() or source.name in held_out:
            continue
        for image in sorted(source.rglob("*.jpg")):
            label = REAL_DATA / "labels" / image.relative_to(image_root).with_suffix(".txt")
            if label.read_text(encoding="utf-8").strip():
                positives.append(image)
            else:
                negatives.append(image)

    if not positives:
        raise ValueError("No labeled training images found outside the held-out video groups.")
    if not 0 <= negative_count <= len(negatives):
        raise ValueError(f"--negatives must be between 0 and {len(negatives)}.")

    print(f"Real training: {len(positives):,} positive images and {negative_count:,} negatives", flush=True)
    print(f"Real validation: {val_count:,} images. Real test: {test_count:,} images.", flush=True)
    return sorted(positives + random.Random(SEED).sample(negatives, negative_count))


def train(run_dir: Path, images: list[Path], epochs: int) -> None:
    import yaml
    from ultralytics import YOLO

    original = {group: RUNS / group / "weights" / "best.pt" for group in ("baseline", "filtered")}
    for checkpoint in original.values():
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing original checkpoint: {checkpoint}")

    baseline_config = yaml.safe_load((OUTPUT / "baseline.yaml").read_text(encoding="utf-8"))
    filtered_config = yaml.safe_load((OUTPUT / "filtered.yaml").read_text(encoding="utf-8"))
    if baseline_config["names"] != filtered_config["names"]:
        raise ValueError("Baseline and filtered dataset configs have different class names or IDs.")

    # Keep the manifest and config beside the results for this particular experiment.
    run_dir.mkdir(parents=True)
    manifest = run_dir / "real_train.txt"
    manifest.write_text("\n".join(map(str, images)) + "\n", encoding="utf-8")
    config = run_dir / "real_data.yaml"
    config.write_text(yaml.safe_dump({
        "path": str(REAL_DATA),
        "train": str(manifest),
        "val": "real_val.txt",
        "test": "real_test.txt",
        "names": baseline_config["names"],
    }, sort_keys=False), encoding="utf-8")

    finetuned = {}
    for group, checkpoint in original.items():
        name = f"{group}_finetuned"
        model = YOLO(str(checkpoint))
        model.train(
            data=str(config),
            epochs=epochs,
            optimizer="AdamW",
            lr0=0.0003,
            seed=SEED,
            mosaic=0.0,
            split="val",
            project=str(run_dir),
            name=name,
            **EVAL_SETTINGS,
        )
        best = Path(model.trainer.best).resolve()
        if not best.is_file():
            raise FileNotFoundError(f"Missing fine-tuned checkpoint: {best}")
        finetuned[name] = best

    checkpoints = original | finetuned
    (run_dir / "checkpoints.json").write_text(json.dumps({
        name: str(path) for name, path in checkpoints.items()
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Both fine-tuned checkpoints are ready. Experiment: {run_dir}")


def test(run_dir: Path) -> None:
    from ultralytics import YOLO

    checkpoints = json.loads((run_dir / "checkpoints.json").read_text(encoding="utf-8"))
    config = run_dir / "real_data.yaml"
    for path in (*map(Path, checkpoints.values()), config):
        if not path.is_file():
            raise FileNotFoundError(f"Missing evaluation input: {path}")

    results = []
    for name, checkpoint in checkpoints.items():
        metrics = YOLO(checkpoint).val(
            data=str(config),
            split="test",
            plots=True,
            project=str(run_dir / "test"),
            name=name,
            **EVAL_SETTINGS,
        )
        box = metrics.box
        ap50_by_class = dict(zip(box.ap_class_index, box.ap50, strict=True))
        results.append({
            "model": name,
            "mAP50": float(box.map50),
            "mAP50-95": float(box.map),
            **{f"{class_name}_AP50": float(ap50_by_class.get(class_id, 0.0))
               for class_id, class_name in sorted(metrics.names.items())},
        })

    with TemporaryDirectory(dir=run_dir) as temp_dir:
        summary = Path(temp_dir) / "test_results.csv"
        with summary.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        summary.replace(run_dir / summary.name)
    for row in results:
        print(f"{row['model']}: mAP50 {row['mAP50']:.2%}, mAP50-95 {row['mAP50-95']:.2%}")
    print(f"Test results: {run_dir / 'test_results.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    check_parser = commands.add_parser("check", help="Count and check the three real data splits")
    train_parser = commands.add_parser("train", help="Fine-tune baseline and filtered checkpoints")
    test_parser = commands.add_parser("test", help="Evaluate all four checkpoints on the real test split")
    for command in (check_parser, train_parser):
        command.add_argument("--negatives", type=int, default=0, help="Number of optional empty-label images")
    for command in (train_parser, test_parser):
        command.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR, help="Experiment directory")
    train_parser.add_argument("--epochs", type=int, default=20, help="Fine-tuning epochs per model")
    args = parser.parse_args()

    try:
        if args.action == "test":
            test((PROJECT_ROOT / args.run_dir).resolve())
        else:
            images = select_training_images(args.negatives)
            if args.action == "train":
                if args.epochs < 1:
                    raise ValueError("--epochs must be at least 1.")
                run_dir = (PROJECT_ROOT / args.run_dir).resolve()
                if run_dir.exists():
                    raise FileExistsError(f"{run_dir} already exists. Choose a fresh --run-dir for training.")
                train(run_dir, images, args.epochs)
    except (OSError, ValueError, ModuleNotFoundError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
