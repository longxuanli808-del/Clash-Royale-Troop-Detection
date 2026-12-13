import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory, mkdtemp

from PIL import Image

from troop_labels import CLASS_IDS, CLASSES, label_preview


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = PROJECT_ROOT / "clash-royale-dataset" / "images" / "part2"
DEFAULT_OUTPUT = PROJECT_ROOT / "output" / "real_yolo"

PREVIEW_NAMES = {
    Path("OYASSU_20230212_episodes/4/08475.jpg"): "01_four_classes.png",
    Path("OYASSU_20230212_episodes/4/05550.jpg"): "02_overlapping_boxes.png",
    Path("OYASSU_20230212_episodes/4/08250.jpg"): "03_edge_box.png",
    Path("WTY_20240301/1/00270.jpg"): "04_no_target_troops.png",
}
REAL_SPLIT_SOURCES = {
    "real_val.txt": ("OYASSU_20230212_episodes",),
    "real_test.txt": ("OYASSU_20230305_episodes", "OYASSU_20230203_episodes"),
}


def convert_labels(label_path: Path) -> list[str]:
    converted = []
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split()
        if not fields or fields[0] not in CLASS_IDS:
            continue
        coords = fields[1:5]
        if len(coords) != 4:
            raise ValueError(f"{label_path}:{line_number} is missing box coordinates")
        cx, cy, width, height = map(float, coords)
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < width <= 1 and 0 < height <= 1):
            raise ValueError(f"{label_path}:{line_number} has invalid normalized coordinates")
        # The source coordinates are already normalized. Preserve their precision.
        converted.append(f"{CLASS_IDS[fields[0]]} {' '.join(coords)}")
    return converted


def draw_preview(image_path: Path, labels: list[str], output_path: Path) -> None:
    with Image.open(image_path) as original:
        preview = label_preview(original, labels, image_path.name)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    preview.save(output_path)


@contextmanager
def export_lock(output: Path):
    lock_path = output.parent / f".{output.name}.lock"
    with lock_path.open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def publish_export(stage: Path, output: Path) -> None:
    with export_lock(output):
        if not output.exists():
            stage.rename(output)
            return
        if output != DEFAULT_OUTPUT.resolve():
            raise FileExistsError(f"{output} already exists. Use --output to select a new directory.")

        generated = {"images", "labels", "previews"}
        existing = {entry.name for entry in output.iterdir()}
        if existing and not all((output / name).is_dir() for name in ("images", "labels")):
            raise ValueError(f"{output} is not a YOLO export directory.")

        # Keep split lists and any additional files at the export root.
        shutil.copytree(
            output, stage, dirs_exist_ok=True, symlinks=True,
            ignore=lambda directory, _: generated if Path(directory) == output else (),
        )
        for name in REAL_SPLIT_SOURCES.keys() & existing:
            for entry in (stage / name).read_text(encoding="utf-8").splitlines():
                entry = entry.strip()
                if not entry:
                    continue
                path = Path(entry)
                if path.is_relative_to(output):
                    path = path.relative_to(output)
                if not (stage / path).is_file():
                    raise ValueError(f"{name} references a missing image: {entry}")

        backup_dir = Path(mkdtemp(dir=output.parent, prefix=f".{output.name}-previous-"))
        backup = backup_dir / "export"
        try:
            output.rename(backup)
        except BaseException:
            backup_dir.rmdir()
            raise
        try:
            stage.rename(output)
        except BaseException:
            try:
                backup.rename(output)
            except OSError as error:
                raise OSError(f"Previous export is saved at {backup}: {error}") from error
            backup_dir.rmdir()
            raise
        shutil.rmtree(backup_dir)


def prepare_dataset(source: Path, output: Path) -> None:
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Keep the source directory and the output directory separate.")

    index = source / "annotation.txt"
    entries = index.read_text(encoding="utf-8").splitlines()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".real-yolo-") as temp_dir:
        stage = Path(temp_dir) / "dataset"
        stage.mkdir()
        images = set()
        counts = Counter()
        empty_count = 0
        preview_count = 0

        for line_number, line in enumerate(entries, 1):
            fields = line.split()
            if len(fields) != 2:
                raise ValueError(f"{index}:{line_number} must contain an image and a label path")
            image_path, label_path = map(Path, fields)
            if any(path.is_absolute() or ".." in path.parts for path in (image_path, label_path)):
                raise ValueError(f"{index}:{line_number} must use paths relative to the source")
            if image_path in images:
                raise ValueError(f"{index}:{line_number} repeats {image_path}")
            images.add(image_path)

            labels = convert_labels(source / label_path)
            image_out = stage / "images" / image_path
            label_out = stage / "labels" / image_path.with_suffix(".txt")
            image_out.parent.mkdir(parents=True, exist_ok=True)
            label_out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / image_path, image_out)
            label_out.write_text("\n".join(labels) + ("\n" if labels else ""), encoding="utf-8")

            counts.update(int(label.split()[0]) for label in labels)
            empty_count += not labels
            preview_name = PREVIEW_NAMES.get(image_path)
            if preview_name:
                draw_preview(image_out, labels, stage / "previews" / preview_name)
                preview_count += 1

        publish_export(stage, output)

    print(f"Dataset: {output}")
    print(f"{len(images):,} image-label pairs, {empty_count:,} empty labels, {preview_count} previews")
    for class_id, (_, name, _) in enumerate(CLASSES):
        print(f"{class_id} {name}: {counts[class_id]:,} boxes")


def write_real_splits(dataset: Path) -> None:
    """Write image lists using full video sources as the groups."""
    assigned = [source for sources in REAL_SPLIT_SOURCES.values() for source in sources]
    if len(set(assigned)) != len(assigned):
        raise ValueError("A video source is assigned to more than one split.")

    image_root = dataset / "images"
    label_root = dataset / "labels"
    required_classes = {str(class_id) for class_id in CLASS_IDS.values()}
    manifests = {}

    for name, sources in REAL_SPLIT_SOURCES.items():
        image_paths = []
        for source in sources:
            source_images = sorted(path for path in (image_root / source).rglob("*.jpg") if path.is_file())
            if not source_images:
                raise ValueError(f"No exported images found for {source} in {image_root}.")
            image_paths.extend(source_images)

        present_classes = set()
        for image_path in image_paths:
            label_path = label_root / image_path.relative_to(image_root).with_suffix(".txt")
            for line in label_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    present_classes.add(line.split()[0])
        if present_classes != required_classes:
            raise ValueError(f"{name} must contain all four target classes and only those classes.")

        # The leading "./" makes paths relative to the list for the YOLO loader.
        manifests[name] = [f"./{path.relative_to(dataset).as_posix()}" for path in image_paths]

    with TemporaryDirectory(dir=dataset, prefix=".splits-") as temp_dir:
        staged = Path(temp_dir)
        for name, paths in manifests.items():
            (staged / name).write_text("\n".join(paths) + "\n", encoding="utf-8")
        for name in manifests:
            (staged / name).replace(dataset / name)

    for name, paths in manifests.items():
        print(f"{dataset / name}: {len(paths):,} images")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="Folder containing annotation.txt")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="YOLO export folder")
    parser.add_argument("--split-only", action="store_true", help="Write splits for an existing export")
    args = parser.parse_args()
    try:
        output = args.output.resolve()
        if args.split_only:
            with export_lock(output):
                write_real_splits(output)
        else:
            prepare_dataset(args.source.resolve(), output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
