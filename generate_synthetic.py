import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from troop_labels import CLASSES, label_preview


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_ASSETS = PROJECT_ROOT / "clash-royale-dataset" / "images" / "segment"
DEFAULT_OUTPUT = PROJECT_ROOT / "output" / "synthetic_pilot"
FOREGROUND_ALPHA = 128


@dataclass(frozen=True)
class Placement:
    class_id: int
    sprite: Path
    foot: tuple[int, int]
    scale: float = 1.0


@dataclass
class PlacedTroop:
    placement: Placement
    image: Image.Image
    mask: np.ndarray
    origin: tuple[int, int]
    box: tuple[int, int, int, int]
    foreground_pixels: int


def place_troop(placement: Placement, assets: Path, canvas: tuple[int, int]) -> PlacedTroop | None:
    with Image.open(assets / placement.sprite) as source:
        sprite = source.convert("RGBA")
    width = max(1, round(sprite.width * placement.scale))
    height = max(1, round(sprite.height * placement.scale))
    if sprite.size != (width, height):
        sprite = sprite.resize((width, height), Image.Resampling.LANCZOS)

    foot_x, foot_y = placement.foot
    x = foot_x - width // 2
    y = foot_y - height
    left, top = max(0, x), max(0, y)
    right, bottom = min(canvas[0], x + width), min(canvas[1], y + height)
    if left >= right or top >= bottom:
        return None

    clipped = sprite.crop((left - x, top - y, right - x, bottom - y))
    mask = np.asarray(clipped.getchannel("A")) >= FOREGROUND_ALPHA
    rows, columns = np.nonzero(mask)
    if not rows.size:
        return None

    # Right and bottom are exclusive pixel coordinates.
    box = (
        left + int(columns.min()),
        top + int(rows.min()),
        left + int(columns.max()) + 1,
        top + int(rows.max()) + 1,
    )
    return PlacedTroop(placement, clipped, mask, (left, top), box, int(rows.size))


def count_covered_pixels(troops: list[PlacedTroop], canvas: tuple[int, int]) -> list[int]:
    """Measure overlap against the original layout, from front to back."""
    width, height = canvas
    front_union = np.zeros((height, width), dtype=bool)
    counts = []
    for troop in reversed(troops):
        x, y = troop.origin
        region = front_union[y:y + troop.image.height, x:x + troop.image.width]
        counts.append(int(np.count_nonzero(troop.mask & region)))
        # Every original front layer contributes, including troops later removed.
        region |= troop.mask
    counts.reverse()
    return counts


def survives_filter(troop: PlacedTroop, covered: int) -> bool:
    return covered * 2 <= troop.foreground_pixels


def render(background: Image.Image, troops: list[PlacedTroop]) -> tuple[Image.Image, list[str]]:
    image = background.copy()
    width, height = image.size
    labels = []
    for troop in troops:
        image.alpha_composite(troop.image, dest=troop.origin)
        left, top, right, bottom = troop.box
        cx = (left + right) / (2 * width)
        cy = (top + bottom) / (2 * height)
        box_width = (right - left) / width
        box_height = (bottom - top) / height
        class_id = troop.placement.class_id
        labels.append(f"{class_id} {cx:.6f} {cy:.6f} {box_width:.6f} {box_height:.6f}")
    return image.convert("RGB"), labels


def manual_layout() -> tuple[Path, list[Placement]]:
    """A fixed example in back-to-front order."""
    background = Path("backgrounds/background01.jpg")
    class_by_name = {name: class_id for class_id, (_, name, _) in enumerate(CLASSES)}
    examples = (
        (Path("musketeer/musketeer_0_0000005.png"), (118, 540)),
        (Path("ice-golem/ice-golem_0_0000001.png"), (120, 561)),
        (Path("skeleton/skeleton_0_0000002.png"), (405, 561)),
        (Path("hog-rider/hog-rider_0_0000053.png"), (465, 620)),
    )
    troops = [Placement(class_by_name[sprite.parent.name], sprite, foot) for sprite, foot in examples]
    return background, troops


def random_layout(
    rng: random.Random,
    sprites: list[list[Path]],
    canvas: tuple[int, int],
    crowded: bool,
) -> list[Placement]:
    width, height = canvas
    count = rng.randint(4, 7) if crowded else rng.randint(2, 5)
    if crowded:
        center_x = rng.choice((0.20, 0.80))
        center_y = rng.choice((0.46, 0.60))
        points = [
            (center_x + rng.uniform(-0.035, 0.035), center_y + rng.uniform(-0.030, 0.030))
            for _ in range(count)
        ]
    else:
        slots = [(x, y) for y in (0.34, 0.72) for x in (0.18, 0.39, 0.61, 0.82)]
        points = [
            (x + rng.uniform(-0.035, 0.035), y + rng.uniform(-0.045, 0.045))
            for x, y in rng.sample(slots, count)
        ]
    troops = []
    for x, y in points:
        class_id = rng.randrange(len(sprites))
        foot = (round(x * width), round(y * height))
        troops.append(Placement(class_id, rng.choice(sprites[class_id]), foot, rng.uniform(0.85, 1.15)))
    return sorted(troops, key=lambda troop: troop.foot[1])


def save_sample_preview(
    path: Path, baseline: tuple[Image.Image, list[str]], filtered: tuple[Image.Image, list[str]]
) -> None:
    left = label_preview(*baseline, title="Baseline")
    right = label_preview(*filtered, title="Filtered  |  Occlusion > 50%")
    gutter = 12
    preview = Image.new("RGB", (left.width + gutter + right.width, left.height), "#17212C")
    preview.paste(left, (0, 0))
    preview.paste(right, (left.width + gutter, 0))
    preview.save(path)


def generate(assets: Path, output: Path, count: int, seed: int) -> dict:
    if output.exists():
        raise FileExistsError(f"{output} already exists. Use --output to select a new directory.")
    if output.is_relative_to(assets):
        raise ValueError("Choose an output directory outside the source assets.")
    backgrounds = sorted(path.relative_to(assets) for path in assets.glob("backgrounds/background[0-9]*.jpg"))
    sprites = [
        sorted(path.relative_to(assets) for path in (assets / name).glob("*.png"))
        for _, name, _ in CLASSES
    ]
    if not backgrounds or not all(sprites):
        raise ValueError(f"Expected backgrounds and all four sprite classes under {assets}.")

    rng = random.Random(seed)
    initial_counts = Counter()
    kept_counts = Counter()
    mode_counts = Counter()
    changed_pairs = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".synthetic-") as temp_dir:
        stage = Path(temp_dir) / "dataset"
        for subdir in ("baseline/images", "baseline/labels", "filtered/images", "filtered/labels", "previews"):
            (stage / subdir).mkdir(parents=True)

        with (stage / "scenes.jsonl").open("w", encoding="utf-8") as manifest:
            for index in range(count):
                scene_id = f"{index:04d}"
                if index == 0:
                    mode = "manual"
                    background_path, layout = manual_layout()
                else:
                    mode = "crowded" if index % 2 else "spread"
                    background_path = rng.choice(backgrounds)
                with Image.open(assets / background_path) as image:
                    background = image.convert("RGBA")
                if index != 0:
                    layout = random_layout(rng, sprites, background.size, crowded=mode == "crowded")

                troops = []
                for placement in layout:
                    troop = place_troop(placement, assets, background.size)
                    if troop is not None:
                        troops.append(troop)
                coverage = count_covered_pixels(troops, background.size)
                kept = []
                records = []
                for troop, covered in zip(troops, coverage, strict=True):
                    placement = troop.placement
                    keep = survives_filter(troop, covered)
                    if keep:
                        kept.append(troop)
                    records.append({
                        "class_id": placement.class_id,
                        "sprite": placement.sprite.as_posix(),
                        "foot": placement.foot,
                        "scale": placement.scale,
                        "box_xyxy": troop.box,
                        "foreground_pixels": troop.foreground_pixels,
                        "covered_pixels": covered,
                        "occlusion_ratio": covered / troop.foreground_pixels,
                        "removed": not keep,
                    })
                manifest.write(json.dumps({
                    "scene_id": scene_id,
                    "mode": mode,
                    "background": background_path.as_posix(),
                    "size": background.size,
                    "troops_back_to_front": records,
                }) + "\n")

                baseline = render(background, troops)
                filtered = render(background, kept)
                for name, (image, labels) in (("baseline", baseline), ("filtered", filtered)):
                    image.save(stage / name / "images" / f"{scene_id}.jpg", quality=95)
                    label_text = "\n".join(labels) + ("\n" if labels else "")
                    (stage / name / "labels" / f"{scene_id}.txt").write_text(label_text, encoding="utf-8")
                if index < 3:
                    save_sample_preview(stage / "previews" / f"{scene_id}_{mode}.png", baseline, filtered)
                initial_counts.update(troop.placement.class_id for troop in troops)
                kept_counts.update(troop.placement.class_id for troop in kept)
                mode_counts[mode] += 1
                changed_pairs += len(kept) != len(troops)

        per_class = {}
        for class_id, (_, name, _) in enumerate(CLASSES):
            before, after = initial_counts[class_id], kept_counts[class_id]
            removed = before - after
            per_class[name] = {
                "baseline": before,
                "filtered": after,
                "removed": removed,
                "removal_rate": removed / before if before else 0.0,
            }
        summary = {
            "seed": seed,
            "scene_pairs": count,
            "pairs_with_removals": changed_pairs,
            "scene_modes": dict(mode_counts),
            "foreground_alpha_min": FOREGROUND_ALPHA,
            "remove_if_occlusion_above": 0.5,
            "occlusion_layers": "original_layout",
            "class_counts": per_class,
        }
        (stage / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS, help="Source segment folder")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="New output folder")
    parser.add_argument("--count", type=int, default=100, help="Number of scene pairs, including the fixed example")
    parser.add_argument("--seed", type=int, default=543)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be at least 1")
    output = args.output.resolve()
    try:
        summary = generate(args.assets.resolve(), output, args.count, args.seed)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Dataset: {output}")
    print(f"{summary['scene_pairs']} scene pairs, {summary['pairs_with_removals']} pairs with removals")


if __name__ == "__main__":
    main()
