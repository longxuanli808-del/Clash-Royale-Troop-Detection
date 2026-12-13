import math

from PIL import Image, ImageDraw, ImageFont


# Original class ID, class name, and preview color, ordered by the new IDs.
CLASSES = (
    (28, "ice-golem", "#54E9FF"),
    (71, "musketeer", "#FFE075"),
    (15, "skeleton", "#A5FF77"),
    (80, "hog-rider", "#FF8AB4"),
)
CLASS_IDS = {str(original): new for new, (original, _, _) in enumerate(CLASSES)}


def label_preview(image: Image.Image, labels: list[str], title: str) -> Image.Image:
    """Draw normalized YOLO labels on a separate copy of the image."""
    width, height = image.size
    header = 28
    preview = Image.new("RGB", (width, height + header), "#17212C")
    preview.paste(image.convert("RGB"), (0, header))
    draw = ImageDraw.Draw(preview)
    font = ImageFont.load_default()
    draw.text((8, 8), f"{title}  |  Boxes {len(labels)}", fill="white", font=font)

    captions = []
    for label in labels:
        class_id, *coords = label.split()
        _, name, color = CLASSES[int(class_id)]
        cx, cy, box_width, box_height = map(float, coords)
        left = max(0, math.floor((cx - box_width / 2) * width))
        top = max(0, math.floor((cy - box_height / 2) * height))
        right = min(width - 1, math.ceil((cx + box_width / 2) * width))
        bottom = min(height - 1, math.ceil((cy + box_height / 2) * height))
        draw.rectangle((left, top + header, right, bottom + header), outline=color, width=2)
        captions.append((left, top + header, name, color))

    for left, top, name, color in captions:
        _, _, text_width, text_bottom = draw.textbbox((0, 0), name, font=font)
        label_width = text_width + 6
        label_height = text_bottom + 4
        x = max(0, min(left, width - label_width))
        y = max(header, top - label_height)
        draw.rectangle((x, y, x + label_width, y + label_height), fill="#101820")
        draw.text((x + 3, y + 1), name, fill=color, font=font)
    return preview
