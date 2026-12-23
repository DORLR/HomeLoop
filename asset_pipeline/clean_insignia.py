"""Paint the police insignia and hi-vis striping out of a character's base colour map."""

import sys

import numpy as np
from PIL import Image
from scipy import ndimage

MIN_AREA = 15000
HALO = 6
RING = 40
FABRIC_SATURATION = 0.25


def saturation_of(rgb):
    top, low = rgb.max(2), rgb.min(2)
    return np.where(top > 0, (top - low) / np.maximum(top, 1), 0)


def shield_mask(rgb):
    scale = min(rgb.shape[:2]) / 4096.0
    area_scale = scale * scale
    min_area = max(1, round(MIN_AREA * area_scale))
    min_colour = max(1, round(2000 * area_scale))
    dilate = max(3, round(15 * scale))
    halo = max(2, round(HALO * scale))
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    saturation = saturation_of(rgb)
    gold = (saturation > 0.55) & (r > 140) & (g > 110) & (b < 110)
    navy = (saturation > 0.35) & (b > 60) & (b < 170) & (b > r + 25) & (b > g + 15)
    emblem = gold | navy
    labels, count = ndimage.label(ndimage.binary_dilation(emblem, np.ones((dilate, dilate))))
    keep = np.zeros(rgb.shape[:2], bool)
    found = []
    for index in range(1, count + 1):
        blob = labels == index
        if blob.sum() < min_area:
            continue
        ys, xs = np.nonzero(blob)
        if not 0.55 < (xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1) < 1.8:
            continue
        if (gold & blob).sum() < min_colour or (navy & blob).sum() < min_colour:
            continue
        keep |= ndimage.binary_fill_holes(blob)
        found.append((xs.min(), ys.min(), xs.max(), ys.max()))
    return ndimage.binary_dilation(keep, np.ones((halo, halo))), found


def flatten_hivis(rgb):
    """Some shirts carry reflective striping of their own, which no mesh can be hidden to remove."""
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    saturation = saturation_of(rgb)
    hivis = (saturation > 0.45) & (r > 120) & (g > 110) & (b < 120) & (g.astype(int) > b.astype(int) + 50)
    hivis = ndimage.binary_dilation(ndimage.binary_closing(hivis, np.ones((7, 7))), np.ones((7, 7)))
    fabric = (saturation < 0.12) & (rgb.max(2) > 120)
    out = rgb.copy()
    out[hivis] = np.median(rgb[fabric], axis=0).astype(np.uint8)
    return out


def main(source, target):
    image = Image.open(source).convert("RGB")
    rgb = np.array(image)
    scale = min(rgb.shape[:2]) / 4096.0
    ring_px = max(4, round(RING * scale))
    min_fabric = max(50, round(500 * scale * scale))
    mask, boxes = shield_mask(rgb)
    if not boxes:
        raise SystemExit(f"{source}: found no shields")
    out = rgb.copy()
    labels, count = ndimage.label(mask)
    for index in range(1, count + 1):
        blob = labels == index
        ring = ndimage.binary_dilation(blob, np.ones((ring_px, ring_px))) & ~mask
        fabric = ring & (saturation_of(rgb) < FABRIC_SATURATION)
        if fabric.sum() < min_fabric:
            raise SystemExit(f"{source}: no unsaturated fabric around a shield to sample")
        out[blob] = np.median(rgb[fabric], axis=0).astype(np.uint8)
    out = flatten_hivis(out)
    for x0, y0, x1, y1 in boxes:
        print(f"  shield x {x0}-{x1} y {y0}-{y1}")
    Image.fromarray(out).save(target, optimize=True)
    print(f"  wrote {target}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
