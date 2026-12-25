"""Polygon labels and deterministic mixed-resolution training samples."""

import hashlib

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import maximum_filter

from .inference import image_tensor, read_image


def samples(folder, split):
    paths = sorted((folder / "images" / split).glob("*.png"))
    if not paths:
        raise ValueError(f"No PNG images in {folder / 'images' / split}")
    return [(path, folder / "labels" / split / (path.stem + ".txt")) for path in paths]


def unique_pairs(folder, split):
    unique = {}
    for pair in samples(folder, split):
        digest = hashlib.sha256(pair[0].read_bytes()).hexdigest()
        unique.setdefault(digest, pair)
    return unique


def read_pair(pair, size):
    image_path, label_path = pair
    image = read_image(image_path)
    mask = Image.new("L", image.size)
    draw = ImageDraw.Draw(mask)
    openings = {"door": [], "window": []}
    aspect = np.array(image.size) / max(image.size)
    # CubiCasa5K YOLO: wall=0, door=1, window=2. Openings overwrite walls.
    polygons = [
        line.split() for line in label_path.read_text().splitlines() if line.strip()
    ]
    if not polygons:
        raise ValueError(f"Empty annotations in {label_path}")
    for kind, *coords in sorted(polygons):
        points = np.array(coords, dtype=float).reshape(-1, 2)
        if (
            kind not in {"0", "1", "2"}
            or len(points) < 3
            or not np.isfinite(points).all()
            or (points < 0).any()
            or (points > 1).any()
        ):
            raise ValueError(f"Invalid polygon in {label_path}")
        vertices = np.rint(points * image.size).astype(int)
        draw.polygon(vertices.ravel().tolist(), fill=(1, 3, 2)[int(kind)])
        if kind in {"1", "2"}:
            center = (points.max(axis=0) + points.min(axis=0)) / 2
            openings["door" if kind == "1" else "window"].append(center * aspect)
    truth = np.asarray(mask.resize(size, Image.Resampling.NEAREST))
    return image_tensor(image, *size), truth, openings, aspect


def split_digest(pairs):
    """Bind the sample order, image contents and annotations to a run."""
    digest = hashlib.sha256()
    for image_hash, (image, label) in pairs.items():
        digest.update(image.stem.encode() + b"\0")
        digest.update(bytes.fromhex(image_hash))
        digest.update(hashlib.sha256(label.read_bytes()).digest())
    return digest.hexdigest()


def error_pixels(prediction, truth):
    """Ignore small boundary offsets within three pixels of the correct class."""
    errors = np.zeros_like(truth, dtype=bool)
    for label in (2, 3):
        nearby = maximum_filter(truth == label, size=7)
        errors |= (prediction == label) & ~nearby
    return errors


def mixed_samples(pairs, predictor, cache, seed, epoch, crop_fraction):
    """Use each plan once. Recreate the schedule from the epoch on resume."""
    rng = np.random.default_rng([seed, epoch])
    count = len(pairs)
    crops = set(rng.choice(count, round(count * crop_fraction), replace=False))
    for index in rng.permutation(count):
        tensor, truth, _, _ = read_pair(pairs[index], predictor.size)
        if index not in cache:
            prediction = predictor.predict_tensor(tensor)
            cache[index] = np.packbits(error_pixels(prediction, truth))
        hard = np.unpackbits(cache[index], count=truth.size).reshape(truth.shape)
        flip = rng.random() < 0.5
        if index in crops:
            target = hard if rng.random() < 0.35 and hard.any() else truth >= 2
            points = np.flatnonzero(target)
            if points.size:
                center = np.array(divmod(int(rng.choice(points)), 512))
                top, left = np.clip(center - rng.integers(48, 145, 2), 0, 320)
            else:
                top, left = rng.integers(0, 321, 2)
            region = np.s_[top : top + 192, left : left + 192]
            tensor = tensor[:, :, region[0], region[1]]
            truth, hard = truth[region], hard[region]
        if flip:
            tensor = tensor[:, :, :, ::-1]
            truth, hard = truth[:, ::-1], hard[:, ::-1]
        yield tensor.copy(), truth[None].astype(np.int64), hard[None].astype(np.float32)
