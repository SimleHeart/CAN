"""Verify downloaded benchmark archives and normalize the split layout."""
import argparse
import hashlib
import io
import pickle
import re
import tarfile
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image


ARCHIVES = {
    "mini": ("mini-imagenet.zip", 2089692471,
             "fdc1a84b906855d49382fee772675b070354b6d906adfe143c009cbfb9b87a57"),
    "tiered": ("tiered_imagenet.tar", 19360593920,
               "29f11ad7309bd4d494a25fe77b127679fcea8dbfdcb5148c36a6f466aa8b51bd"),
}
COUNTS = {"mini": (64, 16, 20), "tiered": (351, 97, 160)}
SPLITS = ("train", "val", "test")


class ArrayUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in {("numpy", "ndarray"), ("numpy", "dtype"),
                              ("numpy.core.multiarray", "_reconstruct"),
                              ("numpy._core.multiarray", "_reconstruct"),
                              ("_codecs", "encode")}:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Unexpected dataset type: {module}.{name}")


def write_mini(archive, output):
    with zipfile.ZipFile(archive) as source:
        for split in SPLITS:
            candidates = {
                "train": "miniImageNet_category_split_train_phase_train.pickle",
                "val": "miniImageNet_category_split_val.pickle",
                "test": "miniImageNet_category_split_test.pickle",
            }
            names = [name for name in source.namelist() if Path(name).name == candidates[split]]
            if not names:
                names = [name for name in source.namelist() if re.search(
                    rf"(?:phase_|cache-|_){split}\.(?:pickle|pkl)$", name)]
            if len(names) != 1:
                raise ValueError(f"{split}: expected one pickle, got {names}")
            with source.open(names[0]) as stream:
                payload = ArrayUnpickler(stream, encoding="latin1").load()
            if "class_dict" in payload:
                images = payload["image_data"]
                groups = payload["class_dict"].values()
            else:
                images = payload.get("data", payload.get("image_data"))
                labels = np.asarray(payload.get("labels", payload.get("label")))
                if images is None or labels.ndim != 1 or len(labels) != len(images):
                    raise ValueError(f"Unsupported miniImageNet layout: {list(payload)}")
                groups = (np.flatnonzero(labels == label) for label in np.unique(labels))
            for label, indices in enumerate(groups):
                directory = output / split / f"{label:03}"
                directory.mkdir(parents=True)
                for index in indices:
                    pixels = images[index]
                    if isinstance(pixels, bytes) or getattr(pixels, "ndim", None) == 1:
                        encoded = pixels if isinstance(pixels, bytes) else pixels.tobytes()
                        with Image.open(io.BytesIO(encoded)) as image:
                            image.convert("RGB").save(directory / f"{index:05}.png")
                    else:
                        Image.fromarray(pixels).convert("RGB").save(directory / f"{index:05}.png")
            del payload, images


def write_tiered(archive, output):
    with tarfile.open(archive, "r|*") as source:
        for entry in source:
            parts = Path(entry.name).parts
            if not entry.isfile() or len(parts) != 4:
                continue
            _, split, label, name = parts
            if split not in SPLITS or label in {".", ".."} or name in {".", ".."}:
                continue
            if Path(name).suffix.lower() not in {".jpeg", ".jpg", ".png", ".webp"}:
                continue
            destination = output / split / label / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            with source.extractfile(entry) as stream:
                destination.write_bytes(stream.read())


def validate(output, dataset):
    all_labels = set()
    for split, count in zip(SPLITS, COUNTS[dataset]):
        folders = [folder for folder in (output / split).iterdir() if folder.is_dir()]
        sizes = [sum(path.is_file() for path in folder.iterdir()) for folder in folders]
        if len(folders) != count or min(sizes, default=0) < 20:
            raise ValueError(f"{split}: expected {count} complete classes, got {len(folders)}")
        if dataset == "mini" and any(size != 600 for size in sizes):
            raise ValueError(f"{split}: expected 600 images in every class")
        labels = {folder.name for folder in folders}
        if dataset == "tiered" and all_labels.intersection(labels):
            raise ValueError(f"{split}: overlapping classes")
        all_labels.update(labels)
        print(f"{split}: {len(folders)} classes, {sum(sizes)} images", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=ARCHIVES)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    name, size, expected_digest = ARCHIVES[args.dataset]
    dest = args.root / args.dataset
    if dest.exists():
        validate(dest, args.dataset)
        return
    archive = args.root / name
    if not archive.exists():
        archive = args.root / (name + ".part")
    if archive.stat().st_size != size:
        raise ValueError(f"Incomplete archive: {archive} ({archive.stat().st_size}/{size})")
    digest = hashlib.sha256()
    with archive.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected_digest:
        raise ValueError(f"SHA256 mismatch: {archive}")
    if archive.name.endswith(".part"):
        archive = archive.rename(args.root / name)
    with tempfile.TemporaryDirectory(prefix=f".{args.dataset}-", dir=args.root) as staging:
        output = Path(staging) / "images"
        output.mkdir()
        prepare = write_mini if args.dataset == "mini" else write_tiered
        prepare(archive, output)
        validate(output, args.dataset)
        output.rename(dest)


if __name__ == "__main__":
    main()
