"""独立无标签样本与全量验证集的内容核验。"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
from pathlib import Path

from PIL import Image


def fingerprint(path):
    data = path.read_bytes()
    with Image.open(BytesIO(data)) as im:
        rgb = im.convert("RGB")
        pixels = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
    return hashlib.sha256(data).hexdigest(), pixels


def independent_subset(root, count, validation):
    root = Path(root).resolve()
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not 0 < count <= len(files) or not validation:
        raise ValueError("独立校准图像不足或验证集为空")
    stride = len(files) // count
    chosen = files[::stride][:count]
    entries, hashes, pixels = [], set(), set()
    for p in chosen:
        if not p.resolve().is_relative_to(root) or "ilsvrc2012_val_" in p.name.lower():
            raise ValueError(f"非法训练样本路径 {p}")
        raw, rgb = fingerprint(p)
        if raw in hashes or rgb in pixels:
            raise ValueError(f"重复的校准图像 {p}")
        hashes.add(raw)
        pixels.add(rgb)
        entries.append(dict(relpath=p.relative_to(root).as_posix(), sha256=raw, rgb_sha256=rgb))
    index = hashlib.sha256()
    with ThreadPoolExecutor(max_workers=6) as pool:
        for path, (raw, rgb) in zip(validation, pool.map(fingerprint, validation)):
            if raw in hashes or rgb in pixels:
                raise ValueError(f"训练样本与验证集存在重叠 {path}")
            index.update(bytes.fromhex(raw))
    return chosen, dict(num_samples=count, available=len(files), stride=stride,
                        validation_count=len(validation), validation_sha256=index.hexdigest(),
                        overlap_sha256=0, overlap_rgb_sha256=0, entries=entries)


class UnlabeledImages:
    def __init__(self, files, transform):
        self.files = files
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        with Image.open(self.files[idx]) as im:
            return self.transform(im.convert("RGB")), -1
