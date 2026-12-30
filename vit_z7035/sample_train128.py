"""从 fast.ai 原尺寸 Imagenette 归档筛选 ImageNet train 文件，不解压其他内容。"""
import argparse
import hashlib
import re
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from train_calibration import fingerprint

SHA256 = "6cbfac238434d89fe99e651496f0812ebc7a10fa62bd42d6874042bf01de4efd"


def sample(archive, validation, dest):
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError("Imagenette 归档 SHA256 不匹配")
    chosen = {}
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            m = re.fullmatch(r"imagenette2/train/(n[0-9]{8})/(\1_[0-9]+\.JPEG)", member.name)
            if not m or not member.isfile() or not 0 < member.size <= 16 * 1024**2:
                continue
            name = m[2]
            rank = hashlib.sha256(name.encode()).digest()
            if len(chosen) < 160 or rank < max(chosen):
                chosen[rank] = (name, tar.extractfile(member).read())
                if len(chosen) > 160:
                    del chosen[max(chosen)]
    val = sorted(validation.rglob("*.JPEG"))
    if len(val) != 50000:
        raise ValueError("需提供 50000 张验证图")
    with ThreadPoolExecutor(max_workers=6) as pool:
        excluded = {rgb: path.name for path, (_, rgb) in zip(val, pool.map(fingerprint, val))}
    selected = {}
    with TemporaryDirectory() as tmp:
        for rank in sorted(chosen):
            name, data = chosen[rank]
            path = Path(tmp) / name
            path.write_bytes(data)
            _, rgb = fingerprint(path)
            if rgb in excluded:
                print("排除重复像素", name, excluded[rgb])
                continue
            excluded[rgb] = name
            selected[name] = data
            if len(selected) == 128:
                break
    if len(selected) != 128:
        raise ValueError("排除重叠后训练样本不足")
    dest.mkdir(parents=True, exist_ok=False)
    for name, data in selected.items():
        (dest / name).write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("val", type=Path)
    args = parser.parse_args()
    sample(args.archive, args.val, Path(__file__).resolve().parent / "data/imagenette2_train128")
