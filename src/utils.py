from pathlib import Path
from typing import List

import numpy as np
import torch
from PIL import Image


IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def list_images(root: Path) -> List[Path]:
    return [p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS and p.is_file()]


def load_and_preprocess(path: Path, size: int = 256) -> torch.Tensor:
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = size / min(w, h)
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        im = im.resize((new_w, new_h), Image.Resampling.BICUBIC)

        # center crop
        left = (new_w - size) // 2
        top = (new_h - size) // 2
        im = im.crop((left, top, left + size, top + size))

        arr = np.array(im).astype(np.float32) / 255.0  # HWC [0,1]
        arr = arr.transpose(2, 0, 1)  # CHW
        arr = arr * 2.0 - 1.0  # [-1,1]

        return torch.from_numpy(arr)
