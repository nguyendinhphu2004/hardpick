"""Loader of a webapp project workspace: the picture the committee sees (docs/WEBAPP_PLAN.md 4.3).

Turned upright by EXIF, scaled by the factor stored at import and padded with grey to the 1280x720 frame the committee works
in. A 1280x720 picture is returned unchanged, so a BDD-sized folder gives the same pixels as the BDD loader.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from .common import H, W

PAD = (114, 114, 114)


class LetterboxFiles(Dataset):
    """(image_id, uint8 CHW tensor of the 1280x720 letterboxed picture), using the transform stored by the import stage."""

    def __init__(self, ids: list[str], table: pd.DataFrame):
        t = table.loc[ids]
        self.ids = list(ids)
        self.rows = list(zip(t["path"], t["new_w"].astype(int), t["new_h"].astype(int), t["pad_x"].astype(int), t["pad_y"].astype(int)))

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        path, nw, nh, px, py = self.rows[i]
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        if im.size != (W, H):
            canvas = Image.new("RGB", (W, H), PAD)
            canvas.paste(im.resize((nw, nh), Image.BILINEAR), (px, py))
            im = canvas
        return self.ids[i], torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).contiguous()
