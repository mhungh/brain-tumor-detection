"""Dataset nhị phân (tumor=1 / notumor=0) đọc từ clean_manifest.csv + cache ảnh Stage 2.

- Tự dò tên cột path/label/split trong manifest (có thể chỉ định trong config).
- Tự ánh xạ mỗi dòng manifest sang file cache data_processed/<mode>/... theo:
  (1) cache_path_template, (2) cột đường dẫn cache, (3) cột id, (4) tên file gốc (stem).
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T

from src.utils.runtime import resolve

PATH_CANDS = ["filepath", "file_path", "path", "image_path", "img_path", "src_path", "orig_path", "source_path", "filename", "file"]
LABEL_CANDS = ["binary_label", "label_binary", "is_tumor", "tumor", "target", "y", "label", "class", "class_name"]
SPLIT_CANDS = ["split", "subset", "fold_split", "set"]
ID_CANDS = ["image_id", "img_id", "uid", "id", "sample_id"]
NEG_NAMES = {"notumor", "no_tumor", "no tumor", "no", "normal", "healthy", "0", "false", "negative"}
POS_NAMES = {"tumor", "yes", "1", "true", "positive", "glioma", "glioma_tumor", "meningioma",
             "meningioma_tumor", "pituitary", "pituitary_tumor"}
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".npy"}


def _pick(df: pd.DataFrame, given: str | None, cands: list[str], what: str, required=True):
    if given:
        if given not in df.columns:
            raise KeyError(f"Cột '{given}' ({what}) không có trong manifest. Các cột: {list(df.columns)}")
        return given
    lower = {c.lower(): c for c in df.columns}
    for c in cands:
        if c in lower:
            return lower[c]
    if required:
        raise KeyError(f"Không tự dò được cột {what}. Hãy đặt manifest_columns.{what} trong config. Cột: {list(df.columns)}")
    return None


def to_binary(v) -> int:
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    if isinstance(v, (int, np.integer, float, np.floating)) and not pd.isna(v):
        return int(v)
    s = str(v).strip().lower()
    if s in NEG_NAMES:
        return 0
    if s in POS_NAMES:
        return 1
    raise ValueError(f"Nhãn không nhận diện được: {v!r}")


def load_manifest(cfg: dict) -> pd.DataFrame:
    mpath = resolve(cfg["paths"]["manifest"])
    raw = pd.read_csv(mpath)
    mc = cfg.get("manifest_columns", {}) or {}
    pcol = _pick(raw, mc.get("path"), PATH_CANDS, "path")
    lcol = _pick(raw, mc.get("label"), LABEL_CANDS, "label")
    scol = _pick(raw, mc.get("split"), SPLIT_CANDS, "split")
    icol = _pick(raw, mc.get("id"), ID_CANDS, "id", required=False)
    df = pd.DataFrame({
        "src_path": raw[pcol].astype(str),
        "label": raw[lcol].map(to_binary).astype(int),
        "split": raw[scol].astype(str).str.lower().str.strip(),
    })
    df["id"] = raw[icol].astype(str) if icol else None
    df["stem"] = df["src_path"].map(lambda p: Path(p.replace("\\", "/")).stem)
    df["label_name"] = df["label"].map({0: "notumor", 1: "tumor"})
    # giữ các cột cache có sẵn (vd: path_adaptive_rician)
    for c in raw.columns:
        if any(k in c.lower() for k in ("cache", "processed", "adaptive", "gaussian", "raw_")) and c != pcol:
            df["col::" + c] = raw[c].astype(str)
    bad = set(df["split"]) - {"train", "val", "test"}
    if bad:
        raise ValueError(f"Giá trị split lạ: {bad}")
    return df


class CacheResolver:
    def __init__(self, cache_root: str | Path, mode: str, template: str | None = None):
        self.root = resolve(cache_root)
        self.mode = mode
        self.mode_dir = self.root / mode
        self.template = template
        self._index = None

    def _build_index(self):
        idx = defaultdict(list)
        if not self.mode_dir.exists():
            raise FileNotFoundError(f"Không thấy thư mục cache: {self.mode_dir}")
        for p in self.mode_dir.rglob("*"):
            if p.suffix.lower() in IMG_EXT:
                idx[p.stem].append(p)
        self._index = idx

    def resolve_row(self, row: pd.Series) -> Path | None:
        if self.template:
            p = self.root / self.template.format(mode=self.mode, split=row["split"], label_name=row["label_name"],
                                                 stem=row["stem"], id=row["id"])
            return p if p.exists() else None
        for c in row.index:
            if c.startswith("col::") and self.mode in c:
                p = resolve(row[c])
                if p is not None and p.exists():
                    return p
        if self._index is None:
            self._build_index()
        for key in ([row["id"]] if row["id"] not in (None, "None", "nan") else []) + [row["stem"]]:
            hits = self._index.get(str(key), [])
            if len(hits) == 1:
                return hits[0]
            if len(hits) > 1:  # stem trùng: chọn file có nhiều thành phần đường dẫn chung với ảnh gốc nhất
                src_parts = set(Path(row["src_path"].replace("\\", "/")).parts) | {row["split"], row["label_name"]}
                return max(hits, key=lambda h: len(set(h.parts) & src_parts))
        return None

    def resolve_df(self, df: pd.DataFrame) -> list[Path]:
        paths = [self.resolve_row(r) for _, r in df.iterrows()]
        miss = [df.iloc[i]["src_path"] for i, p in enumerate(paths) if p is None]
        if miss:
            raise FileNotFoundError(
                f"{len(miss)}/{len(df)} ảnh không tìm thấy trong cache '{self.mode_dir}'. Ví dụ: {miss[:3]}. "
                "Hãy đặt 'cache_path_template' trong configs/train_binary.yaml.")
        return paths


def read_gray(path: str | Path, size: int | None = None) -> np.ndarray:
    path = Path(path)
    if path.suffix.lower() == ".npy":
        img = np.load(path)
        img = cv2.normalize(img.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    else:
        img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)  # hỗ trợ path Unicode/space trên Windows
    if img is None:
        raise IOError(f"Không đọc được ảnh: {path}")
    if size and img.shape != (size, size):
        img = letterbox(img, size)
    return img


def letterbox(img: np.ndarray, size: int = 224) -> np.ndarray:
    h, w = img.shape[:2]
    s = size / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    out = np.zeros((size, size), dtype=img.dtype)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = r
    return out


class GrayToRGB(torch.nn.Module):
    """1xHxW -> 3xHxW (class thay vì lambda để pickle được với num_workers>0 trên Windows)."""
    def forward(self, x):
        return x.expand(3, -1, -1)


def build_transform(cfg: dict, train: bool):
    d = cfg["data"]
    size = d["image_size"]
    norm = T.Normalize(d["normalize"]["mean"], d["normalize"]["std"])
    ops = []
    if train:
        a = d.get("augment", {})
        ops += [T.RandomHorizontalFlip(a.get("hflip", 0.5)),
                T.RandomRotation(a.get("rotation_deg", 15), fill=0),
                T.RandomResizedCrop(size, scale=tuple(a.get("crop_scale", [0.85, 1.0])), ratio=(1.0, 1.0), antialias=True)]
    ops += [T.ToDtype(torch.float32, scale=True), GrayToRGB(), norm]
    return T.Compose(ops)


def to_model_tensor(img_u8: np.ndarray, cfg: dict) -> torch.Tensor:
    """uint8 HxW -> tensor 3xHxW đã chuẩn hóa (dùng cho suy luận / stress-test / demo)."""
    t = torch.from_numpy(np.ascontiguousarray(img_u8))[None]
    return build_transform(cfg, train=False)(t)


class BinaryImageDataset(Dataset):
    def __init__(self, paths, labels, transform, size=224, preload=True):
        self.paths = [str(p) for p in paths]
        self.labels = np.asarray(labels, dtype=np.float32)
        self.transform, self.size = transform, size
        self.cache = np.stack([read_gray(p, size) for p in self.paths]) if preload and len(self.paths) else None

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = self.cache[i] if self.cache is not None else read_gray(self.paths[i], self.size)
        x = self.transform(torch.from_numpy(np.ascontiguousarray(img))[None])
        return x, torch.tensor(self.labels[i]), i


def stratified_fraction(df: pd.DataFrame, frac: float, seed: int) -> pd.DataFrame:
    if frac >= 1.0:
        return df
    parts = [g.sample(frac=frac, random_state=seed) if len(g) > 1 else g for _, g in df.groupby("label")]
    return pd.concat(parts).sort_index()


def make_loaders(cfg: dict, mode: str | None = None, train_fraction: float = 1.0, seed: int | None = None,
                 max_per_split: int | None = None, df: pd.DataFrame | None = None):
    """Trả về (loaders: dict split->DataLoader, frames: dict split->DataFrame có cột cache_path)."""
    mode = mode or cfg["data"]["mode"]
    seed = cfg.get("seed", 42) if seed is None else seed
    df = load_manifest(cfg) if df is None else df
    resolver = CacheResolver(cfg["paths"]["cache_root"], mode, cfg.get("cache_path_template"))
    d = cfg["data"]
    loaders, frames = {}, {}
    for split in ("train", "val", "test"):
        part = df[df["split"] == split]
        if split == "train":
            part = stratified_fraction(part, train_fraction, seed)
        if max_per_split:
            part = stratified_fraction(part, min(1.0, max_per_split / max(len(part), 1)), seed)
        part = part.copy()
        part["cache_path"] = [str(p) for p in resolver.resolve_df(part)]
        ds = BinaryImageDataset(part["cache_path"], part["label"], build_transform(cfg, split == "train"),
                                d["image_size"], d.get("preload", True))
        loaders[split] = DataLoader(ds, batch_size=d["batch_size"], shuffle=(split == "train"),
                                    num_workers=d.get("num_workers", 0), pin_memory=torch.cuda.is_available(),
                                    drop_last=(split == "train" and len(ds) > d["batch_size"]),
                                    persistent_workers=d.get("num_workers", 0) > 0)
        frames[split] = part.reset_index(drop=True)
    return loaders, frames
