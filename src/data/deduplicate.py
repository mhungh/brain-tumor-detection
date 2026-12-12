"""Two-stage MRI deduplication (MD5 + dHash + SSIM) and leakage-free splitting."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from skimage.metrics import structural_similarity as ssim
from sklearn.model_selection import StratifiedShuffleSplit
from tqdm import tqdm


POPCNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
CLASSES = ("glioma", "meningioma", "notumor", "pituitary")


@dataclass
class ImageRecord:
    idx: int
    rel_path: str
    abs_path: str
    orig_split: str
    label_4cls: str
    label_binary: int
    source_tag: str
    width: int
    height: int
    mode: str
    is_true_gray: bool
    noise_sigma: float
    md5: str
    dhash_bytes: bytes


class UnionFind:
    """Disjoint-set structure for clustering exact and near-duplicate images."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def infer_source_tag(filename: str) -> str:
    """Infer sub-dataset origin from filename naming conventions."""
    stem = Path(filename).stem
    if stem.startswith(("Tr-", "Te-")):
        return "nickparvar"
    if stem.startswith(("G_", "M_", "N_", "P_")) or stem.isdigit():
        return "nd5_figshare"
    if "no" in stem.lower() or stem.lower().startswith(("y", "pred")):
        return "br35h"
    if "(" in stem or stem.startswith(("gg", "m1", "m2", "m3", "p ")):
        return "sartaj"
    return "other"


def estimate_immerkaer_sigma(gray: np.ndarray) -> float:
    """Fast Immerkaer (1996) noise standard deviation estimator on [0, 255] grayscale."""
    h, w = gray.shape
    if h < 16 or w < 16:
        return 0.0
    g = gray.astype(np.float32)
    conv = (
        g[:-2, :-2] - 2.0 * g[:-2, 1:-1] + g[:-2, 2:]
        - 2.0 * g[1:-1, :-2] + 4.0 * g[1:-1, 1:-1] - 2.0 * g[1:-1, 2:]
        + g[2:, :-2] - 2.0 * g[2:, 1:-1] + g[2:, 2:]
    )
    return float(np.sum(np.abs(conv)) * np.sqrt(0.5 * np.pi) / (6.0 * (w - 2) * (h - 2)))


def compute_dhash_bytes(gray_im: Image.Image, size: int = 8) -> bytes:
    """Compute 64-bit difference hash packed into 8 bytes."""
    im = gray_im.resize((size + 1, size), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).reshape(-1)
    return np.packbits(bits).tobytes()


def scan_dataset(dataset_root: Path, dhash_size: int = 8) -> List[ImageRecord]:
    """Scan all Train/Test images and extract metadata, hashes, and noise estimates."""
    records: List[ImageRecord] = []
    idx = 0
    for split in ("Train", "Test"):
        split_dir = dataset_root / split
        if not split_dir.exists():
            continue
        for cls_name in CLASSES:
            cls_dir = split_dir / cls_name
            if not cls_dir.exists():
                continue
            for fp in sorted(cls_dir.iterdir()):
                if not fp.is_file():
                    continue
                with open(fp, "rb") as f:
                    md5 = hashlib.md5(f.read()).hexdigest()
                with Image.open(fp) as im:
                    mode = im.mode
                    w, h = im.size
                    raw = np.asarray(im)
                    if raw.ndim == 3 and raw.shape[2] >= 3:
                        is_true_gray = bool(
                            np.array_equal(raw[:, :, 0], raw[:, :, 1])
                            and np.array_equal(raw[:, :, 1], raw[:, :, 2])
                        )
                    else:
                        is_true_gray = True
                    gray_im = im.convert("L")
                    gray_arr = np.asarray(gray_im, dtype=np.uint8)
                    dhash_b = compute_dhash_bytes(gray_im, size=dhash_size)
                    sigma = estimate_immerkaer_sigma(gray_arr)

                rel = f"{split}/{cls_name}/{fp.name}"
                records.append(
                    ImageRecord(
                        idx=idx,
                        rel_path=rel,
                        abs_path=str(fp.resolve()),
                        orig_split=split,
                        label_4cls=cls_name,
                        label_binary=0 if cls_name == "notumor" else 1,
                        source_tag=infer_source_tag(fp.name),
                        width=w,
                        height=h,
                        mode=mode,
                        is_true_gray=is_true_gray,
                        noise_sigma=round(sigma, 4),
                        md5=md5,
                        dhash_bytes=dhash_b,
                    )
                )
                idx += 1
    return records


def _load_thumb(path: str, size: int = 128) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L").resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)


def cluster_duplicates(
    records: List[ImageRecord],
    max_hamming: int = 5,
    min_ssim: float = 0.90,
) -> Tuple[List[int], Dict[str, int]]:
    """Group exact MD5 duplicates and SSIM-confirmed perceptual near-duplicates."""
    n = len(records)
    uf = UnionFind(n)

    # 1. Exact MD5 grouping
    md5_buckets: Dict[str, List[int]] = {}
    for r in records:
        md5_buckets.setdefault(r.md5, []).append(r.idx)
    md5_dup_groups = 0
    for idxs in md5_buckets.values():
        if len(idxs) > 1:
            md5_dup_groups += 1
            for j in idxs[1:]:
                uf.union(idxs[0], j)

    # 2. Exact dHash grouping on MD5-unique representatives
    reps = [idxs[0] for idxs in md5_buckets.values()]
    dhash_buckets: Dict[bytes, List[int]] = {}
    for rep_idx in reps:
        dhash_buckets.setdefault(records[rep_idx].dhash_bytes, []).append(rep_idx)
    for idxs in dhash_buckets.values():
        if len(idxs) > 1:
            for j in idxs[1:]:
                uf.union(idxs[0], j)

    # 3. Hamming <= max_hamming between distinct dHash representatives, confirmed via SSIM
    dh_reps = [idxs[0] for idxs in dhash_buckets.values()]
    dh_matrix = np.vstack([np.frombuffer(records[i].dhash_bytes, dtype=np.uint8) for i in dh_reps])
    m = len(dh_reps)
    thumb_cache: Dict[int, np.ndarray] = {}
    candidate_pairs = 0
    confirmed_pairs = 0

    chunk = 256
    for start in range(0, m, chunk):
        end = min(start + chunk, m)
        xor_bytes = np.bitwise_xor(dh_matrix[start:end, None, :], dh_matrix[None, :, :])
        dists = POPCNT_LUT[xor_bytes].sum(axis=2)
        rows, cols = np.where((dists > 0) & (dists <= max_hamming))
        for r_off, c in zip(rows.tolist(), cols.tolist()):
            i_pos = start + r_off
            if c <= i_pos:
                continue
            idx_a, idx_b = dh_reps[i_pos], dh_reps[c]
            if uf.find(idx_a) == uf.find(idx_b):
                continue
            candidate_pairs += 1
            if idx_a not in thumb_cache:
                thumb_cache[idx_a] = _load_thumb(records[idx_a].abs_path)
            if idx_b not in thumb_cache:
                thumb_cache[idx_b] = _load_thumb(records[idx_b].abs_path)
            score = float(ssim(thumb_cache[idx_a], thumb_cache[idx_b], data_range=255))
            if score >= min_ssim:
                uf.union(idx_a, idx_b)
                confirmed_pairs += 1

    cluster_ids = [uf.find(i) for i in range(n)]
    stats = {
        "total_images": n,
        "md5_unique_images": len(reps),
        "md5_dup_groups": md5_dup_groups,
        "dhash_unique_hashes": m,
        "hamming_candidate_pairs": candidate_pairs,
        "ssim_confirmed_pairs": confirmed_pairs,
    }
    return cluster_ids, stats


def build_clean_manifest(
    dataset_root: str | Path,
    manifest_out: str | Path,
    report_out: str | Path,
    dhash_size: int = 8,
    max_hamming: int = 5,
    min_ssim: float = 0.90,
    split_ratios: Dict[str, float] | None = None,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict]:
    """Deduplicate dataset, resolve conflicts, and create leakage-free Train/Val/Test split."""
    if split_ratios is None:
        split_ratios = {"train": 0.70, "val": 0.15, "test": 0.15}

    root = Path(dataset_root)
    records = scan_dataset(root, dhash_size=dhash_size)
    cluster_ids, dedup_stats = cluster_duplicates(records, max_hamming=max_hamming, min_ssim=min_ssim)

    clusters: Dict[int, List[ImageRecord]] = {}
    for r, cid in zip(records, cluster_ids):
        clusters.setdefault(cid, []).append(r)

    kept_rows: List[Dict] = []
    dropped_binary_conflicts = 0
    dropped_duplicates = 0
    resolved_4cls_conflicts = 0

    for cid, members in sorted(clusters.items()):
        bin_labels = {m.label_binary for m in members}
        if len(bin_labels) > 1:
            # Binary label conflict (tumor vs notumor on identical/near-identical image): drop cluster completely
            dropped_binary_conflicts += len(members)
            continue

        four_labels = {m.label_4cls for m in members}
        if len(four_labels) > 1:
            resolved_4cls_conflicts += 1

        # Prefer highest resolution, then lowest noise, then non-Sartaj source
        best = max(
            members,
            key=lambda m: (
                m.width * m.height,
                -m.noise_sigma,
                1 if m.source_tag != "sartaj" else 0,
            ),
        )
        dropped_duplicates += len(members) - 1
        kept_rows.append(
            {
                "cluster_id": cid,
                "rel_path": best.rel_path,
                "abs_path": best.abs_path,
                "orig_split": best.orig_split,
                "label_4cls": best.label_4cls,
                "label_binary": best.label_binary,
                "source_tag": best.source_tag,
                "width": best.width,
                "height": best.height,
                "mode": best.mode,
                "is_true_gray": best.is_true_gray,
                "noise_sigma": best.noise_sigma,
                "md5": best.md5,
                "dhash_hex": best.dhash_bytes.hex(),
                "cluster_size": len(members),
            }
        )

    df = pd.DataFrame(kept_rows).reset_index(drop=True)

    # Stratified leakage-free split (train / val / test) at unique-cluster level
    val_test_ratio = split_ratios["val"] + split_ratios["test"]
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=val_test_ratio, random_state=seed)
    train_idx, temp_idx = next(sss1.split(df, df["label_4cls"]))

    test_share_of_temp = split_ratios["test"] / val_test_ratio
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=test_share_of_temp, random_state=seed)
    val_sub, test_sub = next(sss2.split(df.iloc[temp_idx], df.iloc[temp_idx]["label_4cls"]))
    val_idx = temp_idx[val_sub]
    test_idx = temp_idx[test_sub]

    df["split"] = ""
    df.loc[train_idx, "split"] = "train"
    df.loc[val_idx, "split"] = "val"
    df.loc[test_idx, "split"] = "test"

    # Strict leakage verification assertions
    train_md5 = set(df.loc[df["split"] == "train", "md5"])
    val_md5 = set(df.loc[df["split"] == "val", "md5"])
    test_md5 = set(df.loc[df["split"] == "test", "md5"])
    assert len(train_md5 & val_md5) == 0, "MD5 leakage train-val!"
    assert len(train_md5 & test_md5) == 0, "MD5 leakage train-test!"
    assert len(val_md5 & test_md5) == 0, "MD5 leakage val-test!"

    train_dh = set(df.loc[df["split"] == "train", "dhash_hex"])
    val_dh = set(df.loc[df["split"] == "val", "dhash_hex"])
    test_dh = set(df.loc[df["split"] == "test", "dhash_hex"])
    assert len(train_dh & val_dh) == 0, "dHash leakage train-val!"
    assert len(train_dh & test_dh) == 0, "dHash leakage train-test!"
    assert len(val_dh & test_dh) == 0, "dHash leakage val-test!"

    out_csv = Path(manifest_out)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    split_counts = (
        df.groupby(["split", "label_binary"]).size().unstack(fill_value=0).to_dict(orient="index")
    )
    four_cls_counts = (
        df.groupby(["split", "label_4cls"]).size().unstack(fill_value=0).to_dict(orient="index")
    )

    report = {
        **dedup_stats,
        "total_clusters": len(clusters),
        "dropped_binary_conflict_images": dropped_binary_conflicts,
        "dropped_duplicate_images": dropped_duplicates,
        "resolved_4cls_conflict_clusters": resolved_4cls_conflicts,
        "clean_unique_images": int(len(df)),
        "binary_split_counts": {str(k): {str(kk): int(vv) for kk, vv in v.items()} for k, v in split_counts.items()},
        "four_class_split_counts": {str(k): {str(kk): int(vv) for kk, vv in v.items()} for k, v in four_cls_counts.items()},
        "leakage_checks_passed": True,
    }
    return df, report
