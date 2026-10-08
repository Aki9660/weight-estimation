"""
src/data_loader.py  –  area-only feature extraction
"""

import os, re, glob
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from typing import Dict, List, Tuple, Optional

IMG_SIZE     = (224, 224)
WEIGHT_MIN_KG = 60.0
WEIGHT_MAX_KG = 600.0

# Only 6 area-based features (no head/middle/back split)
FEATURE_NAMES = [
    "body_area_ratio",   # segmented cattle pixels / total frame
    "bounding_width",    # bounding box width  / frame width
    "bounding_height",   # bounding box height / frame height
    "aspect_ratio",      # bounding box width  / height
    "solidity",          # contour area / convex-hull area  (body fullness)
    "extent",            # contour area / bounding-box area (how box-like)
]


# ── label parsing ──────────────────────────────────────────────────────────────

def _parse_weight(filename: str) -> Optional[float]:
    stem  = os.path.splitext(filename)[0]
    match = re.search(r'[_\-](?:s|r)[_\-](\d+(?:\.\d+)?)[_\-]', stem, re.I)
    if match:
        w = float(match.group(1))
        if 10 <= w <= 1500:
            return w
    parts = stem.split("_")
    start = 1 if (parts and len(parts[0]) >= 10 and parts[0].isdigit()) else 0
    adj   = parts[start:]
    if len(adj) >= 4:
        try:
            w = float(adj[3])
            if 10 <= w <= 1500:
                return w
        except ValueError:
            pass
    return None


def _parse_folder_weight(name: str) -> Optional[float]:
    m = re.search(r"(\d+(?:\.\d+)?)", name)
    if m:
        w = float(m.group(1))
        if 10 <= w <= 1500:
            return w
    return None


# ── mask helpers ───────────────────────────────────────────────────────────────

def _is_mask(path: str) -> bool:
    """True if the image is a solid-colour segmentation mask."""
    try:
        img = cv2.imread(path)
        if img is None:
            return False
        sample = img.reshape(-1, 3)[::max(1, img.size // 30_000)]
        pure   = {(0,255,0),(255,0,0),(0,0,255),(0,0,0),(255,255,255)}
        unique = set(map(tuple, sample))
        return len(unique - pure) / max(len(unique), 1) < 0.10
    except Exception:
        return False


def _mask_from_file(mask_path: str, size: Tuple) -> Optional[np.ndarray]:
    img = cv2.imread(mask_path)
    if img is None:
        return None
    green = ((img[:,:,0]<50)&(img[:,:,1]>200)&(img[:,:,2]<50)).astype(np.uint8)*255
    return cv2.resize(green, size, interpolation=cv2.INTER_NEAREST) if green.sum() else None


def _segment_otsu(img_bgr: np.ndarray) -> np.ndarray:
    gray    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7,7), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k       = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9,9))
    mask    = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=3)
    return   cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k, iterations=2)


def _largest_contour(mask):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max(cnts, key=cv2.contourArea) if cnts else None


# ── feature extraction ─────────────────────────────────────────────────────────

def extract_features(image_path: str) -> Dict[str, float]:
    """6 area-based features from one cattle image (no body-section split)."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(image_path)
    H, W = img.shape[:2]

    # Use pre-computed green-channel mask when available
    weight = _parse_weight(os.path.basename(image_path))
    mask   = None
    if weight is not None:
        wt = str(int(weight)) if weight == int(weight) else str(weight)
        cands = glob.glob(os.path.join(os.path.dirname(image_path),
                                       f"*_{wt}_*fuse.png"))
        if cands:
            mask = _mask_from_file(cands[0], (W, H))
    if mask is None:
        mask = _segment_otsu(img)

    cnt = _largest_contour(mask)
    if cnt is None or cv2.contourArea(cnt) < 100:
        return {n: 0.0 for n in FEATURE_NAMES}

    area         = cv2.contourArea(cnt)
    x, y, bw, bh = cv2.boundingRect(cnt)
    hull_area    = cv2.contourArea(cv2.convexHull(cnt))

    return {
        "body_area_ratio": area / float(H * W),
        "bounding_width":  bw   / W,
        "bounding_height": bh   / H,
        "aspect_ratio":    bw   / (bh + 1e-6),
        "solidity":        area / (hull_area + 1e-6),
        "extent":          area / (bw * bh + 1e-6),
    }


# ── image loader ───────────────────────────────────────────────────────────────

def load_image(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.resize(img, IMG_SIZE)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


# ── dataset discovery ──────────────────────────────────────────────────────────

def discover_labelled_images(data_dir: str) -> List[Tuple[str, float]]:
    records, exts = [], ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")

    for ext in exts:
        for p in glob.glob(os.path.join(data_dir, "**", ext), recursive=True):
            if _is_mask(p):
                continue
            w = _parse_weight(os.path.basename(p))
            if w is not None:
                records.append((p, w))

    return records


# ── full dataset loader ────────────────────────────────────────────────────────

def load_dataset(data_dir: str, test_size=0.2, random_state=42,
                 max_per_class=500, max_total=None) -> Dict:
    
    all_recs = discover_labelled_images(data_dir)
    if max_total:
        all_recs = all_recs[:max_total]

    # Cap per weight class
    from collections import defaultdict
    by_class = defaultdict(list)
    for p, w in all_recs:
        by_class[w].append(p)

    rng = np.random.default_rng(random_state)
    records = []
    for w, paths in sorted(by_class.items()):
        chosen = rng.choice(paths, min(len(paths), max_per_class), replace=False).tolist()
        records += [(p, w) for p in chosen]

    # Extract features and images
    feat_list, img_list, labels = [], [], []
    for path, w in records:
        try:
            feat_list.append([extract_features(path)[k] for k in FEATURE_NAMES])
            img_list.append(load_image(path))
            labels.append(w)
        except Exception:
            pass

    if len(labels) < 10:
        raise ValueError(f"Only {len(labels)} valid images — need ≥10.")

    X_feat = np.array(feat_list, dtype=np.float32)
    X_img  = np.array(img_list,  dtype=np.float32)
    y      = np.array(labels,    dtype=np.float32)

    tr, te = train_test_split(range(len(y)), test_size=test_size,
                               random_state=random_state, shuffle=True)
    return {
        "X_train_feat": X_feat[tr], "X_test_feat": X_feat[te],
        "X_train_img":  X_img[tr],  "X_test_img":  X_img[te],
        "y_train":      y[tr],      "y_test":      y[te],
        "feature_names":  FEATURE_NAMES,
        "weight_classes": sorted(set(labels)),
    }