"""
accuracy.py -- Scores for what the central unit ends up with, per representation.

    objects    BDD100K boxes   -> per frame: F1 at IoU 0.5;  over the run: mAP@0.5
    mask       Cityscapes GT   -> mIoU over the 19 classes (accumulated confusion matrix)
    occupancy  KITTI LiDAR grid or Cityscapes GT-mask grid -> mIoU over {free, occupied},
               on cells the ground truth knows (unknown predictions count as wrong)

Where a source has no ground truth for a product, its score is NaN ("n/a").
"""

from collections import defaultdict

import numpy as np

from representations.objects import COCO_TO_BDD
from representations.occupancy import FREE, OCCUPIED, grid_from_lidar, grid_from_mask

N_CLASSES = 19
BDD_EVAL = ("pedestrian", "car", "truck", "bus", "bicycle", "motorcycle", "train", "traffic light")


def box_iou(a, b):
    """a (N,4), b (M,4) as x, y, w, h -> (N, M) IoU."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a, b = np.asarray(a, float), np.asarray(b, float)
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2) - np.maximum(a[:, None, 0], b[:, 0]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2) - np.maximum(a[:, None, 1], b[:, 1]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + b[:, 2] * b[:, 3] - inter
    return inter / np.maximum(union, 1e-9)


def match(preds, gts, thr=0.5):
    """Greedy matching per class by confidence. -> list of (class, confidence, is_tp), n_gt per class"""
    out, n_gt = [], defaultdict(int)
    for g in gts:
        n_gt[g["class"]] += 1
    for cls in set(p["class"] for p in preds) | set(n_gt):
        P = sorted([p for p in preds if p["class"] == cls], key=lambda p: -p["confidence"])
        G = [g for g in gts if g["class"] == cls]
        iou = box_iou([p["bbox"] for p in P], [g["bbox"] for g in G])
        used = np.zeros(len(G), bool)
        for i, p in enumerate(P):
            j = -1
            if len(G):
                cand = np.where(~used, iou[i], -1)
                j = int(cand.argmax())
            tp = j >= 0 and cand[j] >= thr
            if tp:
                used[j] = True
            out.append((cls, p["confidence"], tp))
    return out, n_gt


def matched_gt(preds, gts, thr=0.5):
    """Which ground-truth boxes were found (same class, IoU >= thr, greedy by confidence). -> bool array"""
    found = np.zeros(len(gts), bool)
    for cls in set(g["class"] for g in gts):
        gi = [i for i, g in enumerate(gts) if g["class"] == cls]
        P = sorted([p for p in preds if p["class"] == cls], key=lambda p: -p["confidence"])
        iou = box_iou([p["bbox"] for p in P], [gts[i]["bbox"] for i in gi])
        for row in iou:
            cand = np.where(found[gi], -1, row)
            if len(cand) and cand.max() >= thr:
                found[gi[int(cand.argmax())]] = True
    return found


def average_precision(records, n_gt):
    """All-point interpolated AP from (confidence, is_tp) records."""
    if n_gt == 0:
        return np.nan
    if not records:
        return 0.0
    rec = sorted(records, key=lambda r: -r[0])
    tp = np.cumsum([r[1] for r in rec])
    fp = np.cumsum([not r[1] for r in rec])
    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.concatenate([[0], recall, [1]])
    mpre = np.concatenate([[0], precision, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def to_bdd(objects):
    return [{**o, "class": COCO_TO_BDD[o["class"]]} for o in objects if o["class"] in COCO_TO_BDD]


def occupancy_miou(pred, gt):
    """mIoU over free and occupied, on cells the ground truth knows. -> (miou, iou_free, iou_occ)"""
    known = gt >= 0
    ious = []
    for c in (FREE, OCCUPIED):
        p, g = (pred == c) & known, (gt == c) & known
        union = (p | g).sum()
        ious.append(np.nan if union == 0 else (p & g).sum() / union)
    return float(np.nanmean(ious)) if not np.all(np.isnan(ious)) else np.nan, ious[0], ious[1]


def seg_confusion(pred, gt):
    ok = gt < N_CLASSES
    return np.bincount(gt[ok].astype(np.int64) * N_CLASSES + pred[ok], minlength=N_CLASSES ** 2
                       ).reshape(N_CLASSES, N_CLASSES)


def miou_from_confusion(cm):
    tp = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - tp
    present = cm.sum(1) > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = tp / union
    return float(np.nanmean(iou[present])) if present.any() else np.nan


class Evaluator:
    def __init__(self, cfg):
        from representations.occupancy import GridSpec
        self.spec = GridSpec.from_cfg(cfg["node"]["occupancy"])
        self.occ = cfg["node"]["occupancy"]
        self._gt_grid = (None, None)
        self.det = defaultdict(lambda: defaultdict(list))     # mode -> class -> [(conf, tp)]
        self.n_gt = defaultdict(lambda: defaultdict(int))     # mode -> class -> count
        self.cm = defaultdict(lambda: np.zeros((N_CLASSES, N_CLASSES), np.int64))

    def gt_occupancy(self, frame):
        """Ground-truth grid for the frame (None without suitable ground truth). Cached per frame."""
        if self._gt_grid[0] == frame.idx:
            return self._gt_grid[1]
        o, g = self.occ, None
        if "lidar" in frame.gt:
            g = grid_from_lidar(frame.gt["lidar"], frame.camera, self.spec, o["col_bin"], o["obstacle_thickness"])
        elif "seg" in frame.gt:
            g = grid_from_mask(frame.gt["seg"], frame.camera, self.spec, o["col_bin"], o["min_obstacle_rows"],
                               o["obstacle_thickness"])
        self._gt_grid = (frame.idx, g)
        return g

    def score(self, frame, result):
        """Per-frame scores of one CentralResult. Accumulates run-level statistics."""
        s = {"obj_f1": np.nan, "occ_miou": np.nan, "occ_iou_free": np.nan, "occ_iou_occ": np.nan,
             "seg_miou": np.nan}
        p, mode = result.products, result.mode

        if p.get("objects") is not None and "boxes" in frame.gt:
            gts = [g for g in frame.gt["boxes"] if g["class"] in BDD_EVAL]
            recs, n_gt = match(to_bdd(p["objects"]), gts)
            for cls, conf, tp in recs:
                self.det[mode][cls].append((conf, tp))
            for cls, n in n_gt.items():
                self.n_gt[mode][cls] += n
            tp = sum(r[2] for r in recs)
            n_pred, n_true = len(recs), sum(n_gt.values())
            s["obj_f1"] = 2 * tp / (n_pred + n_true) if n_pred + n_true else 1.0

        gt_grid = self.gt_occupancy(frame) if p.get("occupancy") is not None else None
        if gt_grid is not None:
            s["occ_miou"], s["occ_iou_free"], s["occ_iou_occ"] = occupancy_miou(p["occupancy"], gt_grid)

        if p.get("mask") is not None and "seg" in frame.gt:
            cm = seg_confusion(p["mask"], frame.gt["seg"])
            self.cm[mode] += cm
            s["seg_miou"] = miou_from_confusion(cm)
        return s

    def run_scores(self, mode):
        """Run-level mAP@0.5 and segmentation mIoU for one mode."""
        aps = [average_precision(self.det[mode][c], self.n_gt[mode][c]) for c in BDD_EVAL]
        aps = [a for a in aps if not np.isnan(a)]
        return {"map50": float(np.mean(aps)) if aps else np.nan,
                "seg_miou_run": miou_from_confusion(self.cm[mode]) if self.cm[mode].sum() else np.nan}
