"""
objects.py -- R2 object list: YOLO11n (Ultralytics) on the node.

Output, as in the thesis plan:
    {"type": "objects", "objects": [{"class": "car", "bbox": [x, y, w, h], "confidence": 0.95}]}
bbox is top-left x, y plus width, height in pixels of the input image.
"""

import os

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# COCO class order used by every Ultralytics COCO model (the wire format stores this index)
COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]

# COCO prediction -> BDD100K evaluation class (classes without a clean match are not scored)
COCO_TO_BDD = {"person": "pedestrian", "bicycle": "bicycle", "car": "car", "motorcycle": "motorcycle",
               "bus": "bus", "truck": "truck", "train": "train", "traffic light": "traffic light"}


class Detector:
    def __init__(self, weights="weights/yolo11n.pt", imgsz=640, conf=0.25, classes=None, device=None):
        import torch
        from ultralytics import YOLO

        path = weights if os.path.isabs(weights) else os.path.join(HERE, weights)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.model = YOLO(path)          # downloads yolo11n.pt to weights/ on first use
        self.imgsz, self.conf = imgsz, conf
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.class_ids = [COCO_NAMES.index(c) for c in classes] if classes else None
        self(np.zeros((imgsz // 2, imgsz, 3), np.uint8))   # warm-up, so frame 0 has a fair latency

    def __call__(self, rgb):
        """rgb (H, W, 3) uint8 -> (objects, stages). stages = [(name, ms), ...]"""
        r = self.model.predict(np.ascontiguousarray(rgb[:, :, ::-1]), imgsz=self.imgsz, conf=self.conf,
                               classes=self.class_ids, device=self.device, verbose=False)[0]
        xyxy = r.boxes.xyxy.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        conf = r.boxes.conf.cpu().numpy()
        objects = [{"class": COCO_NAMES[c], "bbox": [float(a), float(b), float(c2 - a), float(d - b)],
                    "confidence": float(p)} for (a, b, c2, d), c, p in zip(xyxy, cls, conf)]
        stages = [("YOLO preprocess", r.speed["preprocess"]),
                  ("YOLO11n inference", r.speed["inference"]),
                  ("NMS", r.speed["postprocess"])]
        return objects, stages

    def input_shape(self, shape):
        """Network input (h, w) Ultralytics uses for an image of this shape: scaled letterbox,
        padded to a multiple of the 32-pixel stride (rectangular inference)."""
        H, W = shape
        r = self.imgsz / max(H, W)
        h, w = round(H * r), round(W * r)
        return h + (self.imgsz - h) % 32, w + (self.imgsz - w) % 32

    def gflops(self, shape):
        import torch
        from torch.utils.flop_counter import FlopCounterMode
        net = self.model.model
        h, w = self.input_shape(shape)
        x = torch.zeros(1, 3, h, w, device=next(net.parameters()).device, dtype=next(net.parameters()).dtype)
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            net(x)
        return fc.get_total_flops() / 1e9

    @property
    def n_params(self):
        return sum(p.numel() for p in self.model.model.parameters())
