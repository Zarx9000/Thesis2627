"""
segmentation.py -- SegFormer-B0 (Cityscapes) split into its two halves.

    encoder  image -> 4 feature maps (strides 4, 8, 16, 32; 32/64/160/256 channels)   = R5 cut
    head     4 feature maps -> 19-class logits -> class mask                           = R4 cut
    grid     class mask -> occupancy grid (occupancy.py)                                = R3 cut

Splitting the network shows what "split computing" costs: the feature maps the
encoder produces are often LARGER than the image that went in.
"""

import time

import cv2
import numpy as np

CLASSES = ["road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign",
           "vegetation", "terrain", "sky", "person", "rider", "car", "truck", "bus", "train",
           "motorcycle", "bicycle"]
PALETTE = np.array([
    (128, 64, 128), (244, 35, 232), (70, 70, 70), (102, 102, 156), (190, 153, 153), (153, 153, 153),
    (250, 170, 30), (220, 220, 0), (107, 142, 35), (152, 251, 152), (70, 130, 180), (220, 20, 60),
    (255, 0, 0), (0, 0, 142), (0, 0, 70), (0, 60, 100), (0, 80, 100), (0, 0, 230), (119, 11, 32),
], np.uint8)

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def colorize(mask):
    out = np.zeros(mask.shape + (3,), np.uint8)
    ok = mask < len(PALETTE)
    out[ok] = PALETTE[mask[ok]]
    return out


def _ms(t0):
    return (time.perf_counter() - t0) * 1000


class Segmenter:
    def __init__(self, model="nvidia/segformer-b0-finetuned-cityscapes-1024-1024", input_width=1024, device=None):
        import torch
        from transformers import SegformerForSemanticSegmentation

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SegformerForSemanticSegmentation.from_pretrained(model).to(self.device).eval()
        self.input_width = int(input_width)
        dummy = np.zeros((256, 512, 3), np.uint8)
        self.head(self.encode(dummy)[0], dummy.shape[:2])     # warm-up

    def input_shape(self, shape):
        H, W = shape
        w = self.input_width
        return max(32, int(round(w * H / W / 32)) * 32), w

    def encode(self, rgb):
        """rgb -> (list of 4 float32 arrays (C, h, w), stages)"""
        t0 = time.perf_counter()
        h, w = self.input_shape(rgb.shape[:2])
        x = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
        x = (x - MEAN) / STD
        px = self.torch.from_numpy(x.transpose(2, 0, 1)[None].copy()).to(self.device)
        t_pre = _ms(t0)
        t0 = time.perf_counter()
        with self.torch.no_grad():
            out = self.model.segformer(px, output_hidden_states=True, return_dict=True)
        feats = [f[0].float().cpu().numpy() for f in out.hidden_states]
        return feats, [("SegFormer preprocess", t_pre), ("SegFormer encoder", _ms(t0))]

    def head(self, feats, out_shape=None):
        """
        4 feature maps -> (class mask uint8, stages). The mask is at out_shape, or at the
        head's own resolution (1/4 of the network input) when out_shape is None, which is
        what a node would send without spending time on upsampling.
        """
        t0 = time.perf_counter()
        hs = [self.torch.from_numpy(np.ascontiguousarray(f))[None].to(self.device) for f in feats]
        with self.torch.no_grad():
            logits = self.model.decode_head(hs)
        t_head = _ms(t0)
        t0 = time.perf_counter()
        with self.torch.no_grad():
            if out_shape is not None:
                logits = self.torch.nn.functional.interpolate(logits, size=tuple(out_shape), mode="bilinear",
                                                              align_corners=False)
            mask = logits.argmax(1)[0].to(self.torch.uint8).cpu().numpy()
        return mask, [("SegFormer head", t_head), ("upsample + argmax" if out_shape is not None else "argmax", _ms(t0))]

    def gflops(self, shape):
        """Encoder + head GFLOPs for an image of this shape at the current input_width."""
        from torch.utils.flop_counter import FlopCounterMode
        h, w = self.input_shape(shape)
        x = self.torch.zeros(1, 3, h, w, device=self.device)
        with self.torch.no_grad(), FlopCounterMode(display=False) as fc:
            enc = self.model.segformer(x, output_hidden_states=True, return_dict=True)
            self.model.decode_head(enc.hidden_states)
        return fc.get_total_flops() / 1e9

    @property
    def n_params(self):
        return sum(p.numel() for p in self.model.parameters())


def downsample_mask(mask, factor):
    """Class mask at 1/factor resolution (nearest neighbour keeps valid class ids)."""
    H, W = mask.shape
    return cv2.resize(mask, (max(1, W // factor), max(1, H // factor)), interpolation=cv2.INTER_NEAREST)


def upsample_mask(mask, shape):
    return cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
