"""
wire.py -- The binary message format on the node -> central link.

size_bytes in all metrics is len() of these messages, so the numbers are real
serialised sizes, not estimates. The same bytes go into the ROS 2 topics
(std_msgs/UInt8MultiArray), so Student 2 can decode them with this file.

Every message = 20-byte header + body (little endian):

    header   magic "SN" (2) | type u8 | version u8 | frame_id u32 | t_us u64 | body_len u32

    RGB        H u16, W u16, codec u8 (0 raw, 1 jpeg, 2 png) | pixels
    EVENTS     n u32, W u16, H u16, t0_us u64 | n x 8 B: x u16, y u16 (bit 15 = polarity), dt_us u32
    OBJECTS    n u16 | n x 10 B: class u8 (COCO id), conf u8 (/255), x u16, y u16, w u16, h u16
    OCCUPANCY  nz u16, nx u16, res_mm u16, x_min_cm i16, z_min_cm i16, codec u8
               (0 int8, 1 2-bit packed, 2 2-bit + zlib) | cells, row 0 = farthest row
    MASK       h u16, w u16, src_h u16, src_w u16, codec u8 (0 raw, 1 zlib) | uint8 trainIds
    FEATURES   n u8, src_h u16, src_w u16 | per tensor: C u16, h u16, w u16, scale f32 | int8 data
"""

import struct
import zlib

import cv2
import numpy as np

from representations.objects import COCO_NAMES

MAGIC = b"SN"
VERSION = 1
HEADER = struct.Struct("<2sBBIQI")
HEADER_BYTES = HEADER.size                     # 20

RGB, EVENTS, OBJECTS, OCCUPANCY, MASK, FEATURES = range(6)
TYPE_IDS = {"rgb": RGB, "events": EVENTS, "objects": OBJECTS, "occupancy": OCCUPANCY,
            "mask": MASK, "features": FEATURES}
TYPE_NAMES = {v: k for k, v in TYPE_IDS.items()}

RGB_CODECS = {"raw": 0, "jpeg": 1, "png": 2}
OCC_CODECS = {"int8": 0, "2bit": 1, "2bit_zlib": 2}
MASK_CODECS = {"raw": 0, "zlib": 1}

EVENT_REC = np.dtype([("x", "<u2"), ("y", "<u2"), ("dt", "<u4")])
OBJECT_REC = np.dtype([("cls", "u1"), ("conf", "u1"), ("x", "<u2"), ("y", "<u2"), ("w", "<u2"), ("h", "<u2")])
COCO_IDS = {n: i for i, n in enumerate(COCO_NAMES)}


# ─────────────────────────────────────────────────────────────────────────────
# 2-bit packing of occupancy cells: 0 free, 1 occupied, 2 unknown (-1)
# ─────────────────────────────────────────────────────────────────────────────

def pack_2bit(grid):
    codes = np.where(grid < 0, 2, grid).astype(np.uint8).ravel()
    codes = np.concatenate([codes, np.zeros((-len(codes)) % 4, np.uint8)])
    c = codes.reshape(-1, 4)
    return (c[:, 0] | (c[:, 1] << 2) | (c[:, 2] << 4) | (c[:, 3] << 6)).astype(np.uint8).tobytes()


def unpack_2bit(buf, n):
    b = np.frombuffer(buf, np.uint8)
    codes = np.stack([(b >> s) & 3 for s in (0, 2, 4, 6)], axis=1).ravel()[:n]
    return np.where(codes == 2, -1, codes).astype(np.int8)


# ─────────────────────────────────────────────────────────────────────────────
# Encode (node side)
# ─────────────────────────────────────────────────────────────────────────────

def encode(rep, frame_id, t, **opt):
    """Representation dict -> message bytes. opt holds the codec settings from the config."""
    kind = rep["type"]
    body = _ENCODERS[kind](rep, **opt)
    return HEADER.pack(MAGIC, TYPE_IDS[kind], VERSION, frame_id, int(round(t * 1e6)), len(body)) + body


def _enc_rgb(rep, rgb_codec="raw", jpeg_quality=90, **_):
    img = rep["image"]
    H, W = img.shape[:2]
    if rgb_codec == "raw":
        data = np.ascontiguousarray(img).tobytes()
    else:
        ext, params = (".jpg", [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)]) if rgb_codec == "jpeg" else (".png", [])
        ok, enc = cv2.imencode(ext, img[:, :, ::-1], params)
        data = enc.tobytes()
    return struct.pack("<HHB", H, W, RGB_CODECS[rgb_codec]) + data


def _enc_events(rep, **_):
    ev = rep["events"]
    H, W = rep["shape"]
    t0 = int(rep["t0_us"])
    rec = np.empty(len(ev), EVENT_REC)
    rec["x"] = ev["x"]
    rec["y"] = ev["y"] | np.where(ev["p"] > 0, 0x8000, 0).astype(np.uint16)
    rec["dt"] = np.clip(ev["t"] - t0, 0, 2**32 - 1)
    return struct.pack("<IHHQ", len(ev), W, H, t0) + rec.tobytes()


def _enc_objects(rep, **_):
    objs = rep["objects"]
    rec = np.zeros(len(objs), OBJECT_REC)
    for i, o in enumerate(objs):
        x, y, w, h = o["bbox"]
        rec[i] = (COCO_IDS[o["class"]], int(round(o["confidence"] * 255)),
                  max(0, round(x)), max(0, round(y)), round(w), round(h))
    return struct.pack("<H", len(objs)) + rec.tobytes()


def _enc_occupancy(rep, occ_codec="2bit", **_):
    g = rep["grid"]
    nz, nx = g.shape
    head = struct.pack("<HHHhhB", nz, nx, int(round(rep["res"] * 1000)),
                       int(round(rep["x_min"] * 100)), int(round(rep["z_min"] * 100)), OCC_CODECS[occ_codec])
    if occ_codec == "int8":
        return head + g.astype(np.int8).tobytes()
    data = pack_2bit(g)
    return head + (zlib.compress(data, 6) if occ_codec == "2bit_zlib" else data)


def _enc_mask(rep, mask_codec="zlib", **_):
    m = np.ascontiguousarray(rep["mask"], np.uint8)
    h, w = m.shape
    sh, sw = rep["src_shape"]
    data = m.tobytes()
    if mask_codec == "zlib":
        data = zlib.compress(data, 6)
    return struct.pack("<HHHHB", h, w, sh, sw, MASK_CODECS[mask_codec]) + data


def _enc_features(rep, **_):
    sh, sw = rep["src_shape"]
    parts = [struct.pack("<BHH", len(rep["tensors"]), sh, sw)]
    for f in rep["tensors"]:
        C, h, w = f.shape
        scale = float(np.abs(f).max()) / 127 or 1.0
        q = np.clip(np.round(f / scale), -127, 127).astype(np.int8)
        parts.append(struct.pack("<HHHf", C, h, w, scale) + q.tobytes())
    return b"".join(parts)


_ENCODERS = {"rgb": _enc_rgb, "events": _enc_events, "objects": _enc_objects,
             "occupancy": _enc_occupancy, "mask": _enc_mask, "features": _enc_features}


# ─────────────────────────────────────────────────────────────────────────────
# Decode (central side)
# ─────────────────────────────────────────────────────────────────────────────

def decode(buf):
    """Message bytes -> representation dict (plus frame_id and t)."""
    magic, type_id, version, frame_id, t_us, n = HEADER.unpack_from(buf, 0)
    if magic != MAGIC or version != VERSION:
        raise ValueError("not a smart sensor node message")
    body = memoryview(buf)[HEADER_BYTES:HEADER_BYTES + n]
    rep = _DECODERS[type_id](bytes(body))
    rep.update(type=TYPE_NAMES[type_id], frame_id=frame_id, t=t_us / 1e6)
    return rep


def _dec_rgb(b):
    H, W, codec = struct.unpack_from("<HHB", b)
    data = b[5:]
    if codec == RGB_CODECS["raw"]:
        img = np.frombuffer(data, np.uint8).reshape(H, W, 3)
    else:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
    return {"image": np.ascontiguousarray(img)}


def _dec_events(b):
    n, W, H, t0 = struct.unpack_from("<IHHQ", b)
    rec = np.frombuffer(b, EVENT_REC, count=n, offset=16)
    ev = np.zeros(n, dtype=[("x", "<u2"), ("y", "<u2"), ("t", "<i8"), ("p", "i1")])
    ev["x"] = rec["x"]
    ev["y"] = rec["y"] & 0x7FFF
    ev["t"] = rec["dt"].astype(np.int64) + t0
    ev["p"] = np.where(rec["y"] & 0x8000, 1, -1)
    return {"events": ev, "shape": (H, W), "t0_us": t0}


def _dec_objects(b):
    (n,) = struct.unpack_from("<H", b)
    rec = np.frombuffer(b, OBJECT_REC, count=n, offset=2)
    return {"objects": [{"class": COCO_NAMES[r["cls"]], "bbox": [int(r["x"]), int(r["y"]), int(r["w"]), int(r["h"])],
                         "confidence": r["conf"] / 255} for r in rec]}


def _dec_occupancy(b):
    nz, nx, res_mm, x_min_cm, z_min_cm, codec = struct.unpack_from("<HHHhhB", b)
    data = b[11:]
    if codec == OCC_CODECS["int8"]:
        g = np.frombuffer(data, np.int8)
    else:
        g = unpack_2bit(zlib.decompress(data) if codec == OCC_CODECS["2bit_zlib"] else data, nz * nx)
    return {"grid": g.reshape(nz, nx).copy(), "res": res_mm / 1000, "x_min": x_min_cm / 100, "z_min": z_min_cm / 100}


def _dec_mask(b):
    h, w, sh, sw, codec = struct.unpack_from("<HHHHB", b)
    data = b[9:]
    if codec == MASK_CODECS["zlib"]:
        data = zlib.decompress(data)
    return {"mask": np.frombuffer(data, np.uint8).reshape(h, w).copy(), "src_shape": (sh, sw)}


def _dec_features(b):
    n, sh, sw = struct.unpack_from("<BHH", b)
    off, tensors = 5, []
    for _ in range(n):
        C, h, w, scale = struct.unpack_from("<HHHf", b, off)
        off += 10
        q = np.frombuffer(b, np.int8, count=C * h * w, offset=off)
        off += C * h * w
        tensors.append(q.reshape(C, h, w).astype(np.float32) * scale)
    return {"tensors": tensors, "src_shape": (sh, sw)}


_DECODERS = {RGB: _dec_rgb, EVENTS: _dec_events, OBJECTS: _dec_objects,
             OCCUPANCY: _dec_occupancy, MASK: _dec_mask, FEATURES: _dec_features}


def as_json_like(rep, max_items=3):
    """Short human-readable view of a representation, in the dict layout of the thesis plan."""
    k = rep["type"]
    if k == "rgb":
        return {"type": "rgb", "image": f"ndarray{rep['image'].shape}"}
    if k == "events":
        ev = rep["events"][:max_items]
        return {"type": "events", "events": [{"x": int(e["x"]), "y": int(e["y"]), "t": int(e["t"]),
                                              "polarity": int(e["p"])} for e in ev] + ["..."]}
    if k == "objects":
        return {"type": "objects", "objects": rep["objects"][:max_items]}
    if k == "occupancy":
        return {"type": "occupancy", "grid": f"ndarray{rep['grid'].shape} (0 free, 1 occupied, -1 unknown)"}
    if k == "mask":
        return {"type": "mask", "mask": f"ndarray{rep['mask'].shape} Cityscapes trainId"}
    return {"type": "features", "tensors": [f"ndarray{t.shape}" for t in rep["tensors"]]}
