import os
import re
import cv2
import numpy as np
import pytesseract
import tensorflow as tf

# Windows: point pytesseract at the installed program (skipped on other systems)
_WIN_TESS = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(_WIN_TESS):
    pytesseract.pytesseract.tesseract_cmd = _WIN_TESS

MEAN = np.array([123.68, 116.78, 103.94], dtype=np.float32)


def load_models(float_path="east_float_320.tflite", int8_path="east_model_int8.tflite"):
    models = {"float": tf.lite.Interpreter(model_path=float_path),
              "int8": tf.lite.Interpreter(model_path=int8_path)}
    for m in models.values():
        m.allocate_tensors()
    return models


def get_maps(interp):
    """Read both outputs as decimals, matched by name."""
    maps = {}
    for o in interp.get_output_details():
        out = interp.get_tensor(o["index"]).astype(np.float32)
        s, z = o["quantization"]
        if s != 0:
            out = s * (out - z)
        maps[o["name"]] = out[0]
    return maps["feature_fusion/Conv_7/Sigmoid"][:, :, 0], maps["feature_fusion/concat_3"]


def decode(score, geo, thresh=0.5, nms_thresh=0.4):
    boxes, confs = [], []
    for gy, gx in zip(*np.where(score > thresh)):
        top, right, bottom, left, angle = geo[gy, gx]
        ox, oy = gx * 4.0, gy * 4.0
        cos, sin = np.cos(angle), np.sin(angle)
        h, w = top + bottom, right + left
        end_x = ox + cos * right + sin * bottom
        end_y = oy - sin * right + cos * bottom
        boxes.append([int(end_x - w), int(end_y - h), int(w), int(h)])
        confs.append(float(score[gy, gx]))
    if not boxes:
        return []
    keep = cv2.dnn.NMSBoxes(boxes, confs, thresh, nms_thresh)
    return [boxes[i] for i in np.array(keep).flatten()]


def predict_letterbox(interp, img):
    """Run EAST on one image (aspect ratio kept); boxes in original pixels."""
    h0, w0 = img.shape[:2]
    s = 320 / max(h0, w0)
    nw, nh = round(w0 * s), round(h0 * s)
    small = cv2.resize(img, (nw, nh)).astype(np.float32) - MEAN
    x = np.zeros((320, 320, 3), np.float32)
    x[:nh, :nw] = small
    x = x[None]

    inp = interp.get_input_details()[0]
    if inp["dtype"] == np.uint8:
        sc, z = inp["quantization"]
        x = np.clip(np.round(x / sc + z), 0, 255).astype(np.uint8)
    interp.set_tensor(inp["index"], x)
    interp.invoke()

    score, geo = get_maps(interp)
    return [[b[0] / s, b[1] / s, b[2] / s, b[3] / s] for b in decode(score, geo)]


def _merge_boxes(boxes, overlap_thresh=0.6):
    """Drop boxes that are mostly inside a bigger box (duplicates from tile overlaps)."""
    boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
    kept = []
    for b in boxes:
        dup = False
        for k in kept:
            iw = min(b[0] + b[2], k[0] + k[2]) - max(b[0], k[0])
            ih = min(b[1] + b[3], k[1] + k[3]) - max(b[1], k[1])
            if iw > 0 and ih > 0 and iw * ih / min(b[2] * b[3], k[2] * k[3]) > overlap_thresh:
                dup = True
                break
        if not dup:
            kept.append(b)
    return kept


def predict_tiled(interp, img, tile=320, overlap=64):
    """Run EAST on overlapping tiles so small text stays at full size."""
    H, W = img.shape[:2]
    if max(H, W) <= tile:
        return predict_letterbox(interp, img)
    step = tile - overlap
    xs = list(range(0, max(W - tile, 0) + 1, step))
    ys = list(range(0, max(H - tile, 0) + 1, step))
    if xs[-1] + tile < W:
        xs.append(W - tile)
    if ys[-1] + tile < H:
        ys.append(H - tile)
    found = []
    for y0 in ys:
        for x0 in xs:
            for b in predict_letterbox(interp, img[y0:y0 + tile, x0:x0 + tile]):
                found.append([b[0] + x0, b[1] + y0, b[2], b[3]])
    return _merge_boxes(found)


def reading_order(boxes):
    """Group boxes into lines by vertical position, then sort left to right."""
    if not boxes:
        return []
    med_h = np.median([b[3] for b in boxes])
    boxes = sorted(boxes, key=lambda b: b[1] + b[3] / 2)
    lines, cur = [], [boxes[0]]
    for b in boxes[1:]:
        cy_cur = np.mean([c[1] + c[3] / 2 for c in cur])
        if abs((b[1] + b[3] / 2) - cy_cur) < 0.6 * med_h:
            cur.append(b)
        else:
            lines.append(cur)
            cur = [b]
    lines.append(cur)
    return [sorted(line, key=lambda b: b[0]) for line in lines]


def read_line(img, line, pad_x=16, pad_y=4, scale=3):
    """Crop one line of boxes, clean it up, read it with Tesseract."""
    H, W = img.shape[:2]
    x1 = max(0, int(min(b[0] for b in line) - pad_x))
    y1 = max(0, int(min(b[1] for b in line) - pad_y))
    x2 = min(W, int(max(b[0] + b[2] for b in line) + pad_x))
    y2 = min(H, int(max(b[1] + b[3] for b in line) + pad_y))
    if x2 - x1 < 3 or y2 - y1 < 3:
        return ""
    gray = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    if gray.mean() < 127:
        gray = 255 - gray
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return pytesseract.image_to_string(gray, config="--psm 7").strip()


def fix_bullets(line):
    """Turn a misread bullet (e, ®, *, |, ., -, ...) at the start of a line into a bullet."""
    return re.sub(r"^\s*[e®©*¢°«»|.\-]\s+(?=[A-Z])", "• ", line)


def ocr_image(interp, img, pad_x=16, pad_y=4):
    """Full pipeline: image -> EAST boxes -> lines -> text."""
    lines = reading_order(predict_letterbox(interp, img))
    return "\n".join(fix_bullets(read_line(img, l, pad_x, pad_y)) for l in lines)