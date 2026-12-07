"""YOLO 포트홀 탐지 — ONNX Runtime 으로 실행 (PyTorch 불필요)

학습·변환은 train_yolo.py (ultralytics) 로 하고, 서버는 변환된 .onnx 파일만 읽는다.
PyTorch(수백 MB~GB)가 없어도 돌아가서 무료 클라우드(메모리 512MB)에도 올릴 수 있다.

지원하는 모델 출력 형식
  - YOLOv8 / YOLO11 계열        : (1, 4+클래스수[+32], 8400)  → 직접 NMS
  - YOLO26·YOLOv10 등 end-to-end : (1, 300, 6[+32])            → NMS 없이 사용
  (+32 는 분할(seg) 모델의 마스크 계수. 상자만 쓰므로 무시한다)
"""
import ast
import os
import threading

import cv2
import numpy as np


def parse_names(raw):
    """ultralytics 가 ONNX 메타데이터에 넣는 "{0: 'pothole'}" 문자열을 dict 로."""
    if not raw:
        return {0: "pothole"}
    try:
        names = ast.literal_eval(raw)
        if isinstance(names, dict) and names:
            return {int(k): str(v) for k, v in names.items()}
        if isinstance(names, (list, tuple)) and names:
            return {i: str(v) for i, v in enumerate(names)}
    except (ValueError, SyntaxError):
        pass
    return {0: "pothole"}


def letterbox(img, new_hw=(640, 640), color=(114, 114, 114)):
    """비율을 유지한 채 new_hw 안에 맞추고 남는 부분은 회색으로 채운다."""
    h, w = img.shape[:2]
    nh, nw = new_hw
    r = min(nh / h, nw / w)
    rh, rw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_LINEAR) if (rh, rw) != (h, w) else img
    top = (nh - rh) // 2
    left = (nw - rw) // 2
    out = cv2.copyMakeBorder(resized, top, nh - rh - top, left, nw - rw - left,
                             cv2.BORDER_CONSTANT, value=color)
    return out, r, (left, top)


def postprocess(raw, nc, conf_thr, iou_thr, ratio, pad, orig_hw, max_det=50):
    """모델 출력 → 원본 이미지 좌표의 상자 목록 [(x1, y1, x2, y2, conf, cls), ...]"""
    out = np.asarray(raw)
    if out.ndim == 3:
        out = out[0]
    if out.ndim != 2:
        raise ValueError(f"예상하지 못한 모델 출력 형태: {np.asarray(raw).shape}")

    if out.shape[0] < out.shape[1]:
        # YOLOv8/11: (4+nc[+32], N) → 행 = 후보 상자
        pred = out.T
        scores_all = pred[:, 4:4 + nc]
        cls = scores_all.argmax(axis=1)
        conf = scores_all[np.arange(len(pred)), cls]
        keep = conf >= conf_thr
        pred, cls, conf = pred[keep], cls[keep], conf[keep]
        if len(pred) == 0:
            return []
        cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
        # 클래스별 NMS: 클래스마다 좌표를 멀리 띄워서 한 번에 처리
        offset = cls[:, None].astype(np.float32) * 4096.0
        b = xyxy + offset
        rects = [[float(x1), float(y1), float(x2 - x1), float(y2 - y1)] for x1, y1, x2, y2 in b]
        idx = cv2.dnn.NMSBoxes(rects, conf.astype(float).tolist(), conf_thr, iou_thr)
        idx = np.array(idx).reshape(-1) if len(idx) else np.array([], dtype=int)
        xyxy, conf, cls = xyxy[idx], conf[idx], cls[idx]
    else:
        # end-to-end: (N, 6[+32]) = x1, y1, x2, y2, score, class
        keep = out[:, 4] >= conf_thr
        out = out[keep]
        if len(out) == 0:
            return []
        xyxy, conf, cls = out[:, :4], out[:, 4], out[:, 5].astype(int)

    # 레터박스 좌표 → 원본 좌표
    left, top = pad
    xyxy = xyxy.copy()
    xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - left) / ratio
    xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - top) / ratio
    oh, ow = orig_hw
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, ow)
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, oh)

    order = np.argsort(-conf)[:max_det]
    return [(float(xyxy[i, 0]), float(xyxy[i, 1]), float(xyxy[i, 2]), float(xyxy[i, 3]),
             float(conf[i]), int(cls[i])) for i in order
            if xyxy[i, 2] - xyxy[i, 0] >= 2 and xyxy[i, 3] - xyxy[i, 1] >= 2]


class YoloDetector:
    def __init__(self, model_path, conf=0.35, iou=0.5):
        import onnxruntime as ort   # 모델이 있을 때만 필요

        so = ort.SessionOptions()
        threads = int(os.environ.get("ORT_THREADS", "0"))   # 0 = 자동. 무료 서버는 1 권장
        if threads > 0:
            so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(model_path, sess_options=so, providers=["CPUExecutionProvider"])

        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        h, w = inp.shape[2], inp.shape[3]
        self.imgsz = (h if isinstance(h, int) else 640, w if isinstance(w, int) else 640)

        self.names = parse_names(self.sess.get_modelmeta().custom_metadata_map.get("names"))
        self.nc = len(self.names)
        # 클래스 이름에 'pothole' 이 들어간 것만 포트홀로 센다. 없으면 모든 클래스를 포트홀로 간주
        hits = {i for i, n in self.names.items() if "pothole" in n.lower()}
        self.pothole_classes = hits or set(self.names)
        self.conf, self.iou = conf, iou
        self._lock = threading.Lock()   # 여러 요청이 동시에 와도 추론은 한 번에 하나씩

    def detect(self, img_bgr):
        """반환: [{'box': [x1, y1, x2, y2], 'conf': 0.87, 'label': 'pothole'}, ...] (신뢰도 높은 순)"""
        lb, ratio, pad = letterbox(img_bgr, self.imgsz)
        x = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        with self._lock:
            raw = self.sess.run(None, {self.input_name: x})[0]
        dets = postprocess(raw, self.nc, self.conf, self.iou, ratio, pad, img_bgr.shape[:2])
        return [{"box": [round(v, 1) for v in d[:4]], "conf": round(d[4], 4),
                 "label": self.names.get(d[5], str(d[5]))}
                for d in dets if d[5] in self.pothole_classes]


def draw_boxes(img_bgr, dets):
    """탐지 상자를 그린 사본을 반환."""
    out = img_bgr.copy()
    t = max(2, round(min(out.shape[:2]) / 300))
    for d in dets:
        x1, y1, x2, y2 = (int(v) for v in d["box"])
        cv2.rectangle(out, (x1, y1), (x2, y2), (40, 40, 230), t)
        label = f'{d["label"]} {d["conf"]:.2f}'
        fs = t / 3
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, t // 2))
        y_text = max(th + 4, y1)
        cv2.rectangle(out, (x1, y_text - th - 4), (x1 + tw + 4, y_text), (40, 40, 230), -1)
        cv2.putText(out, label, (x1 + 2, y_text - 3), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255),
                    max(1, t // 2), cv2.LINE_AA)
    return out
