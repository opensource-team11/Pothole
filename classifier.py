"""포트홀 판별기 — 사용할 수 있는 방법 중 가장 좋은 것을 자동 선택

  1) YOLO (models/pothole.onnx 가 있으면)  : 포트홀 위치를 상자로 찾음. 가장 정확
  2) SVM  (model.joblib 이 있으면)         : 사진 전체를 포트홀/정상으로 분류 (train.py 로 학습)
  3) 규칙 기반 (아무 모델도 없을 때)        : 어둡고 둥근 패임 영역 탐지. 참고용

모델 경로는 환경변수로 바꿀 수 있다:  YOLO_MODEL, SVM_MODEL, YOLO_CONF(기본 0.35)
"""
import os

import cv2
import numpy as np

YOLO_MODEL = os.environ.get("YOLO_MODEL", "models/pothole.onnx")
SVM_MODEL = os.environ.get("SVM_MODEL", "model.joblib")
YOLO_CONF = float(os.environ.get("YOLO_CONF", "0.35"))
IMG_SIZE = 128
LABELS = {0: "normal", 1: "pothole"}


# ---------------------------------------------------------------- 이미지 읽기
def load_image(path_or_array):
    if isinstance(path_or_array, np.ndarray):
        img = path_or_array
    else:
        data = np.fromfile(path_or_array, dtype=np.uint8)  # 한글 경로 대응
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("이미지를 읽을 수 없습니다.")
    return img


# ---------------------------------------------------------------- SVM 특징 (train.py 와 공유)
def extract_features(img_bgr):
    from skimage.feature import hog, local_binary_pattern   # SVM 을 쓸 때만 필요

    img = cv2.resize(img_bgr, (IMG_SIZE, IMG_SIZE))
    gray = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    f_hog = hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True)
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    f_lbp, _ = np.histogram(lbp, bins=10, range=(0, 10), density=True)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    f_col = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
    f_col /= f_col.sum() + 1e-6
    return np.concatenate([f_hog, f_lbp, f_col]).astype(np.float32)


# ---------------------------------------------------------------- 규칙 기반
def heuristic_predict(img_bgr):
    """학습 모델이 없을 때 쓰는 간이 판별. 정확도가 낮으니 참고용."""
    img = cv2.resize(img_bgr, (320, 320))
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (7, 7), 0)
    thr = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 51, 15)
    thr = cv2.morphologyEx(thr, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    thr = cv2.morphologyEx(thr, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best = 0.0
    total = 320 * 320
    for c in contours:
        area = cv2.contourArea(c)
        if area < total * 0.01 or area > total * 0.6:
            continue
        solidity = area / (cv2.contourArea(cv2.convexHull(c)) + 1e-6)
        x, y, w, h = cv2.boundingRect(c)
        aspect = min(w, h) / max(w, h)
        mask = np.zeros_like(gray)
        cv2.drawContours(mask, [c], -1, 255, -1)
        contrast = max(0.0, (cv2.mean(gray, mask=cv2.bitwise_not(mask))[0] - cv2.mean(gray, mask=mask)[0]) / 255.0)
        size = min(1.0, area / (total * 0.08))
        best = max(best, 0.35 * solidity + 0.2 * aspect + 0.3 * min(1.0, contrast * 4) + 0.15 * size)

    prob = float(np.clip((best - 0.45) / 0.4, 0, 1))
    return prob >= 0.5, prob


# ---------------------------------------------------------------- 판별기
class PotholeClassifier:
    def __init__(self, yolo_path=YOLO_MODEL, svm_path=SVM_MODEL):
        self.yolo_path, self.svm_path = yolo_path, svm_path
        self.yolo = None
        self.svm = None
        self.load_error = None
        self.reload()

    def reload(self):
        self.yolo, self.svm, self.load_error = None, None, None
        if os.path.exists(self.yolo_path):
            try:
                from yolo_detector import YoloDetector
                self.yolo = YoloDetector(self.yolo_path, conf=YOLO_CONF)
                return
            except Exception as ex:   # 파일 손상, onnxruntime 미설치 등 → 다음 방법으로
                self.load_error = f"YOLO 모델을 불러오지 못했습니다: {ex}"
                print(" ✘", self.load_error)
        if os.path.exists(self.svm_path):
            try:
                import joblib
                self.svm = joblib.load(self.svm_path)
            except Exception as ex:
                self.load_error = f"SVM 모델을 불러오지 못했습니다: {ex}"
                print(" ✘", self.load_error)

    @property
    def method(self):
        return "yolo" if self.yolo else "svm" if self.svm is not None else "heuristic"

    def info(self):
        d = {"method": self.method, "error": self.load_error}
        if self.yolo:
            d.update(model=os.path.basename(self.yolo_path), classes=self.yolo.names,
                     input_size=list(self.yolo.imgsz), conf_threshold=self.yolo.conf)
        return d

    def predict(self, path_or_array):
        """반환: {'is_pothole': bool, 'confidence': 0~1, 'method': str, 'boxes': [...]}

        YOLO 는 상자 목록과 가장 높은 신뢰도를, 나머지는 사진 전체에 대한 확률을 준다."""
        img = load_image(path_or_array)
        if self.yolo:
            boxes = self.yolo.detect(img)
            conf = boxes[0]["conf"] if boxes else 0.0
            return {"is_pothole": bool(boxes), "confidence": round(conf, 4), "method": "yolo", "boxes": boxes}
        if self.svm is not None:
            prob = float(self.svm.predict_proba(extract_features(img).reshape(1, -1))[0][1])
            return {"is_pothole": prob >= 0.5, "confidence": round(prob, 4), "method": "svm", "boxes": []}
        is_p, prob = heuristic_predict(img)
        return {"is_pothole": bool(is_p), "confidence": round(prob, 4), "method": "heuristic", "boxes": []}
