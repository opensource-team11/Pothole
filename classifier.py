"""포트홀 이미지 분류기.

1) 학습된 모델(model.joblib)이 있으면:  HOG + LBP + 색상 히스토그램 특징 → SVM
2) 모델이 없으면:                     OpenCV 규칙 기반(어둡고 둥근 패임 영역 탐지)으로 추정

학습은 train.py 로 한다. 데이터 폴더 구조:
    dataset/pothole/*.jpg   (포트홀 사진)
    dataset/normal/*.jpg    (정상 도로 사진)
"""
import os

import cv2
import joblib
import numpy as np
from skimage.feature import hog, local_binary_pattern

IMG_SIZE = 128
MODEL_PATH = "model.joblib"
LABELS = {0: "normal", 1: "pothole"}


# ---------------------------------------------------------------- 특징 추출
def load_image(path_or_array):
    if isinstance(path_or_array, np.ndarray):
        img = path_or_array
    else:
        data = np.fromfile(path_or_array, dtype=np.uint8)  # 한글 경로 대응
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("이미지를 읽을 수 없습니다.")
    return img


def extract_features(img_bgr):
    img = cv2.resize(img_bgr, (IMG_SIZE, IMG_SIZE))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    # 형태(가장자리 방향) 특징
    f_hog = hog(gray, orientations=9, pixels_per_cell=(16, 16),
                cells_per_block=(2, 2), feature_vector=True)

    # 질감(표면 거칠기) 특징
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    f_lbp, _ = np.histogram(lbp, bins=10, range=(0, 10), density=True)

    # 색상(물웅덩이, 아스팔트 색) 특징
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    f_col = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4],
                         [0, 180, 0, 256, 0, 256]).flatten()
    f_col /= f_col.sum() + 1e-6

    return np.concatenate([f_hog, f_lbp, f_col]).astype(np.float32)


# ---------------------------------------------------------------- 규칙 기반
def heuristic_predict(img_bgr):
    """학습 모델이 없을 때 쓰는 간이 판별. 정확도가 낮으니 참고용."""
    img = cv2.resize(img_bgr, (320, 320))
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (7, 7), 0)

    # 주변보다 확연히 어두운 영역 = 패임 후보
    thr = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                cv2.THRESH_BINARY_INV, 51, 15)
    thr = cv2.morphologyEx(thr, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    thr = cv2.morphologyEx(thr, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best = 0.0
    total = 320 * 320
    for c in contours:
        area = cv2.contourArea(c)
        if area < total * 0.01 or area > total * 0.6:
            continue
        hull_area = cv2.contourArea(cv2.convexHull(c)) + 1e-6
        solidity = area / hull_area                     # 덩어리 모양일수록 1
        x, y, w, h = cv2.boundingRect(c)
        aspect = min(w, h) / max(w, h)                  # 둥글수록 1
        mask = np.zeros_like(gray)
        cv2.drawContours(mask, [c], -1, 255, -1)
        inside = cv2.mean(gray, mask=mask)[0]
        outside = cv2.mean(gray, mask=cv2.bitwise_not(mask))[0]
        contrast = max(0.0, (outside - inside) / 255.0)  # 안쪽이 어두울수록 큼
        size = min(1.0, area / (total * 0.08))
        score = 0.35 * solidity + 0.2 * aspect + 0.3 * min(1.0, contrast * 4) + 0.15 * size
        best = max(best, score)

    prob = float(np.clip((best - 0.45) / 0.4, 0, 1))
    return prob >= 0.5, prob


# ---------------------------------------------------------------- 분류기 클래스
class PotholeClassifier:
    def __init__(self, model_path=MODEL_PATH):
        self.model_path = model_path
        self.model = None
        self.reload()

    def reload(self):
        self.model = joblib.load(self.model_path) if os.path.exists(self.model_path) else None

    @property
    def method(self):
        return "svm" if self.model is not None else "heuristic"

    def predict(self, path_or_array, threshold=0.5):
        """반환: (포트홀 여부, 포트홀일 확률 0~1, 사용한 방법)"""
        img = load_image(path_or_array)
        if self.model is None:
            is_p, prob = heuristic_predict(img)
            return bool(is_p), round(prob, 4), "heuristic"
        feat = extract_features(img).reshape(1, -1)
        prob = float(self.model.predict_proba(feat)[0][1])
        return prob >= threshold, round(prob, 4), "svm"
