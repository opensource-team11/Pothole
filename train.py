"""포트홀 분류 모델 학습 스크립트.

사용법:
    python train.py --data dataset
    python train.py --data dataset --test-size 0.2 --out model.joblib

dataset/pothole, dataset/normal 두 폴더에 사진을 넣어 두면 된다.
(공개 데이터셋 예: Kaggle "Pothole Detection Dataset", "Pothole Image Dataset" 등)
"""
import argparse
import glob
import os

import joblib
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC

from classifier import extract_features, load_image

EXTS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp", "*.JPG", "*.JPEG", "*.PNG")


def load_folder(folder, label):
    files = sorted({f for e in EXTS for f in glob.glob(os.path.join(folder, e))})
    X, y = [], []
    for f in files:
        try:
            X.append(extract_features(load_image(f)))
            y.append(label)
        except Exception as ex:
            print(f"  건너뜀: {f} ({ex})")
    return X, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset")
    ap.add_argument("--out", default="model.joblib")
    ap.add_argument("--test-size", type=float, default=0.2)
    args = ap.parse_args()

    print("특징 추출 중...")
    Xp, yp = load_folder(os.path.join(args.data, "pothole"), 1)
    Xn, yn = load_folder(os.path.join(args.data, "normal"), 0)
    print(f"  포트홀 {len(Xp)}장, 정상 {len(Xn)}장")
    if min(len(Xp), len(Xn)) < 5:
        raise SystemExit("각 폴더에 최소 5장 이상의 사진이 필요합니다.")

    X, y = np.array(Xp + Xn), np.array(yp + yn)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=42)

    # SVM + 확률 보정(predict_proba 로 포트홀 확률을 얻기 위해)
    svm = CalibratedClassifierCV(SVC(kernel="rbf", class_weight="balanced"), cv=3, ensemble=False)
    pipe = make_pipeline(StandardScaler(), svm)
    p = "calibratedclassifiercv__estimator__"
    grid = GridSearchCV(pipe, {p + "C": [1, 10, 100], p + "gamma": ["scale", 1e-3, 1e-4]},
                        cv=min(5, int(min(np.bincount(y_tr)))), n_jobs=-1)
    print("학습 중 (하이퍼파라미터 탐색)...")
    grid.fit(X_tr, y_tr)
    print("  최적 파라미터:", grid.best_params_)

    pred = grid.predict(X_te)
    print("\n[테스트 결과]")
    print(classification_report(y_te, pred, target_names=["normal", "pothole"], digits=3))
    print("혼동행렬 (행: 실제, 열: 예측)\n", confusion_matrix(y_te, pred))

    # 전체 데이터로 다시 학습해서 저장
    final = grid.best_estimator_.fit(X, y)
    joblib.dump(final, args.out)
    print(f"\n모델 저장 완료 → {args.out}  (서버 실행 중이면 대시보드의 '모델 다시 불러오기' 클릭)")


if __name__ == "__main__":
    main()
