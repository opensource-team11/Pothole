"""YOLO 포트홀 모델 학습 → ONNX 변환 → models/pothole.onnx 저장

이 스크립트는 ultralytics(PyTorch 포함)가 필요하므로 노트북이나 Google Colab 에서 실행한다.
웹서버에는 결과물인 models/pothole.onnx 파일만 올리면 된다 (서버에는 PyTorch 불필요).

준비:
    pip install -r requirements-train.txt

1) 데이터셋으로 학습 + 변환 (YOLO 형식 데이터셋의 data.yaml 필요)
    python train_yolo.py --data datasets/pothole/data.yaml
    python train_yolo.py --data datasets/pothole/data.yaml --model yolo11s.pt --epochs 80

2) 이미 학습된 가중치(.pt)를 변환만
    python train_yolo.py --export-only runs/detect/train/weights/best.pt

3) 변환된 모델로 사진 한 장 시험
    python train_yolo.py --test road.jpg

데이터셋 구하는 법: Roboflow Universe 에서 "pothole" 검색 → 데이터셋 선택 → Download →
형식 "YOLOv8"(또는 YOLO11) 선택 → zip 을 datasets/pothole 에 풀면 data.yaml 이 들어 있다.
"""
import argparse
import os
import shutil
import sys

OUT = "models/pothole.onnx"


def export(weights, imgsz):
    from ultralytics import YOLO

    model = YOLO(weights)
    path = model.export(format="onnx", imgsz=imgsz, simplify=True, dynamic=False)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    shutil.copy(path, OUT)
    size = os.path.getsize(OUT) / 1e6
    print(f"\n✔ ONNX 저장: {OUT} ({size:.1f}MB)  클래스: {model.names}")
    print("  웹서버를 다시 시작하거나 지도 화면의 '모델 다시 불러오기'를 누르면 적용됩니다.")


def train(data, model_name, epochs, imgsz, batch):
    from ultralytics import YOLO

    if not os.path.exists(data):
        sys.exit(f"data.yaml 을 찾을 수 없습니다: {data}")
    model = YOLO(model_name)          # 사전학습 가중치는 처음 실행할 때 자동 다운로드
    results = model.train(data=data, epochs=epochs, imgsz=imgsz, batch=batch,
                          patience=20, project="runs", name="pothole", exist_ok=True)
    best = os.path.join(str(results.save_dir), "weights", "best.pt")
    print(f"\n✔ 학습 완료: {best}")
    metrics = YOLO(best).val(data=data, imgsz=imgsz)
    print(f"  검증 mAP50={metrics.box.map50:.3f}  mAP50-95={metrics.box.map:.3f}")
    return best


def test(image):
    """서버와 똑같은 코드(yolo_detector.py)로 시험 → 결과 이미지를 저장."""
    import cv2

    from yolo_detector import YoloDetector, draw_boxes

    det = YoloDetector(OUT)
    img = cv2.imread(image)
    if img is None:
        sys.exit(f"이미지를 읽을 수 없습니다: {image}")
    boxes = det.detect(img)
    out = os.path.splitext(image)[0] + "_det.jpg"
    cv2.imwrite(out, draw_boxes(img, boxes))
    print(f"포트홀 {len(boxes)}개: {[b['conf'] for b in boxes]}  → {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="YOLO 포트홀 모델 학습·변환")
    ap.add_argument("--data", help="YOLO 데이터셋의 data.yaml")
    ap.add_argument("--model", default="yolo11n.pt", help="시작 가중치 (n: 가장 가벼움, s: 더 정확)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16, help="메모리 부족 오류가 나면 8 이나 4 로")
    ap.add_argument("--export-only", metavar="WEIGHTS", help="학습 없이 .pt → ONNX 변환만")
    ap.add_argument("--test", metavar="IMAGE", help="models/pothole.onnx 로 사진 한 장 시험")
    a = ap.parse_args()

    if a.test:
        test(a.test)
    elif a.export_only:
        export(a.export_only, a.imgsz)
    elif a.data:
        export(train(a.data, a.model, a.epochs, a.imgsz, a.batch), a.imgsz)
    else:
        ap.print_help()
