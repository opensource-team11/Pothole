# Google Colab에서 YOLO 포트홀 모델 학습하기

노트북 CPU로 학습하면 몇 시간이 걸리므로, 무료 GPU를 쓸 수 있는 Google Colab에서 학습하고
결과 모델(`models/pothole.onnx`)만 웹서버에 넣습니다.

## 1. 데이터셋

[Roboflow Universe](https://universe.roboflow.com)에서 `pothole`을 검색해 데이터셋을 고르고,
**Download Dataset → 형식 YOLOv11(또는 YOLOv8) → zip** 으로 받습니다.

## 2. Colab 준비

1. 새 노트 → **런타임 → 런타임 유형 변경 → T4 GPU**
2. 왼쪽 📁에 데이터셋 zip, `train_yolo.py`, `yolo_detector.py` 업로드

## 3. 학습 셀

```python
# 셀 1: 라이브러리 + GPU 확인
!pip install -q ultralytics onnx onnxslim onnxruntime
!nvidia-smi --query-gpu=name --format=csv

# 셀 2: 데이터셋 풀기 (상위 폴더가 없으면 unzip 이 실패하므로 먼저 만든다)
!mkdir -p datasets/pothole
!unzip -q -o *.zip -d datasets/pothole
!cat datasets/pothole/data.yaml

# 셀 3: 학습 + ONNX 변환
!python train_yolo.py --data datasets/pothole/data.yaml --epochs 50

# 셀 4: 서버와 같은 코드로 시험
!python train_yolo.py --test "$(ls datasets/pothole/valid/images/*.jpg | head -1)"
```

## 4. 결과 받기

왼쪽 📁에서 `models/pothole.onnx`를 다운로드해 프로젝트의 `models/` 폴더에 넣습니다.
Colab은 세션이 끊기면 파일이 지워지므로 바로 받아야 합니다.

## 자주 나는 오류

| 오류 | 해결 |
|---|---|
| `checkdir: cannot create extraction directory` | `mkdir -p datasets/pothole` 를 먼저 실행 |
| `Dataset images not found` | `!sed -i 's#\.\./##g' datasets/pothole/data.yaml` |
| `CUDA out of memory` | 학습 명령에 `--batch 8` 추가 |
