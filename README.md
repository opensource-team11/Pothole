# 🕳️ 포트홀 분석 프로그램 (Python)

스마트폰으로 도로 사진과 GPS 위치를 보내면 서버가 포트홀인지 분류하고, 지도에 위치를 표시합니다.

```
[스마트폰 브라우저]  ──사진 + GPS──▶  [Flask 서버]  ──▶  분류기(SVM / 규칙 기반)
   /  신고 페이지                        │                 │
                                         ▼                 ▼
[PC 브라우저]  ◀── 지도/목록 ──  SQLite DB(potholes.db) + uploads/ 사진
   /map 대시보드
```

## 파일 구성

| 파일 | 역할 |
|---|---|
| `app.py` | Flask 웹 서버 (화면 + REST API) |
| `classifier.py` | 포트홀 분류기: HOG·LBP·색상 특징 → SVM, 모델이 없으면 OpenCV 규칙 기반 |
| `train.py` | 분류 모델 학습 → `model.joblib` 생성 |
| `gps_utils.py` | 사진 EXIF에서 GPS 좌표 추출 |
| `database.py` | SQLite 저장/조회/상태 변경 |
| `templates/upload.html` | 스마트폰용 신고 화면 (촬영, 위치, 결과 표시) |
| `templates/dashboard.html` | 지도 대시보드 (마커, 통계, 필터, 처리 상태 관리) |
| `make_demo_data.py` | 동작 확인용 가짜 이미지 생성기 |

## 1. 설치

```bash
pip install -r requirements.txt
```

## 2. 모델 학습

`dataset/pothole/`과 `dataset/normal/`에 사진을 나눠 넣고 실행합니다.

```bash
python train.py --data dataset
```

- 동작만 보고 싶다면 `python make_demo_data.py --gps`로 가짜 데이터를 만든 뒤 학습하세요.
- 모델 없이 서버를 켜면 규칙 기반(어둡고 둥근 패임 영역 탐지)으로 동작합니다. 참고용입니다.

## 3. 서버 실행

```bash
python app.py            # HTTP
python app.py --https    # HTTPS (스마트폰 GPS 사용 시 권장)
```

## 4. 스마트폰에서 사용하기

1. PC와 **같은 Wi-Fi**에 연결하고 출력된 주소로 접속합니다.
2. `--https`로 켰다면 "안전하지 않음" 경고에서 **고급 → 계속 진행**을 누르세요.
3. 📷 버튼으로 도로를 촬영하면 위치가 자동으로 잡힙니다. 필요하면 지도를 눌러 위치를 고치세요.
4. **분석하고 신고하기**를 누르면 포트홀 여부와 확률이 표시됩니다.

**위치 정보 우선순위:** 브라우저 GPS / 지도에서 직접 선택 → 사진 EXIF GPS → 없음

## 5. 지도 대시보드 (`/map`)

- 마커 색: 🔴 접수 · 🟠 처리중 · 🟢 완료 · ⚪ 정상 도로 (확률이 높을수록 마커가 큼)
- 마커를 누르면 사진, 확률, 메모 확인과 처리 상태 변경·삭제 가능
- 10초마다 새 신고 자동 반영

## 6. REST API

```bash
curl -F image=@road.jpg -F lat=37.4927 -F lng=126.8957 -F gps_source=api http://<서버IP>:5000/api/report
curl http://<서버IP>:5000/api/reports?only=pothole
curl -X PATCH -H "Content-Type: application/json" -d '{"status":"완료"}' http://<서버IP>:5000/api/reports/1
curl -X DELETE http://<서버IP>:5000/api/reports/1
```

## 7. VS Code (WSL Ubuntu)에서 실행

```bash
cd ~/pothole
code .
```

1. 권장 확장(Python, Python Debugger, WSL) 설치
2. **터미널 → 작업 실행 → `1. 환경 설치`** (가상환경 `.venv` 생성 + 라이브러리 설치)
3. **실행 및 디버그(Ctrl+Shift+D) → `서버 실행 (app.py)` → F5**

WSL에서는 화면 기능이 없는 `opencv-python-headless`를 사용합니다 (`libGL.so.1` 오류 방지).

## 8. YOLO 객체 탐지 (2차 버전)

`models/pothole.onnx`가 있으면 YOLO로 포트홀 위치를 상자로 찾습니다. 없으면 SVM → 규칙 기반 순으로 대체합니다.
모델은 Google Colab에서 학습합니다: [docs/colab_training.md](docs/colab_training.md)

```bash
pip install -r requirements.txt     # onnxruntime 포함 (PyTorch 불필요)
python app.py                       # 시작 줄에 "분석 방식: yolo" 확인
```
