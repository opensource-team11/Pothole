# 🕳️ 포트홀 분석 웹서버 (Python + YOLO)

스마트폰으로 도로를 찍어 올리면 YOLO가 포트홀 위치를 찾아 상자로 표시하고, GPS 위치를 지도에 기록합니다.
공개 웹서버(https 주소)로 배포하면 어디서든 폰으로 접속할 수 있습니다.

```
[폰 브라우저]  ──사진 + GPS──▶  [Flask 웹서버]  ──▶  YOLO (ONNX Runtime)
   /  신고 화면                        │                  └ 포트홀 상자 + 신뢰도
                                       ▼
[아무 브라우저] ◀── 지도/목록 ──  SQLite (potholes.db) + uploads/ (원본·상자 이미지)
   /map 지도
```

## 파일 구성

| 파일 | 역할 |
|---|---|
| `app.py` | Flask 웹서버 (화면 + API, 관리자 토큰, 업로드 한도) |
| `yolo_detector.py` | YOLO 추론 — ONNX Runtime 사용, **PyTorch 불필요** (무료 서버 512MB에서도 동작) |
| `classifier.py` | 분석 방식 자동 선택: YOLO → SVM → 규칙 기반 |
| `train_yolo.py` | YOLO 학습 → ONNX 변환 → `models/pothole.onnx` 저장 (노트북·Colab용) |
| `database.py`, `gps_utils.py` | SQLite 저장, 사진 EXIF GPS 추출 |
| `render.yaml` | Render 무료 배포 설정 |
| `requirements.txt` | 웹서버용 라이브러리 (가벼움) |
| `requirements-train.txt` | 학습용 라이브러리 (ultralytics·PyTorch 포함, 무거움) |
| `train.py`, `make_demo_data.py` | 예전 SVM 방식 (YOLO 모델이 없을 때 대체용) |

**분석 방식 자동 선택:** `models/pothole.onnx`가 있으면 YOLO, 없고 `model.joblib`이 있으면 SVM, 둘 다 없으면 규칙 기반(참고용)으로 동작합니다.

---

## 1단계: YOLO 모델 만들기

웹서버에는 `models/pothole.onnx` 파일 하나만 있으면 됩니다. 학습은 GPU가 있는 **Google Colab(무료)** 을 추천합니다. 노트북 CPU로는 몇 시간 걸릴 수 있습니다.

### 데이터셋 준비

1. [Roboflow Universe](https://universe.roboflow.com)에서 `pothole` 검색 → 마음에 드는 데이터셋 선택
2. **Download Dataset → 형식 `YOLOv8`(또는 YOLO11) → zip 다운로드**
3. 압축을 풀면 `data.yaml`과 `train/`, `valid/` 폴더가 있습니다

### Google Colab에서 학습 (추천)

1. [colab.research.google.com](https://colab.research.google.com) → 새 노트 → **런타임 → 런타임 유형 변경 → T4 GPU**
2. 왼쪽 📁에 `train_yolo.py`, `yolo_detector.py`, 데이터셋 zip 업로드
3. 셀에서 실행:
   ```
   !pip install ultralytics onnx onnxslim onnxruntime
   !unzip -q 데이터셋이름.zip -d datasets/pothole
   !python train_yolo.py --data datasets/pothole/data.yaml --epochs 50
   ```
4. 끝나면 `models/pothole.onnx`를 다운로드해서 프로젝트의 `models/` 폴더에 넣습니다

### 노트북(WSL)에서 학습

```bash
source .venv/bin/activate
pip install -r requirements-train.txt          # PyTorch 포함이라 수 GB, 시간이 걸림
python train_yolo.py --data datasets/pothole/data.yaml --epochs 30 --batch 8
```

### 모델 확인

```bash
python train_yolo.py --test 도로사진.jpg        # → 도로사진_det.jpg 에 상자가 그려짐
```

이미 학습된 `.pt` 가중치가 있다면 `python train_yolo.py --export-only best.pt`로 변환만 하면 됩니다.

> 참고: ultralytics(YOLO)는 AGPL-3.0 라이선스입니다. 학교 과제·개인 프로젝트에는 문제없지만, 상업 서비스로 쓰려면 라이선스를 확인하세요.

---

## 2단계: 내 노트북에서 실행해 보기

```bash
cd ~/pothole
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

브라우저: 신고 화면 `http://localhost:5000/`, 지도 `http://localhost:5000/map`

서버 시작 줄에 `분석 방식: yolo`가 나오면 YOLO 모델이 적용된 것입니다.

---

## 3단계: 웹서버로 공개하기

두 가지 방법 중 고르세요.

| | A. Render 무료 호스팅 | B. Cloudflare 터널 |
|---|---|---|
| 주소 | `https://pothole-yolo-xxxx.onrender.com` (고정) | `https://랜덤.trycloudflare.com` (켤 때마다 바뀜) |
| 노트북 꺼도 되나 | ✅ 됨 | ❌ 노트북에서 서버가 켜져 있어야 함 |
| 데이터 유지 | ❌ 15분 미사용·재시작 시 **DB·사진 초기화** | ✅ 노트북에 그대로 저장 |
| 분석 속도 | 느림 (무료 CPU 0.1개) | 노트북 CPU 속도 |
| 계정 | GitHub + Render 가입 | 필요 없음 |
| 어울리는 용도 | 발표·시연용 고정 주소 | 실제로 데이터를 쌓으며 테스트 |

### A. Render 무료 호스팅

**1) GitHub에 올리기** (`models/pothole.onnx` 포함)

```bash
cd ~/pothole
git init
git add .
git commit -m "포트홀 YOLO 웹서버"
```
GitHub에서 새 저장소(예: `pothole-yolo`)를 만든 뒤 화면에 나오는 `git remote add origin ...`, `git push -u origin main` 명령을 실행합니다.
`.gitignore`가 DB·업로드 사진·가상환경은 자동으로 빼 줍니다.

**2) Render 연결**

1. [render.com](https://render.com) → GitHub 계정으로 가입
2. **New → Blueprint** → 방금 만든 저장소 선택
3. `render.yaml`을 읽어 설정이 자동으로 채워집니다 → **Apply**
4. 빌드가 끝나면(3~5분) `https://pothole-yolo-xxxx.onrender.com` 주소가 생깁니다

**3) 관리자 토큰 확인**

Render 대시보드 → 서비스 → **Environment** → `ADMIN_TOKEN` 값을 복사해 둡니다.
지도 화면에서 상태 변경·삭제를 처음 할 때 이 값을 물어봅니다. 아무나 지우지 못하게 막는 비밀번호입니다.

**4) 폰에서 접속**

`https://pothole-yolo-xxxx.onrender.com/` — 정식 인증서가 있어 경고 없이 열리고, 카메라·GPS도 바로 동작합니다.

**무료 요금제 주의사항**
- 15분 동안 접속이 없으면 잠듭니다. 다음 접속 때 깨어나는 데 최대 1분 걸립니다.
- 잠들거나 재배포되면 **신고 기록과 사진이 모두 사라집니다** (무료 서버는 디스크를 보관하지 않음).
- 무료 CPU가 매우 느려서 사진 한 장 분석에 몇 초가 걸릴 수 있습니다.
- 모델을 바꾸면 `models/pothole.onnx`를 교체해 `git push` → Render가 자동으로 다시 배포합니다.

### B. Cloudflare 터널 (데이터 유지)

노트북에서 서버를 켜 둔 채 공개 https 주소를 연결합니다. 계정도, 공유기·WSL 네트워크 설정도 필요 없습니다.

```bash
# cloudflared 설치 (처음 한 번)
curl -LO https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb
sudo dpkg -i cloudflared-linux-amd64.deb

# 터미널 1: 서버
cd ~/pothole && source .venv/bin/activate
ADMIN_TOKEN=원하는비밀번호 TRUST_PROXY=1 python app.py

# 터미널 2: 터널
cloudflared tunnel --url http://localhost:5000
```

터미널 2에 `https://xxxx-xxxx.trycloudflare.com` 주소가 나오면 폰에서 그 주소로 접속합니다.
Ctrl+C로 끄면 주소가 사라지고, 다시 켜면 새 주소가 생깁니다. 공개 주소이므로 `ADMIN_TOKEN`을 꼭 설정하세요.

---

## 환경변수

| 이름 | 기본값 | 설명 |
|---|---|---|
| `ADMIN_TOKEN` | (없음) | 설정하면 상태 변경·삭제·모델 다시 불러오기에 필요. **공개 서버에서는 필수** |
| `DATA_DIR` | `.` | DB와 사진을 저장할 폴더 |
| `YOLO_MODEL` | `models/pothole.onnx` | YOLO 모델 경로 |
| `YOLO_CONF` | `0.35` | 이 값 이상인 상자만 포트홀로 인정. 오탐이 많으면 올리고, 놓치면 내림 |
| `UPLOAD_LIMIT` | `30` | IP 하나가 10분 동안 올릴 수 있는 사진 수 |
| `MAX_UPLOAD_MB` | `15` | 업로드 최대 크기 |
| `TRUST_PROXY` | (없음) | `1`이면 Render·Cloudflare가 넘겨준 실제 접속 IP 사용 (업로드 한도 계산용) |
| `ORT_THREADS` | 자동 | YOLO 추론 스레드 수 |

## API

| 메서드 | 경로 | 설명 |
|---|---|---|
| POST | `/api/report` | multipart: `image`, `lat`, `lng`, `gps_source`, `memo` → 분석 결과 (상자 목록 `boxes` 포함) |
| GET | `/api/reports?only=pothole` | 신고 목록 |
| PATCH | `/api/reports/<id>` | `{"status":"처리중"}` — 헤더 `X-Admin-Token` 필요 |
| DELETE | `/api/reports/<id>` | 삭제 — 헤더 `X-Admin-Token` 필요 |
| GET | `/api/model` | 분석 방식, 클래스, 입력 크기 |
| GET | `/healthz` | 서버 상태 |

## 자주 나는 오류

| 증상 | 원인 | 해결 |
|---|---|---|
| 서버 시작 줄에 `분석 방식: heuristic` | `models/pothole.onnx`가 없음 | 1단계에서 만든 파일을 `models/`에 넣기 |
| `✘ YOLO 모델을 불러오지 못했습니다` | 파일 손상 또는 onnxruntime 미설치 | `pip install -r requirements.txt`, 모델 다시 변환 |
| Render 빌드 성공, 접속 시 오래 로딩 | 잠들었다 깨어나는 중 | 최대 1분 기다리기 |
| Render에서 신고 기록이 사라짐 | 무료 서버 특성 (위 주의사항) | 데이터를 남기려면 B. 터널 사용 |
| 지도에서 상태 변경 시 토큰을 계속 물어봄 | 토큰이 틀림 | Render → Environment 의 `ADMIN_TOKEN` 값 확인 |
| `429 잠시 후 다시 시도` | 10분 업로드 한도 초과 | 기다리거나 `UPLOAD_LIMIT` 올리기 |
| 폰에서 위치가 안 잡힘 | `http://`로 접속 | `https://` 주소로 접속 (Render·터널은 자동 https) |
