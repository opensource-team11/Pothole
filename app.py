"""포트홀 분석 서버.

실행:
    python app.py              # http://<PC IP>:5000
    python app.py --https      # https (스마트폰 브라우저 GPS 사용 시 권장)

화면:
    /          스마트폰 신고(촬영·업로드) 페이지
    /map       지도 대시보드(관리자)
API:
    POST /api/report           multipart: image, lat, lng (lat/lng 생략 시 EXIF → 실패 시 위치 없음)
    GET  /api/reports?only=pothole
    PATCH /api/reports/<id>    json: {"status": "처리중"}
    DELETE /api/reports/<id>
    POST /api/model/reload
"""
import argparse
import os
import socket
import uuid
from datetime import datetime

from flask import Flask, jsonify, render_template, request, send_from_directory

import database as db
from classifier import PotholeClassifier
from gps_utils import extract_gps

UPLOAD_DIR = "uploads"
ALLOWED = {"jpg", "jpeg", "png", "bmp", "webp"}
STATUSES = ("접수", "처리중", "완료")

app = Flask(__name__)
app.json.ensure_ascii = False  # 한글 그대로 응답
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20MB
os.makedirs(UPLOAD_DIR, exist_ok=True)
db.init_db()
clf = PotholeClassifier()


def _float(v):
    try:
        return float(v) if v not in (None, "", "null") else None
    except ValueError:
        return None


# ------------------------------------------------------------------ 화면
@app.route("/")
def upload_page():
    return render_template("upload.html")


@app.route("/map")
def dashboard():
    return render_template("dashboard.html", statuses=STATUSES)


@app.route("/uploads/<path:name>")
def uploaded_file(name):
    return send_from_directory(UPLOAD_DIR, name)


# ------------------------------------------------------------------ API
@app.post("/api/report")
def api_report():
    f = request.files.get("image")
    if not f or not f.filename:
        return jsonify(error="image 파일이 필요합니다."), 400
    ext = f.filename.rsplit(".", 1)[-1].lower() if "." in f.filename else "jpg"
    if ext not in ALLOWED:
        return jsonify(error=f"허용되지 않는 형식입니다: {ext}"), 400

    name = f"{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}.{ext}"
    path = os.path.join(UPLOAD_DIR, name)
    f.save(path)

    # 위치 우선순위: 요청에 담긴 좌표(브라우저 GPS / 지도 선택 / 앱) → 사진 EXIF
    lat, lng = _float(request.form.get("lat")), _float(request.form.get("lng"))
    source = request.form.get("gps_source", "api")
    if lat is None or lng is None:
        exif = extract_gps(path)
        lat, lng, source = (exif[0], exif[1], "exif") if exif else (None, None, "none")

    try:
        is_p, prob, method = clf.predict(path)
    except ValueError as ex:
        os.remove(path)
        return jsonify(error=str(ex)), 400

    rid = db.add_report(name, lat, lng, source, is_p, prob, method,
                        request.form.get("memo", "")[:200])
    return jsonify(db.get_report(rid)), 201


@app.get("/api/reports")
def api_reports():
    return jsonify(db.list_reports(only_potholes=request.args.get("only") == "pothole"))


@app.patch("/api/reports/<int:rid>")
def api_update(rid):
    status = (request.get_json(silent=True) or {}).get("status")
    if status not in STATUSES:
        return jsonify(error=f"status 는 {STATUSES} 중 하나"), 400
    if not db.update_status(rid, status):
        return jsonify(error="없는 신고"), 404
    return jsonify(db.get_report(rid))


@app.delete("/api/reports/<int:rid>")
def api_delete(rid):
    r = db.get_report(rid)
    if not r:
        return jsonify(error="없는 신고"), 404
    db.delete_report(rid)
    try:
        os.remove(os.path.join(UPLOAD_DIR, r["filename"]))
    except OSError:
        pass
    return jsonify(ok=True)


@app.get("/api/model")
def api_model():
    return jsonify(method=clf.method)


@app.post("/api/model/reload")
def api_model_reload():
    clf.reload()
    return jsonify(method=clf.method)


# ------------------------------------------------------------------ 실행
def local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--https", action="store_true", help="자체 서명 인증서로 HTTPS 실행")
    args = ap.parse_args()

    scheme = "https" if args.https else "http"
    ip = local_ip()
    print("=" * 56)
    print(f" 분류 방식 : {clf.method}  ({'학습 모델' if clf.method == 'svm' else '규칙 기반 — train.py로 학습 권장'})")
    print(f" 스마트폰  : {scheme}://{ip}:{args.port}/      (같은 Wi-Fi)")
    print(f" 지도 화면 : {scheme}://{ip}:{args.port}/map")
    print("=" * 56)
    app.run(host="0.0.0.0", port=args.port, debug=False,
            ssl_context="adhoc" if args.https else None)
