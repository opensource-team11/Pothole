"""동작 확인용 '가짜' 도로 이미지 생성기.

실제 정확도를 위해서는 반드시 실제 사진 데이터셋으로 학습해야 한다.
이 스크립트는 설치 직후 학습 → 서버 → 지도 흐름을 시험해 보기 위한 것.

    python make_demo_data.py            # dataset/ 에 포트홀 60장, 정상 60장
    python make_demo_data.py --gps      # samples/ 에 GPS(EXIF) 포함 테스트 사진도 생성
"""
import argparse
import os
import random

import cv2
import numpy as np
from PIL import Image


def asphalt(size=256):
    base = random.randint(90, 140)
    img = np.random.normal(base, 18, (size, size)).astype(np.float32)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = np.clip(img, 0, 255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if random.random() < 0.5:  # 차선
        x = random.randint(20, size - 20)
        color = random.choice([(240, 240, 240), (0, 200, 240)])
        cv2.line(img, (x, 0), (x + random.randint(-40, 40), size), color, random.randint(4, 8))
    if random.random() < 0.4:  # 가는 균열
        p = (random.randint(0, size), random.randint(0, size))
        for _ in range(6):
            q = (p[0] + random.randint(-40, 40), p[1] + random.randint(-40, 40))
            cv2.line(img, p, q, (50, 50, 50), 1)
            p = q
    return img


def pothole(size=256):
    img = asphalt(size)
    cx, cy = random.randint(70, size - 70), random.randint(70, size - 70)
    ax, ay = random.randint(30, 70), random.randint(20, 50)
    pts = []
    for t in np.linspace(0, 2 * np.pi, 24, endpoint=False):
        r = random.uniform(0.75, 1.15)
        pts.append([cx + ax * r * np.cos(t), cy + ay * r * np.sin(t)])
    pts = np.array(pts, np.int32)
    cv2.fillPoly(img, [pts], (35, 35, 40))
    cv2.polylines(img, [pts], True, (160, 160, 160), 3)  # 깨진 가장자리
    noise = np.random.normal(0, 12, img.shape).astype(np.int16)
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, [pts], 1)
    img = np.clip(img.astype(np.int16) + noise * mask[..., None], 0, 255).astype(np.uint8)
    if random.random() < 0.4:  # 고인 물
        cv2.ellipse(img, (cx, cy), (ax // 2, ay // 2), 0, 0, 360, (90, 70, 50), -1)
    return img


def save_with_gps(img_bgr, path, lat, lng):
    def dms(v):
        v = abs(v); d = int(v); m = int((v - d) * 60); s = round(((v - d) * 60 - m) * 60, 4)
        return (d, m, s)
    im = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    exif = Image.Exif()
    exif[0x8825] = {1: "N" if lat >= 0 else "S", 2: dms(lat), 3: "E" if lng >= 0 else "W", 4: dms(lng)}
    im.save(path, exif=exif)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--gps", action="store_true")
    a = ap.parse_args()
    for cls, fn in (("pothole", pothole), ("normal", asphalt)):
        os.makedirs(f"dataset/{cls}", exist_ok=True)
        for i in range(a.n):
            cv2.imwrite(f"dataset/{cls}/{cls}_{i:03d}.jpg", fn())
    print(f"dataset/ 생성 완료 (각 {a.n}장)")
    if a.gps:
        os.makedirs("samples", exist_ok=True)
        for i in range(5):  # 서울 시청 주변 무작위 위치
            lat, lng = 37.5665 + random.uniform(-.02, .02), 126.9780 + random.uniform(-.03, .03)
            save_with_gps(pothole() if i % 2 == 0 else asphalt(), f"samples/test_{i}.jpg", lat, lng)
        print("samples/ 에 GPS 포함 테스트 사진 5장 생성")
