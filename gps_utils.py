"""사진의 EXIF 메타데이터에서 GPS 좌표를 꺼낸다.

스마트폰 카메라는 위치 서비스가 켜져 있으면 촬영 위치를 EXIF에 기록한다.
(일부 브라우저/메신저는 업로드할 때 위치 정보를 지우므로, 이 경우
 브라우저 GPS나 지도에서 직접 찍은 위치를 대신 사용한다.)
"""
from PIL import Image

GPS_IFD = 0x8825  # EXIF 안의 GPSInfo 블록 태그


def _to_degrees(dms, ref):
    d, m, s = (float(x) for x in dms)
    deg = d + m / 60.0 + s / 3600.0
    return -deg if ref in ("S", "W") else deg


def extract_gps(image_path):
    """(위도, 경도) 또는 None 을 반환."""
    try:
        with Image.open(image_path) as img:
            exif = img.getexif()
            gps = exif.get_ifd(GPS_IFD)
    except Exception:
        return None
    if not gps:
        return None
    # 1: LatRef, 2: Lat, 3: LngRef, 4: Lng
    try:
        lat = _to_degrees(gps[2], gps[1])
        lng = _to_degrees(gps[4], gps[3])
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    if not (-90 <= lat <= 90 and -180 <= lng <= 180) or (lat == 0 and lng == 0):
        return None
    return round(lat, 7), round(lng, 7)
