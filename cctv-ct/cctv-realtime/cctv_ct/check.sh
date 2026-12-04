#!/bin/bash
# ตรวจ Capture card / ความละเอียด / อ่านภาพได้ไหม (ไม่บันทึกภาพ)
APP_DIR="$(cd "$(dirname "$0")" && pwd)"; cd "$APP_DIR"
echo "== อุปกรณ์วิดีโอ =="; v4l2-ctl --list-devices 2>/dev/null || ls /dev/video*
echo; echo "== รูปแบบที่ /dev/video0 รองรับ =="; v4l2-ctl -d /dev/video0 --list-formats-ext 2>/dev/null | grep -E "MJPG|YUYV|Size" | head -20
echo; echo "== ทดสอบอ่านภาพ =="
python3 - <<'PY'
import cv2, json, time
c = json.load(open("config.json"))
cap = cv2.VideoCapture(c["device"], cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, c["width"]); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, c["height"])
n = 0; t = time.time(); f = None
while time.time() - t < 3:
    ok, f = cap.read(); n += ok
if f is None: print("  FAIL: อ่านภาพไม่ได้ -> เช็คสาย HDMI / Capture card / device ใน config.json")
else:
    print(f"  OK  size {f.shape[1]}x{f.shape[0]}  ~{n/3:.0f} fps  brightness {f.mean():.0f} (ต่ำกว่า 5 = จอดำ/ไม่มีสัญญาณ)")
cap.release()
PY
echo; echo "== CPU temp =="; vcgencmd measure_temp 2>/dev/null || true
read -r -p "กด Enter เพื่อปิด"
