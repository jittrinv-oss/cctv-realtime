#!/usr/bin/env python3
"""calibrate.py v1.3 - ใช้ตอนติดตั้งครั้งแรก (ตั้งกรอบ ROI ให้ใช้ปุ่ม ROI SETUP ในโปรแกรมหลักแทน)
  g : บันทึก grid_ref.png (จอ 16 ช่อง ไม่มีเมาส์/เมนู)
  c : ลากกรอบรอบลูกศรเมาส์ NVR -> cursor.png
  q : ออก
"""
import cv2, json, os
BASE = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(os.path.join(BASE, "config.json"), encoding="utf-8"))
sc = CFG["scale"]
cap = cv2.VideoCapture(CFG["device"], cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CFG["width"]); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CFG["height"])
while True:
    ok, f = cap.read()
    if not ok: print("อ่านภาพไม่ได้"); break
    s = cv2.resize(f, None, fx=sc, fy=sc); g = cv2.cvtColor(s, cv2.COLOR_BGR2GRAY)
    H, W = g.shape; v = s.copy()
    for k in (1, 2, 3):
        cv2.line(v, (W*k//4, 0), (W*k//4, H), (0, 255, 255), 1); cv2.line(v, (0, H*k//4), (W, H*k//4), (0, 255, 255), 1)
    cv2.imshow("calibrate (g/c/q)", v); k = cv2.waitKey(30) & 0xFF
    if k == ord("g"):
        cv2.imwrite(os.path.join(BASE, CFG["grid"]["ref"]), g); print("saved grid_ref.png")
    elif k == ord("c"):
        x, y, w, h = cv2.selectROI("cursor", s, False); cv2.destroyWindow("cursor")
        if w and h: cv2.imwrite(os.path.join(BASE, CFG["mouse"]["template"]), g[y:y+h, x:x+w]); print("saved cursor.png")
    elif k == ord("q"): break
cap.release(); cv2.destroyAllWindows()
