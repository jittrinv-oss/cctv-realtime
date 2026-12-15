#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""mark_match.py — preprocess / align / auto-crop (v8: กลับด้าน + SIFT + ตรวจจัดภาพผิด)"""
import numpy as np
import cv2


def remove_pen_ink(bgr, sat_thr=60, val_thr=40, chroma_thr=45):
    """
    ลบรอยปากกาสี (น้ำเงิน/แดง) ที่เขียนกำกับบนกระดาษเทส
    v7: ต้องเป็น "สีจัดจริง" (ผลต่างระหว่างช่องสี R,G,B ≥ chroma_thr) ด้วย
        เดิมดูแค่ Saturation -> หมึกดำในภาพถ่ายที่ติดโทนน้ำตาล/เหลืองเล็กน้อย
        มี Saturation สูง (เพราะมืด) จึงถูกลบทิ้งเหมือนปากกา -> ตัวอักษรขาดเป็นท่อน -> ฟ้องหายผิด
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    chroma = bgr.max(axis=2).astype(np.int16) - bgr.min(axis=2).astype(np.int16)
    colored = (hsv[:, :, 1] > sat_thr) & (hsv[:, :, 2] > val_thr) & (chroma >= chroma_thr)
    colored = cv2.morphologyEx(colored.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    colored = cv2.dilate(colored, np.ones((5, 5), np.uint8))
    out = bgr.copy()
    out[colored > 0] = (255, 255, 255)
    return out


def to_ink_mask(bgr, drop_pen=True, C=15, min_blob=8, valid=None):
    """
    แปลงเป็น mask หมึก (หมึก=255)
    v7: "ปรับพื้นหลังให้เรียบก่อน แล้วค่อยตัดด้วย Otsu"
        - ประมาณความสว่างพื้นหลังด้วย morphological closing ขนาดใหญ่ (ลบตัวอักษรออก)
        - หารภาพด้วยพื้นหลัง -> แสงไม่สม่ำเสมอ/เงา/กระดาษเทาหายไป
        - Otsu เลือกเกณฑ์ตัดเองทั้งภาพ -> หมึกสีเทาจาง ๆ ทั้งตัวอักษรถูกนับครบ
          (adaptive threshold เดิมทำให้ตัวอักษรเส้นบาง/หมึกเทาแตกเป็นท่อน -> ฟ้องหายผิด)
        valid = mask บริเวณที่มีภาพจริง (หลัง warp) — นอกบริเวณนี้ตัดทิ้ง
    """
    img = remove_pen_ink(bgr) if drop_pen else bgr
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = max(15, (min(g.shape[:2]) // 12) | 1)
    bg = cv2.morphologyEx(g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.GaussianBlur(bg, (k, k), 0)
    norm = cv2.divide(g, np.maximum(bg, 1), scale=255)
    norm = cv2.GaussianBlur(norm, (3, 3), 0)
    sel = norm if valid is None else norm[valid > 0]
    thr, _ = cv2.threshold(sel.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = np.where(norm < thr, 255, 0).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    if valid is not None:
        m[valid == 0] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_blob
    return np.where(keep[lab], 255, 0).astype(np.uint8)


# ------------------------------------------------------------------ v8: จับคู่แบบทนกลับด้าน/ต่างสี
def _ink_gray(bgr, long_side=None):
    """
    ภาพ -> แผนที่หมึก (หมึก = ดำ, พื้น = ขาว) ไม่สนสี/ขั้ว
    ใช้หาจุดเด่น: ตัวดำบนกระดาษ (Master จาก CAD) กับ ตัวเทาบนกระจก (ภาพถ่าย) จับคู่กันได้
    """
    g = bgr if bgr.ndim == 2 else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    s = 1.0
    if long_side:
        s = long_side / float(max(g.shape[:2]))
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    k = max(15, (min(g.shape[:2]) // 8) | 1)
    c = cv2.GaussianBlur(g, (3, 3), 0).astype(np.float32)
    d = np.abs(c - cv2.medianBlur(g, k).astype(np.float32))
    lo = float(np.percentile(d, 50))
    hi = max(float(np.percentile(d, 99.3)), lo + 6.0)
    ink = np.clip((d - lo) / (hi - lo), 0, 1)
    return (255 * (1 - ink)).astype(np.uint8), s


def _detector(nfeat=6000):
    try:
        return cv2.SIFT_create(nfeatures=nfeat), cv2.NORM_L2, "SIFT"
    except Exception:
        return cv2.ORB_create(nfeat, 1.2, 8), cv2.NORM_HAMMING, "ORB"


def _sane(H, src_shape, dst_shape):
    """ตรวจว่า homography สมเหตุสมผล (ไม่บิดไขว้ / ไม่ยุบ / ไม่ใหญ่เกิน)"""
    if H is None or not np.isfinite(H).all():
        return False
    h, w = src_shape[:2]
    c = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2), H).reshape(-1, 2)
    if not np.isfinite(c).all() or not cv2.isContourConvex(c.astype(np.float32).reshape(-1, 1, 2)):
        return False
    area = abs(cv2.contourArea(c.astype(np.float32)))
    dh, dw = dst_shape[:2]
    if not 0.01 * dh * dw < area < 60.0 * dh * dw:
        return False
    sides = [np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)]
    return min(sides) > 0.08 * max(sides)


def _orb_h(src_bgr, dst_bgr, nfeat=6000, ratio=0.78, min_match=12, thr=4.0, mirror=True):
    """
    หา homography src -> dst
    v8: ใช้ SIFT (ถ้ามี) บน "แผนที่หมึก" + ลองภาพกลับด้าน (มองมาร์คจากอีกด้านของกระจก)
        + ตรวจความสมเหตุสมผล  คืน (H, inliers, src_pts, dst_pts) — H รวมการกลับด้านแล้ว
    """
    LS = 1400
    a, sa = _ink_gray(src_bgr, LS if max(src_bgr.shape[:2]) > LS or max(src_bgr.shape[:2]) < 700 else None)
    b, sb = _ink_gray(dst_bgr, LS if max(dst_bgr.shape[:2]) > LS or max(dst_bgr.shape[:2]) < 700 else None)
    det, norm, _ = _detector(nfeat)
    kb, db = det.detectAndCompute(b, None)
    if db is None or len(kb) < min_match:
        return None, 0, None, None
    best = None
    for mir in ((False, True) if mirror else (False,)):
        a2 = cv2.flip(a, 1) if mir else a
        ka, da = det.detectAndCompute(a2, None)
        if da is None or len(ka) < min_match:
            continue
        raw = cv2.BFMatcher(norm).knnMatch(da, db, k=2)
        good = [p[0] for p in raw if len(p) == 2 and p[0].distance < ratio * p[1].distance]
        if len(good) < min_match:
            continue
        s = np.float32([ka[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        d = np.float32([kb[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        Hs, inl = cv2.findHomography(s, d, cv2.RANSAC, thr)
        if Hs is None or inl is None:
            continue
        n = int(inl.sum())
        # กลับไปพิกัดภาพจริง: dst = Sb^-1 * Hs * F * Sa * src
        Sa = np.diag([sa, sa, 1.0])
        Sb_inv = np.diag([1 / sb, 1 / sb, 1.0])
        F = np.array([[-1, 0, a.shape[1] - 1], [0, 1, 0], [0, 0, 1]], np.float64) if mir else np.eye(3)
        H = Sb_inv @ Hs @ F @ Sa
        if not _sane(H, src_bgr.shape, dst_bgr.shape):
            continue
        if best is None or n > best[1]:
            m_ = inl.ravel() > 0
            best = (H, n, s[m_], d[m_], mir)
    if best is None:
        return None, 0, None, None
    _orb_h.last_mirror = best[4]
    return best[0], best[1], best[2], best[3]


_orb_h.last_mirror = False


def _ink_agree(master_bgr, warped_bgr, valid):
    """ความเหมือนของหมึก Master กับ Test ที่จัดแล้ว (NCC) — ต่ำ = จัดภาพผิด"""
    a, _ = _ink_gray(master_bgr)
    b, _ = _ink_gray(warped_bgr)
    a = 255 - cv2.GaussianBlur(a, (0, 0), 2.0).astype(np.float32)
    b = 255 - cv2.GaussianBlur(b, (0, 0), 2.0).astype(np.float32)
    zone = cv2.dilate((a > 60).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    if valid is not None:
        zone &= valid > 0
    if zone.sum() < 200:
        return 0.0
    x, y = a[zone] - a[zone].mean(), b[zone] - b[zone].mean()
    return float((x * y).sum() / (np.sqrt((x * x).sum() * (y * y).sum()) + 1e-6))


def align(test_bgr, master_bgr, return_valid=False):
    """
    จัดภาพ test ให้ซ้อน master
    v7: 2 รอบ (หยาบ -> ละเอียด) + ขอบ replicate + mask บริเวณที่มีภาพจริง
    v8: - SIFT บนแผนที่หมึก + ลอง "กลับด้าน" (ถ่ายมาร์คจากอีกด้านของกระจก -> ตัวหนังสือกลับซ้ายขวา)
          เดิม ORB ไม่รองรับภาพกลับด้าน -> จัดภาพผิด -> ภาพผลเป็นเส้นบิด + NG หายทั้งชิ้นเกือบทุกตัว
        - จัดไม่ได้ -> method = "FAIL..." (เดิม "RESIZE-ONLY" แล้วตรวจต่อ -> NG มั่ว)
        - ตรวจซ้ำว่าหมึกซ้อนกันจริง (ink agree) ต่ำ -> FAIL
    """
    h, w = master_bgr.shape[:2]
    H, inl, _, _ = _orb_h(test_bgr, master_bgr)
    mir = bool(_orb_h.last_mirror) if H is not None else False
    if H is None or inl < 12:
        aligned = cv2.resize(test_bgr, (w, h))
        valid = np.zeros((h, w), np.uint8)
        m = f"FAIL จับคู่ไม่ได้ (จุดอ้างอิง {inl})"
        return (aligned, m, inl, valid) if return_valid else (aligned, m, inl)
    method = "SIFT+RANSAC" + (" กลับด้าน" if mir else "")
    warped = cv2.warpPerspective(test_bgr, H, (w, h), borderMode=cv2.BORDER_REPLICATE)
    # รอบ 2: จูนละเอียดด้วย ECC บนแผนที่หมึก (ไม่สนขั้วสี) แก้คลาดเคลื่อน 1-3 px
    try:
        g1 = cv2.GaussianBlur(_ink_gray(warped)[0], (5, 5), 0).astype(np.float32) / 255
        g2 = cv2.GaussianBlur(_ink_gray(master_bgr)[0], (5, 5), 0).astype(np.float32) / 255
        W = np.eye(3, dtype=np.float32)
        _, W = cv2.findTransformECC(g2, g1, W, cv2.MOTION_HOMOGRAPHY,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5), None, 5)
        H2 = np.linalg.inv(W.astype(np.float64)) @ H
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        shift = np.abs(cv2.perspectiveTransform(corners, np.linalg.inv(W.astype(np.float64)))
                       - corners).max()
        if shift < max(w, h) * 0.03:
            H = H2
            method += "+ECC"
            warped = cv2.warpPerspective(test_bgr, H, (w, h), borderMode=cv2.BORDER_REPLICATE)
    except cv2.error:
        pass
    valid = cv2.warpPerspective(np.full(test_bgr.shape[:2], 255, np.uint8), H, (w, h))
    valid = cv2.erode(valid, np.ones((9, 9), np.uint8))
    agree = _ink_agree(master_bgr, warped, valid)
    method += f" (ซ้อนตรง {agree:.2f})"
    if agree < 0.15:
        method = f"FAIL ภาพไม่ซ้อนกับ Master ({agree:.2f}) จุดอ้างอิง {inl}"
    if return_valid:
        return warped, method, inl, valid
    return warped, method, inl


def auto_detect_crop(master_bgr, test_bgr, pad_ratio=0.12, min_match=15):
    """หาบริเวณใน Master (เอกสารทั้งหน้า) ที่ตรงกับภาพ Test -> (x, y, w, h), n"""
    H, inl, s, d = _orb_h(test_bgr, master_bgr, nfeat=8000, min_match=min_match, thr=5.0)
    if H is None:
        return None, inl
    tw, th = test_bgr.shape[1], test_bgr.shape[0]
    c = cv2.perspectiveTransform(np.float32([[0, 0], [tw, 0], [tw, th], [0, th]]).reshape(-1, 1, 2), H)
    x0, y0 = c.reshape(-1, 2).min(axis=0)
    x1, y1 = c.reshape(-1, 2).max(axis=0)
    Hh, Ww = master_bgr.shape[:2]
    px, py = (x1 - x0) * pad_ratio, (y1 - y0) * pad_ratio
    x0, y0 = max(0, int(x0 - px)), max(0, int(y0 - py))
    x1, y1 = min(Ww, int(x1 + px)), min(Hh, int(y1 + py))
    if x1 - x0 < 20 or y1 - y0 < 20:
        return None, inl
    return (x0, y0, x1 - x0, y1 - y0), inl
