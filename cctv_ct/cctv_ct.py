#!/usr/bin/env python3
"""cctv_ct.py v1.4 - Cycle time จากภาพ NVR 16 ช่อง (HDMI/VGA -> USB capture -> Pi 4)

v1.4 (ใหม่) : UI เปลี่ยนจาก Tkinter เป็น PySide6 (Qt) - ฟังก์ชันเหมือน v1.3 ทุกอย่าง
v1.3
 - ปุ่ม ROI SETUP : เพิ่ม/แก้กรอบทีละสถานีบนภาพ Live
     1) เลือกสถานี (หรือ + NEW)   2) ลากกรอบบนภาพ 16 ช่องด้านซ้าย
     3) ดูค่า Motion แบบ real-time + กราฟ 30 s
     4) กด "วัด Noise" ตอนไม่มีชิ้นงาน 5 s -> รอชิ้นงานผ่าน 2-3 รอบ -> ได้ Peak
     5) โปรแกรมแนะนำ on_th / off_th + ทดลองนับ แดง->แดง ให้ดูก่อน
     6) ACCEPT = บันทึกลง config.json และเริ่มใช้ทันที
   ระหว่าง SETUP การนับจริงหยุดชั่วคราว (บันทึกใน events.csv)
v1.2 (คงเดิม) : นับแดง->แดง, แยก CYCLE/STOP, export เลือกวันที่
v1.1 (คงเดิม) : แสดง Live 16 ช่อง (ไม่บันทึกรูป/วิดีโอ), auto-pause เมาส์/GRID/สัญญาณ
"""
import cv2, json, csv, os, time, threading, glob, shutil, math, statistics
from collections import deque
from itertools import groupby
import numpy as np
from datetime import datetime, timedelta, timezone

BASE = os.path.dirname(os.path.abspath(__file__))
CFG_PATH = os.path.join(BASE, "config.json")
CFG = json.load(open(CFG_PATH, encoding="utf-8"))
P = lambda f: f if os.path.isabs(f) else os.path.join(BASE, f)
DATA = P(CFG.get("data_dir", "data")); EXP = P(CFG.get("export_dir", "export"))
os.makedirs(DATA, exist_ok=True); os.makedirs(EXP, exist_ok=True)
DEF = CFG.get("channel_default", {"on_th": 12, "off_th": 6, "min_on": 2, "min_off": 4,
                                  "std_ct": 11.0, "min_ct": 3.0, "stop_th": 60.0})

FIELDS = ["date", "station", "red_prev", "red_now", "interval_s", "std_ct_s",
          "type", "cycle_s", "over_std_s", "stop_s"]
EV_FIELDS = ["date", "time", "event"]
DFMT, TFMT = "%d/%m/%Y", "%H:%M:%S"


def save_cfg(config=None):
    tmp = CFG_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fp:
        json.dump(CFG if config is None else config, fp, indent=2, ensure_ascii=False)
    os.replace(tmp, CFG_PATH)


def log_path(d): return os.path.join(DATA, f"log_{d:%Y%m%d}.csv")
def ev_path(d):  return os.path.join(DATA, f"events_{d:%Y%m%d}.csv")


def append_csv(path, fields, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=fields)
        if new: w.writeheader()
        w.writerow(row)


def read_csv(path):
    if not os.path.exists(path): return []
    with open(path, newline="", encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def available_dates():
    out = []
    for f in glob.glob(os.path.join(DATA, "log_*.csv")):
        try: out.append(datetime.strptime(os.path.basename(f)[4:12], "%Y%m%d").date())
        except ValueError: pass
    return sorted(out, reverse=True)


# ------------------------------------------------------------------ ROI geometry
def roi_to_px(cell, roi, W, H):
    """cell 1-16 + roi สัดส่วนในช่อง -> pixel ในภาพเต็ม"""
    i = cell - 1; cw, ch = W / 4, H / 4
    x0, y0 = (i % 4) * cw, (i // 4) * ch
    rx, ry, rw, rh = roi
    return int(x0 + rx * cw), int(y0 + ry * ch), max(4, int(rw * cw)), max(4, int(rh * ch))


def norm_to_cell(nx0, ny0, nx1, ny1):
    """กรอบสัดส่วนทั้งจอ (0-1) -> (cell, roi) โดยตัดให้อยู่ในช่องเดียว (ช่องที่จุดกลางอยู่)"""
    x0, x1 = sorted((nx0, nx1)); y0, y1 = sorted((ny0, ny1))
    col = min(3, max(0, int((x0 + x1) / 2 * 4))); row = min(3, max(0, int((y0 + y1) / 2 * 4)))
    cx0, cy0 = col / 4, row / 4
    x0, x1 = max(x0, cx0), min(x1, cx0 + 0.25); y0, y1 = max(y0, cy0), min(y1, cy0 + 0.25)
    roi = [round((x0 - cx0) * 4, 3), round((y0 - cy0) * 4, 3),
           round(max(0.02, (x1 - x0) * 4), 3), round(max(0.02, (y1 - y0) * 4), 3)]
    return row * 4 + col + 1, roi


DEF = dict(DEF, still_s=DEF.get("still_s", 2.0))


class Motion:
    """ค่า Motion ของกรอบ = ค่าเฉลี่ยความต่างระหว่างเฟรม (0-255) กรองแบบ EMA
       + state machine เขียว/แดง (ใช้ทั้งการนับจริงและการทดสอบ)"""
    def __init__(self, on_th, off_th, min_on, min_off):
        self.on_th, self.off_th, self.min_on, self.min_off = on_th, off_th, min_on, min_off
        self.prev, self.act, self.state = None, 0.0, "IDLE"
        self.on_cnt = self.off_cnt = 0

    def step(self, roi, freeze=False):
        """คืน True เมื่อเปลี่ยนเป็นแดง"""
        if self.prev is None or self.prev.shape != roi.shape:
            self.prev = roi; return False
        a = float(cv2.absdiff(roi, self.prev).mean()); self.prev = roi
        if freeze:
            self.act = 0.0; self.on_cnt = 0; return False
        self.act = 0.6 * self.act + 0.4 * a
        if self.state == "IDLE":
            self.on_cnt = self.on_cnt + 1 if self.act > self.on_th else 0
            if self.on_cnt >= self.min_on:
                self.state, self.on_cnt = "ACTIVE", 0; return True
        else:
            self.off_cnt = self.off_cnt + 1 if self.act < self.off_th else 0
            if self.off_cnt >= self.min_off:
                self.state, self.off_cnt = "IDLE", 0
        return False


# ------------------------------------------------------------------ station
class Channel:
    def __init__(self, c):
        self.load(c)

    def load(self, c):
        self.c, self.name = c, c["name"]
        self.std = float(c.get("std_ct", DEF["std_ct"])); self.min_ct = float(c.get("min_ct", DEF["min_ct"]))
        self.stop_th = float(c.get("stop_th", DEF["stop_th"]))
        self.m = Motion(c["on_th"], c["off_th"], c.get("min_on", 2), c.get("min_off", 4))
        self.mode = c.get("count_mode", "peak")
        self.still_s = float(c.get("still_s", DEF["still_s"]))
        self.color_enabled = c.get("rgb_enabled", False)
        target = c.get("rgb_target") or [0, 0, 0]
        tol = c.get("rgb_tolerance", 30)
        self.color_low = tuple(max(0, v - tol) for v in reversed(target))
        self.color_high = tuple(min(255, v + tol) for v in reversed(target))
        self.color_min = c.get("rgb_percent", 20)
        self.color_latched = False
        self.reset_cycle()

    @property
    def state(self): return self.m.state

    def roi_rect(self, W, H): return roi_to_px(self.c["cell"], self.c["roi"], W, H)

    def reset_color(self):
        self.color_hits = self.color_misses = 0
        self.color_motion = self.color_pending = False
        self.color_idle = self.color_time = self.color_wall = None
        self.color_area = 0.0

    def reset_cycle(self):
        self.reset_color()
        self.last_t = self.last_wall = self.quiet_since = None
        self.completed = False
        self.last_frame = self.paused_at = None
        self.m.prev, self.m.act, self.m.state = None, 0.0, "IDLE"
        self.m.on_cnt = self.m.off_cnt = 0

    def suspend(self):
        self.reset_color()
        if self.quiet_since is None:
            self.reset_cycle()
        elif self.paused_at is None:
            self.paused_at = self.last_frame
            self.m.prev = None
            self.m.on_cnt = self.m.off_cnt = 0

    def update(self, roi, t, counting, freeze):
        if not counting or freeze:
            self.suspend()
            return None
        if self.paused_at is not None:
            gap = t - self.paused_at
            self.quiet_since += gap
            self.last_t += gap
            self.paused_at = None
        self.last_frame = t
        red = self.m.step(roi)
        if self.mode == "peak":
            if red:
                idle = t - self.quiet_since if self.quiet_since is not None else 0
                self.quiet_since = None
                return self._red(t, idle)
            if self.m.state == "IDLE" and self.last_t is not None and self.quiet_since is None:
                self.quiet_since = t
            return None
        if self.m.state == "ACTIVE":
            rec = None
            idle = t - self.quiet_since if self.quiet_since is not None else 0
            stopped = self.quiet_since is not None and idle >= self.stop_th
            if self.last_t is None or self.completed or stopped:
                now = datetime.now()
                if stopped:
                    rec = self.record(now, "STOP")
                    rec.update(interval_s=round(t - self.last_t, 2), stop_s=round(idle, 2))
                elif self.completed:
                    interval = t - self.last_t
                    rec = self.record(now, "TIMING")
                    rec.update(interval_s=round(interval, 2), cycle_s=round(interval, 2),
                               over_std_s=round(interval - self.std, 2))
                self.last_t, self.last_wall = t, now
                self.completed = False
            self.quiet_since = None
            return rec
        if self.last_t is None or self.completed:
            return None
        if self.quiet_since is None:
            self.quiet_since = t
        if t - self.quiet_since >= self.still_s:
            self.completed = True
            return self.record(datetime.now(), "COUNT")
        return None

    def frame_records(self, gray, bgr, t, counting, freeze):
        motion_record = self.update(gray, t, counting, freeze)
        if not self.color_enabled:
            return [motion_record] if motion_record else []
        records = []
        if motion_record and motion_record["type"] == "STOP":
            records.append(motion_record)
            self.color_time = self.color_wall = None
            self.color_pending = False
        if not counting or freeze or bgr is None or not bgr.size:
            return records
        mask = cv2.inRange(bgr, self.color_low, self.color_high)
        self.color_area = 100 * cv2.countNonZero(mask) / mask.size
        present = self.color_area >= self.color_min
        if present:
            self.color_hits += 1
            self.color_misses = 0
            self.color_motion |= self.state == "ACTIVE"
        else:
            self.color_misses += 1
            self.color_hits = 0
            self.color_motion = False
            if self.color_misses >= 2:
                self.color_latched = False
        if self.color_hits >= 2 and self.color_motion and not self.color_latched:
            self.color_latched = True
            self.color_pending = True
            self.color_idle = None
        if not self.color_pending:
            return records
        if self.mode == "still":
            if self.state == "ACTIVE":
                self.color_idle = None
                return records
            if self.color_idle is None:
                self.color_idle = t
            if t - self.color_idle < self.still_s:
                return records
        self.color_pending = False
        now = datetime.now()
        interval = t - self.color_time if self.color_time is not None else None
        if interval is not None and interval < self.min_ct:
            return records
        record = dict(date=now.strftime(DFMT), station=self.name, red_prev=(self.color_wall or now).strftime(TFMT),
                      red_now=now.strftime(TFMT), interval_s="", std_ct_s=self.std, type="COUNT",
                      cycle_s="", over_std_s="", stop_s="")
        if interval is not None:
            record.update(type="CYCLE", interval_s=round(interval, 2), cycle_s=round(interval, 2),
                          over_std_s=round(interval - self.std, 2))
        self.color_time, self.color_wall = t, now
        records.append(record)
        return records

    def _red(self, t, idle):
        now = datetime.now()
        if self.last_t is None:
            self.last_t, self.last_wall = t, now; return None
        iv = t - self.last_t
        if iv < self.min_ct and idle < self.stop_th: return None
        rec = {"date": now.strftime(DFMT), "station": self.name,
               "red_prev": self.last_wall.strftime(TFMT), "red_now": now.strftime(TFMT),
               "interval_s": round(iv, 2), "std_ct_s": self.std,
               "type": "", "cycle_s": "", "over_std_s": "", "stop_s": ""}
        if idle < self.stop_th:
            rec.update(type="CYCLE", cycle_s=round(iv, 2), over_std_s=round(iv - self.std, 2))
        else:
            rec.update(type="STOP", stop_s=round(idle, 2))
        self.last_t, self.last_wall = t, now
        return rec

    def record(self, now, kind):
        return {"date": now.strftime(DFMT), "station": self.name,
                "red_prev": self.last_wall.strftime(TFMT), "red_now": now.strftime(TFMT),
                "interval_s": "", "std_ct_s": self.std, "type": kind,
                "cycle_s": "", "over_std_s": "", "stop_s": ""}


class RoiTest:
    def __init__(self, cell, roi, on_th, off_th, min_on, min_off, still_s, mode, min_ct, stop_th, color=None):
        self.rgb = self.sample_rgb = None
        self.cell, self.roi = cell, roi
        self.channel = Channel(dict(name="preview", cell=cell, roi=roi, on_th=on_th,
                                    off_th=off_th, min_on=min_on, min_off=min_off, still_s=still_s, count_mode=mode, min_ct=min_ct, stop_th=stop_th, **(color or {})))
        self.m = self.channel.m
        self.hist = deque(maxlen=int(CFG["roi_setup"]["history_sec"] * CFG["proc_fps"]))
        self.noise = None
        self.idle_until = None; self.idle_vals = []
        self.reset_stats()

    def set_th(self, on_th, off_th, min_on, min_off, still_s, stop_th):
        self.m.on_th, self.m.off_th, self.m.min_on, self.m.min_off = on_th, off_th, min_on, min_off
        self.channel.still_s = still_s
        self.channel.stop_th = stop_th
        self.reset_stats()

    def reset_stats(self):
        self.channel.reset_cycle()
        self.peak = 0.0; self.count = 0; self.intervals = []

    def start_idle(self, t):
        self.idle_until = t + CFG["roi_setup"]["idle_sec"]; self.idle_vals = []

    def step(self, gray, t, patch=None):
        H, W = gray.shape
        x, y, w, h = roi_to_px(self.cell, self.roi, W, H)
        records = self.channel.frame_records(gray[y:y + h, x:x + w], patch, t, True, False)
        v = self.m.act; self.hist.append(v)
        if self.idle_until:
            self.idle_vals.append(v)
            if t >= self.idle_until:
                self.noise = round(max(self.idle_vals) if self.idle_vals else 0.0, 2); self.idle_until = None
        else:
            self.peak = max(self.peak, v)
        for rec in records:
            if rec["type"] in ("CYCLE", "COUNT"):
                self.count += 1
            if rec["type"] in ("CYCLE", "TIMING"):
                self.intervals.append(rec["interval_s"])

    def suggest(self):
        noise = self.noise if self.noise is not None else (float(np.percentile(self.hist, 20)) if self.hist else 0)
        pk = self.peak
        if pk <= noise: return None
        on = noise + 0.5 * (pk - noise); off = noise + 0.2 * (pk - noise)
        on = max(on, noise * 1.5 + 1.0)
        ratio = pk / max(noise, 0.5)
        q = "ดี" if ratio >= 3 else ("พอใช้" if ratio >= 2 else "ไม่ดี - ขยับ/ย่อกรอบให้คลุมเฉพาะจุดที่ชิ้นงานผ่าน")
        return round(on, 1), round(max(off, noise + 0.3), 1), round(ratio, 1), q


# ------------------------------------------------------------------ engine
class StationActivity:
    """Store observed intervals; a missing interval means the station was not observed."""
    def __init__(self):
        self.path = os.path.join(DATA, "station_activity.sqlite3")
        self.connection = None
        self.current = {}
        self.last_frame = None
        self.last_flush = 0

    def observe(self, now, states):
        import sqlite3
        if self.connection is None:
            if not states:
                return
            self.connection = sqlite3.connect(self.path)
            self.connection.execute("CREATE TABLE IF NOT EXISTS activity "
                                    "(id INTEGER PRIMARY KEY, station TEXT, start REAL, end REAL, running INTEGER)")
            self.connection.execute("CREATE INDEX IF NOT EXISTS activity_end ON activity(end)")
        db = self.connection
        gap = self.last_frame is not None and not 0 <= now - self.last_frame <= max(3, 3 / CFG["proc_fps"])
        flush = now - self.last_flush >= 15
        with db:
            for name, (key, previous) in list(self.current.items()):
                if gap or states.get(name) != previous:
                    db.execute("UPDATE activity SET end=? WHERE id=?", (self.last_frame, key))
                    del self.current[name]
            for name, state in states.items():
                if name not in self.current:
                    row = db.execute("INSERT INTO activity(station,start,end,running) VALUES(?,?,?,?)",
                                     (name, now, now, int(state)))
                    self.current[name] = (row.lastrowid, state)
                elif flush:
                    db.execute("UPDATE activity SET end=? WHERE id=?", (now, self.current[name][0]))
        if flush:
            self.last_flush = now
        self.last_frame = now


class Engine(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.lock = threading.Lock()
        self.chs = [Channel(c) for c in CFG["channels"] if c.get("enable", True)]
        self.today = datetime.now().date()
        self.records = read_csv(log_path(self.today))
        self.used_names = set(CFG.get("retired_names", []))
        for path in glob.glob(os.path.join(DATA, "log_*.csv")):
            with open(path, newline="", encoding="utf-8-sig") as fp:
                self.used_names.update(row["station"] for row in csv.DictReader(fp))
        self.manual_run = True; self.auto_reason = ""; self.setup = False
        self.mouse_moving = False; self.view = None; self.test = None
        m, g = CFG["mouse"], CFG["grid"]
        self.cursor = cv2.imread(P(m["template"]), 0) if m["enable"] else None
        self.grid_ref = cv2.imread(P(g["ref"]), 0) if g["enable"] else None
        self.grid_mask = None
        self.m_last_pos = None; self.m_start = None; self.m_last_move = None

    @property
    def counting(self): return self.manual_run and not self.auto_reason and not self.setup

    def log_event(self, msg):
        n = datetime.now()
        append_csv(ev_path(n.date()), EV_FIELDS, {"date": n.strftime(DFMT), "time": n.strftime(TFMT), "event": msg})

    def _reset_all(self, discard=False):
        with self.lock:
            for c in self.chs:
                if discard: c.reset_cycle()
                else: c.suspend()
            if self.test: self.test.channel.reset_cycle()

    def set_auto(self, reason):
        if reason != self.auto_reason:
            self.log_event("AUTO PAUSE: " + reason if reason else "AUTO RESUME")
            self.auto_reason = reason; self._reset_all()

    def user_start(self):
        self.manual_run = True; self.auto_reason = ""; self._reset_all(); self.log_event("USER START")

    def user_pause(self):
        self.manual_run = False; self._reset_all(); self.log_event("USER PAUSE")

    def user_reset(self):
        with self.lock: self.records = []
        self._reset_all(discard=True); self.log_event("USER RESET (screen only)")

    def setup_mode(self, on):
        self.setup = on; self._reset_all()
        if not on: self.test = None
        self.log_event("ROI SETUP START" if on else "ROI SETUP END")

    def apply_station(self, cfg_ch):
        """เพิ่มหรือแก้สถานี แล้วบันทึก config.json"""
        with self.lock:
            names = [c["name"] for c in CFG["channels"]]
            if cfg_ch["name"] not in names and cfg_ch["name"] in self.used_names:
                raise ValueError("Station name already used: " + cfg_ch["name"])
            configs = list(CFG["channels"])
            if cfg_ch["name"] in names:
                configs[names.index(cfg_ch["name"])] = cfg_ch
            else:
                configs.append(cfg_ch)
            current = next((c for c in self.chs if c.name == cfg_ch["name"]), None)
            replacement = Channel(cfg_ch)
            if current and current.mode == replacement.mode and current.c["cell"] == cfg_ch["cell"] and current.c["roi"] == cfg_ch["roi"]:
                replacement.last_t, replacement.last_wall = current.last_t, current.last_wall
                replacement.quiet_since, replacement.completed = current.quiet_since, current.completed
                replacement.last_frame, replacement.paused_at = current.last_frame, current.paused_at
            save_cfg(dict(CFG, channels=configs))
            CFG["channels"] = configs
            active = {c.name: c for c in self.chs}
            active[replacement.name] = replacement
            self.chs = [active[c["name"]] for c in configs if c.get("enable", True)]
        self.log_event(f"ROI ACCEPT {cfg_ch['name']} cell={cfg_ch['cell']} on={cfg_ch['on_th']} off={cfg_ch['off_th']}")

    def disable_station(self, name):
        with self.lock:
            for c in CFG["channels"]:
                if c["name"] == name: c["enable"] = False
            save_cfg()
            self.chs = [c for c in self.chs if c.name != name]
        self.log_event(f"ROI DISABLE {name}")

    def delete_station(self, name):
        with self.lock:
            remaining = [c for c in CFG["channels"] if c["name"] != name]
            retired = sorted(set(CFG.get("retired_names", [])) | {name})
            archived = dict(CFG.get("retired_avg_divisors", {}))
            archived[name] = avg_divisors().get(name, 2)
            save_cfg(dict(CFG, channels=remaining, retired_names=retired, retired_avg_divisors=archived))
            CFG["retired_avg_divisors"] = archived
            CFG["retired_names"] = retired
            self.used_names.add(name)
            CFG["channels"] = remaining
            self.chs = [c for c in self.chs if c.name != name]
        self.log_event(f"ROI DELETE {name}")

    def grid_ok(self, g):
        if self.grid_ref is None or self.grid_ref.shape != g.shape: return True
        if self.grid_mask is None:
            H, W = g.shape; m = np.zeros_like(g)
            for k in (1, 2, 3):
                x, y = int(W * k / 4), int(H * k / 4)
                m[:, max(0, x - 1):x + 2] = 1; m[max(0, y - 1):y + 2, :] = 1
            self.grid_mask = m.astype(bool)
        return cv2.absdiff(g, self.grid_ref)[self.grid_mask].mean() < CFG["grid"]["diff_th"]

    def mouse_update(self, g, t):
        m = CFG["mouse"]
        if self.cursor is None: return False
        r = cv2.matchTemplate(g, self.cursor, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(r)
        if mx >= m["match_th"]:
            if self.m_last_pos and math.dist(loc, self.m_last_pos) > m["move_px"]:
                if self.m_last_move is None or t - self.m_last_move > m["gap_sec"]: self.m_start = t
                self.m_last_move = t
            self.m_last_pos = loc
        self.mouse_moving = self.m_last_move is not None and t - self.m_last_move <= m["gap_sec"]
        return self.mouse_moving and t - self.m_start >= m["hold_sec"]

    def run(self):
        activity = StationActivity()
        idle_since = {}
        cap = None; nxt = 0; per = 1.0 / CFG["proc_fps"]; sc = CFG["scale"]
        while True:
            if cap is None or not cap.isOpened():
                cap = cv2.VideoCapture(CFG["device"], cv2.CAP_V4L2)
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, CFG["width"]); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CFG["height"])
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, f = cap.read(); t = time.monotonic()
            if not ok:
                idle_since.clear()
                activity.observe(time.time(), {})
                self.set_auto("NO SIGNAL"); cap.release(); cap = None; time.sleep(1); continue
            if t < nxt: continue
            nxt = t + per
            if datetime.now().date() != self.today:
                self.today = datetime.now().date()
                with self.lock: self.records = []
            vw = CFG.get("view_w", 800)
            self.view = cv2.resize(f, (vw, int(vw * f.shape[0] / f.shape[1])))
            gf = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            g = cv2.resize(gf, None, fx=sc, fy=sc)
            if g.mean() < 5 or not self.grid_ok(g):
                idle_since.clear()
                activity.observe(time.time(), {})
                self.set_auto("NO SIGNAL" if g.mean() < 5 else "GRID")
                continue
            if self.auto_reason in ("GRID", "NO SIGNAL") and CFG["grid"]["auto_resume"]: self.set_auto("")
            if self.mouse_update(g, t) and self.auto_reason != "MOUSE": self.set_auto("MOUSE")
            ar = CFG["mouse"]["auto_resume_sec"]
            if self.auto_reason == "MOUSE" and ar > 0 and self.m_last_move and t - self.m_last_move >= ar:
                self.set_auto("")
            states = {}
            H, W = gf.shape
            with self.lock:
                if self.test:
                    if self.mouse_moving or self.auto_reason:
                        self.test.channel.reset_cycle()
                    else:
                        test = self.test
                        x, y, w, h = roi_to_px(test.cell, test.roi, W, H)
                        patch = f[y:y + h, x:x + w]
                        test.rgb = tuple(round(v) for v in cv2.mean(patch)[:3][::-1]) if patch.size else None
                        if patch.size:
                            cy, cx = patch.shape[0] // 2, patch.shape[1] // 2
                            sample = patch[max(0,cy-2):cy+3, max(0,cx-2):cx+3]
                            test.sample_rgb = tuple(round(v) for v in cv2.mean(sample)[:3][::-1])
                        test.step(gf, t, patch)
                for c in self.chs:
                    x, y, w, h = c.roi_rect(W, H)
                    records = c.frame_records(gf[y:y + h, x:x + w], f[y:y + h, x:x + w], t, self.counting, self.mouse_moving)
                    if self.counting and not self.mouse_moving:
                        if c.state == "ACTIVE" or c.last_t is not None:
                            states[c.name] = c.quiet_since is None or t - c.quiet_since < c.stop_th
                        else:
                            if c.name not in idle_since:
                                idle_since[c.name] = t
                            if t - idle_since[c.name] >= c.stop_th:
                                states[c.name] = False
                    for rec in records:
                        append_csv(log_path(self.today), FIELDS, rec)
                        self.records.append(rec)
                idle_since = {c.name: idle_since[c.name] for c in self.chs
                              if c.name in idle_since and c.last_t is None and self.counting and not self.mouse_moving}
            activity.observe(time.time(), states)

    def summary(self):
        with self.lock: recs = list(self.records); chs = list(self.chs)
        return [station_stats(c.name, c.std, [r for r in recs if r["station"] == c.name]) for c in chs]


def avg_divisors():
    divisors = dict(CFG.get("retired_avg_divisors", {}))
    divisors.update({c["name"]: 2 if c.get("avg_divide_by_two", True) else 1 for c in CFG["channels"]})
    return divisors


def station_stats(name, std, rows):
    cy = [float(r["cycle_s"]) for r in rows if r["type"] in ("CYCLE", "TIMING")]
    st = [float(r["interval_s"]) for r in rows if r["type"] == "STOP"]
    stops = [float(r["stop_s"]) for r in rows if r.get("stop_s") not in ("", None)]
    loss = sum(stops)
    run_t = sum(cy) + sum(st)
    return {"station": name, "std_ct_s": std, "n_cycle": sum(r["type"] in ("CYCLE", "COUNT") for r in rows),
            "last_s": cy[-1] if cy else "",
            "avg_ct_s": round(statistics.mean(cy) / avg_divisors().get(name, 2), 2) if cy else "",
            "min_ct_s": min(cy) if cy else "", "max_ct_s": max(cy) if cy else "",
            "sd_ct_s": round(statistics.stdev(cy), 2) if len(cy) > 1 else "",
            "n_stop": len(stops), "stop_total_s": round(loss, 1), "stop_total_min": round(loss / 60, 1),
            "measured_min": round(run_t / 60, 1),
            "stop_ratio_pct": round(loss / run_t * 100, 1) if run_t else ""}


# ------------------------------------------------------------------ export
def parse_dates(text):
    out = set()
    for part in text.replace(" ", "").split(","):
        if not part: continue
        if "-" in part:
            a, b = [datetime.strptime(x, DFMT).date() for x in part.split("-")]
            if a > b: a, b = b, a
            while a <= b: out.add(a); a += timedelta(days=1)
        else:
            out.add(datetime.strptime(part, DFMT).date())
    return sorted(out)


def export_dates(dates, station_names, std_map):
    dates = sorted(dates)
    tag = dates[0].strftime("%Y%m%d") + ("" if len(dates) == 1 else "-" + dates[-1].strftime("%Y%m%d"))
    folder = os.path.join(EXP, f"CT_{tag}_{datetime.now():%H%M%S}"); os.makedirs(folder)
    rows, evs = [], []
    for d in dates:
        rows += read_csv(log_path(d)); evs += read_csv(ev_path(d))

    std_map = dict(std_map)
    for row in rows:
        std_map.setdefault(row["station"], row["std_ct_s"])
    station_names = list(dict.fromkeys([*station_names, *std_map]))

    def wr(fn, fields, data):
        with open(os.path.join(folder, fn), "w", newline="", encoding="utf-8-sig") as fp:
            w = csv.DictWriter(fp, fieldnames=fields); w.writeheader(); w.writerows(data)

    wr("cycle_detail.csv", FIELDS, rows)
    summ = []
    for d in dates:
        ds = d.strftime(DFMT)
        for s in station_names:
            summ.append({"date": ds, **station_stats(s, std_map[s], [r for r in rows if r["date"] == ds and r["station"] == s])})
    for s in station_names:
        summ.append({"date": "TOTAL", **station_stats(s, std_map[s], [r for r in rows if r["station"] == s])})
    wr("summary_by_day.csv", ["date"] + list(station_stats("x", 0, []).keys()), summ)
    for s in station_names:
        wr(f"ct_{s}.csv", FIELDS, [r for r in rows if r["station"] == s])
    wr("events.csv", EV_FIELDS, evs)
    usb = [m for m in glob.glob("/media/*/*") if os.path.isdir(m)]
    copied, failed = [], []
    for u in usb:
        try:
            shutil.copytree(folder, os.path.join(u, os.path.basename(folder)))
            copied.append(u)
        except OSError as exc:
            failed.append(f"{u}: {exc}")
    return folder, len(rows), copied, failed


# ================================================================== GUI (PySide6)
from PySide6.QtCore import Qt, QTimer, QPointF, QDate, QTime, QDateTime, QRectF
from PySide6.QtGui import QPainterPath, QImage, QPixmap, QPainter, QPen, QColor, QFont, QShortcut, QKeySequence, QPolygonF
from PySide6.QtWidgets import (QApplication, QWidget, QLabel, QPushButton, QVBoxLayout, QHBoxLayout,
                               QGridLayout, QTableWidget, QTableWidgetItem, QHeaderView, QDialog,
                               QListWidget, QAbstractItemView, QLineEdit, QComboBox, QGroupBox, QFrame,
                               QSizePolicy, QTabWidget, QProgressBar, QMessageBox, QDateEdit, QDateTimeEdit, QStyledItemDelegate, QFileDialog, QMenu, QScrollArea, QStackedWidget, QCheckBox, QSpinBox, QColorDialog)

C_G, C_R, C_O, C_B, C_GR, C_N = "#2E7D32", "#C62828", "#EF6C00", "#1565C0", "#616161", "#1F3864"


def btn(text, color, fn, size=16, h=56):
    b = QPushButton(text)
    b.setStyleSheet(f"QPushButton{{background:{color};color:white;font-size:{size}px;font-weight:bold;"
                    f"border:0;border-radius:6px;padding:4px 10px}}QPushButton:pressed{{background:#333}}")
    b.setMinimumHeight(h); b.clicked.connect(fn); return b


def bgr_to_pixmap(img):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy())


# ------------------------------------------------------------------ Live view (ลากกรอบได้ตอน SETUP)
class VideoLabel(QLabel):
    def __init__(self, app):
        super().__init__(); self.app = app
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setText("รอสัญญาณภาพ CCTV")
        self.setStyleSheet("background:#10212b;color:#b7cbd3;border-radius:9px;font-size:19px")

    def _norm(self, ev):
        pix = self.pixmap()
        if pix is None or pix.isNull(): return None
        w, h = pix.width(), pix.height()
        x = (ev.position().x() - (self.width() - w) / 2) / w
        y = (ev.position().y() - (self.height() - h) / 2) / h
        if not self.app.drag and not (0 <= x <= 1 and 0 <= y <= 1): return None
        return min(1, max(0, x)), min(1, max(0, y))

    def mousePressEvent(self, ev):
        if self.app.setup and ev.button() == Qt.LeftButton:
            n = self._norm(ev); self.app.drag = [n, n] if n else None

    def mouseMoveEvent(self, ev):
        if self.app.setup and self.app.drag:
            self.app.drag[1] = self._norm(ev)

    def mouseReleaseEvent(self, ev):
        a = self.app
        if a.setup and a.drag and a.drag[0]:
            (x0, y0), (x1, y1) = a.drag[0], self._norm(ev)
            if abs(x1 - x0) > 0.005 and abs(y1 - y0) > 0.005:
                cell, roi = norm_to_cell(x0, y0, x1, y1); a.setup.set_roi(cell, roi)
        a.drag = None


# ------------------------------------------------------------------ Export dialog
def scroll_content(parent):
    scroll = QScrollArea(parent)
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.NoFrame)
    content = QWidget()
    scroll.setWidget(content)
    return scroll, content


def dialog_layout(dialog, width, height):
    area = dialog.screen().availableGeometry()
    dialog.resize(min(width, max(1, area.width() - 32)), min(height, max(1, area.height() - 64)))
    outer = QVBoxLayout(dialog)
    outer.setContentsMargins(0, 0, 0, 0)
    scroll, content = scroll_content(dialog)
    outer.addWidget(scroll)
    return QVBoxLayout(content)


class ExportDialog(QDialog):
    def __init__(self, app):
        super().__init__(app); self.app = app
        self.setWindowTitle("Export CSV"); self.setModal(True)
        L = dialog_layout(self, 540, 600)
        t = QLabel("เลือกวันที่ (กดได้หลายวัน)"); t.setStyleSheet("font-size:17px;font-weight:bold"); L.addWidget(t)
        self.lb = QListWidget(); self.lb.setSelectionMode(QAbstractItemView.MultiSelection)
        self.lb.setStyleSheet("font-size:16px")
        self.dates = available_dates()
        for d in self.dates: self.lb.addItem(d.strftime(DFMT))
        if self.dates: self.lb.item(0).setSelected(True)
        L.addWidget(self.lb)
        q = QHBoxLayout()
        for txt, fn in (("วันนี้", self.sel_today), ("เมื่อวาน", self.sel_yest), ("7 วัน", self.sel_7),
                        ("ทั้งหมด", self.sel_all), ("ล้าง", self.sel_none)):
            b = QPushButton(txt); b.setMinimumHeight(38); b.clicked.connect(fn); q.addWidget(b)
        L.addLayout(q)
        L.addWidget(QLabel("หรือพิมพ์วันที่: 23/10/2026, 24/10/2026  หรือ  23/10/2026-31/10/2026"))
        self.ent = QLineEdit(); self.ent.setStyleSheet("font-size:16px;padding:4px"); L.addWidget(self.ent)
        self.msg = QLabel(""); self.msg.setWordWrap(True); self.msg.setStyleSheet(f"color:{C_R};font-size:14px")
        L.addWidget(self.msg)
        b = QHBoxLayout(); b.addWidget(btn("EXPORT", C_B, self.do)); b.addWidget(btn("ปิด", C_GR, self.close))
        L.addLayout(b)

    def _sel(self, cond):
        for i, d in enumerate(self.dates): self.lb.item(i).setSelected(bool(cond(d)))
    def sel_today(self): t = datetime.now().date(); self._sel(lambda d: d == t)
    def sel_yest(self):  t = datetime.now().date() - timedelta(days=1); self._sel(lambda d: d == t)
    def sel_7(self):     t = datetime.now().date() - timedelta(days=6); self._sel(lambda d: d >= t)
    def sel_all(self):   self._sel(lambda d: True)
    def sel_none(self):  self._sel(lambda d: False)

    def do(self):
        try:
            txt = self.ent.text().strip()
            dates = parse_dates(txt) if txt else [self.dates[self.lb.row(i)] for i in self.lb.selectedItems()]
        except ValueError:
            self.msg.setText("รูปแบบวันที่ไม่ถูกต้อง ใช้ dd/mm/yyyy"); return
        if not dates:
            self.msg.setText("ยังไม่ได้เลือกวันที่"); return
        missing = [d.strftime(DFMT) for d in dates if not os.path.exists(log_path(d))]
        stds = {c["name"]: float(c.get("std_ct", DEF["std_ct"])) for c in CFG["channels"]}
        folder, n, usb, failed = export_dates(dates, list(stds), stds)
        t = f"Export {len(dates)} วัน, {n} แถว -> {os.path.basename(folder)}" + (" + USB" if usb else "")
        if failed: t += "\nUSB copy failed: " + "\n".join(failed)
        if missing: t += f"\n(ไม่มีข้อมูล: {', '.join(missing)})"
        self.msg.setStyleSheet(f"color:{C_G};font-size:14px"); self.msg.setText(t)
        self.app.msg.setText(t.split("\n")[0])
        self.app.msg.show()


# ------------------------------------------------------------------ กราฟ Motion (ROI SETUP)
class Graph(QWidget):
    def __init__(self):
        super().__init__(); self.t = None
        self.setMinimumHeight(190); self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def paintEvent(self, ev):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        W, H = self.width(), self.height()
        p.fillRect(0, 0, W, H, QColor("white")); p.setPen(QColor("#999")); p.drawRect(0, 0, W - 1, H - 1)
        t = self.t
        if t is None: p.end(); return
        vals = list(t.hist); n = t.hist.maxlen or 1
        top = max([t.m.on_th * 1.5, t.peak * 1.1, 5] + vals)
        y = lambda v: H - 15 - (v / top) * (H - 25)
        p.setFont(QFont("Sans", 8))
        for v, col, lab in ((t.m.on_th, C_R, "on"), (t.m.off_th, C_G, "off")):
            p.setPen(QPen(QColor(col), 1, Qt.DashLine)); p.drawLine(0, int(y(v)), W, int(y(v)))
            p.drawText(W - 70, int(y(v)) - 3, f"{lab} {v:g}")
        if t.noise is not None:
            p.setPen(QPen(QColor("#888"), 1, Qt.DotLine)); p.drawLine(0, int(y(t.noise)), W, int(y(t.noise)))
        if len(vals) >= 2:
            poly = QPolygonF([QPointF(W * (n - len(vals) + i) / n, y(v)) for i, v in enumerate(vals)])
            p.setPen(QPen(QColor(C_B), 2)); p.drawPolyline(poly)
        p.setPen(QColor("#333"))
        p.drawText(4, H - 3, f"-{CFG['roi_setup']['history_sec']} s"); p.drawText(W - 30, H - 3, "now")
        p.end()


# ------------------------------------------------------------------ ROI SETUP
class RoiSetup(QDialog):
    NEW = "+ NEW station"

    def __init__(self, app):
        super().__init__(app); self.app = app; e = self.e = app.e
        e.setup_mode(True); app.setup = self
        self.setWindowTitle("ROI SETUP"); self.setWindowFlags(Qt.Dialog | Qt.WindowTitleHint | Qt.WindowSystemMenuHint |
                            Qt.WindowMinimizeButtonHint | Qt.WindowCloseButtonHint)
        self.setStyleSheet("QLabel,QLineEdit,QComboBox,QPushButton{font-size:13px}")
        L = dialog_layout(self, 600, 760)
        area = self.screen().availableGeometry()
        self.move(area.right() - self.width() - 12, area.top() + 28)

        r1 = QHBoxLayout()
        r1.addWidget(self._b(QLabel("สถานี")))
        self.cb = QComboBox(); self.cb.setMinimumWidth(130); r1.addWidget(self.cb)
        r1.addWidget(QLabel("ชื่อ")); self.name = QLineEdit(); self.name.setMaximumWidth(110); r1.addWidget(self.name)
        self.delete_btn = btn("ลบสถานี", C_R, self.delete_station, 14, 40)
        r1.addWidget(self.delete_btn)
        r1.addStretch(); L.addLayout(r1)
        self.info = QLabel(); self.info.setWordWrap(True); L.addWidget(self.info)

        big = QHBoxLayout()
        self.v_now = self._big(big, "Motion ตอนนี้"); self.v_noise = self._big(big, "Noise (นิ่ง)")
        self.v_peak = self._big(big, "Peak (ชิ้นงาน)"); self.v_state = self._big(big, "สถานะ")
        L.addLayout(big)
        self.rgb_label = QLabel("Detect RGB · —")
        L.addWidget(self.rgb_label)
        self.color_on = QCheckBox("ใช้สี RGB ยืนยันชิ้นงานของสถานีนี้")
        L.addWidget(self.color_on)
        self.target = None
        color_row = QHBoxLayout()
        self.target_btn = QPushButton("เลือกสี")
        self.target_btn.clicked.connect(self.pick_color)
        color_row.addWidget(self.target_btn)
        sample_btn = QPushButton("เก็บสีจากกลางกรอบ")
        sample_btn.clicked.connect(self.sample_color)
        color_row.addWidget(sample_btn)
        L.addLayout(color_row)
        settings = QHBoxLayout()
        self.tolerance = QSpinBox()
        self.tolerance.setRange(0, 255)
        self.coverage = QSpinBox()
        self.coverage.setRange(1, 100)
        self.coverage.setSuffix("%")
        for text, widget in (("ค่าสีคลาดเคลื่อน ±", self.tolerance), ("พื้นที่สีขั้นต่ำ", self.coverage)):
            settings.addWidget(QLabel(text))
            settings.addWidget(widget)
            widget.valueChanged.connect(self.color_changed)
        self.color_on.toggled.connect(self.color_changed)
        L.addLayout(settings)
        self.graph = Graph(); L.addWidget(self.graph)

        st = QHBoxLayout()
        st.addWidget(btn("③ วัด Noise 5 s (ไม่มีชิ้นงาน)", C_N, self.idle, 14, 40))
        st.addWidget(btn("ล้าง Peak/ผลทดสอบ", C_GR, self.reset, 14, 40)); L.addLayout(st)

        modes = QHBoxLayout()
        modes.addWidget(QLabel("วิธีนับของสถานี"))
        self.mode = QComboBox()
        self.mode.addItem("Peak ถึง Peak (เดิม)", "peak")
        self.mode.addItem("นับเมื่อนิ่งครบเวลา", "still")
        modes.addWidget(self.mode)
        L.addLayout(modes)
        self.avg_half = QCheckBox("หาร Avg CT ของสถานีนี้ด้วย 2")
        L.addWidget(self.avg_half)
        gb = QGroupBox("Threshold (ใช้ทดสอบทันทีเมื่อแก้)"); g = QGridLayout(gb); self.ent = {}
        for i, (k, lab) in enumerate((("on_th", "on (แดง) >"), ("off_th", "off (เขียว) <"),
                                      ("min_on", "min_on เฟรม"), ("min_off", "min_off เฟรม"),
                                      ("std_ct", "Std CT s"), ("stop_th", "STOP ≥ s"),
                                      ("still_s", "นิ่งเพื่อจบรอบ (วินาที)"))):
            g.addWidget(QLabel(lab), i // 3, (i % 3) * 2, Qt.AlignRight)
            en = QLineEdit(); en.setMaximumWidth(70); en.textEdited.connect(self.push_th)
            g.addWidget(en, i // 3, (i % 3) * 2 + 1); self.ent[k] = en
        self.sug = QLabel(); self.sug.setWordWrap(True); self.sug.setStyleSheet(f"color:{C_G}")
        g.addWidget(self.sug, 3, 0, 1, 6)
        g.addWidget(btn("④ ใช้ค่าแนะนำ", C_G, self.use_sug, 14, 38), 4, 0, 1, 3)
        L.addWidget(gb)

        self.res = QLabel("ผลทดสอบการนับ: -"); self.res.setWordWrap(True); L.addWidget(self.res)
        L.addStretch()
        b = QHBoxLayout()
        b.addWidget(btn("⑤ ACCEPT", C_G, self.accept_roi, 18, 60))
        b.addWidget(btn("ปิดสถานีนี้", C_GR, self.disable, 15, 60))
        b.addWidget(btn("ปิด SETUP", C_R, self.close, 15, 60)); L.addLayout(b)

        self.mode.currentIndexChanged.connect(self.mode_changed)
        self.cell = self.roi = None
        self.reload_names(self.NEW); self.cb.currentTextChanged.connect(self.on_station); self.on_station()
        self.timer = QTimer(self); self.timer.timeout.connect(self.tick); self.timer.start(250)
        self.show()

    def _b(self, w): w.setStyleSheet("font-weight:bold"); return w

    def _big(self, lay, title):
        f = QFrame(); f.setFrameShape(QFrame.Box); v = QVBoxLayout(f)
        a = QLabel(title); a.setAlignment(Qt.AlignCenter); a.setStyleSheet("font-size:12px")
        b = QLabel("-"); b.setAlignment(Qt.AlignCenter); b.setStyleSheet("font-size:26px;font-weight:bold")
        v.addWidget(a); v.addWidget(b); lay.addWidget(f); return b

    def _info(self, text, color=C_B):
        self.info.setStyleSheet(f"color:{color}"); self.info.setText(text)

    def reload_names(self, current):
        self.cb.blockSignals(True); self.cb.clear()
        self.cb.addItems([c["name"] for c in CFG["channels"]] + [self.NEW]); self.cb.setCurrentText(current)
        self.cb.blockSignals(False)
        self.delete_btn.setEnabled(current != self.NEW)

    def mode_changed(self, *_):
        self.ent["still_s"].setEnabled(self.mode.currentData() == "still")
        if self.cell is not None:
            self.set_roi(self.cell, self.roi)

    def color_settings(self):
        return dict(rgb_enabled=self.color_on.isChecked(), rgb_target=self.target,
                    rgb_tolerance=self.tolerance.value(), rgb_percent=self.coverage.value())

    def color_changed(self, *_):
        self.target_btn.setText("RGB " + ", ".join(map(str, self.target)) if self.target else "เลือกสีตัวอย่าง")
        if self.cell is not None:
            self.set_roi(self.cell, self.roi)

    def pick_color(self):
        color = QColorDialog.getColor(QColor(*(self.target or [128,128,128])), self, "เลือกสีชิ้นงาน")
        if color.isValid():
            self.target = [color.red(), color.green(), color.blue()]
            self.color_changed()

    def sample_color(self):
        test = self.e.test
        if not test or not test.sample_rgb or self.e.auto_reason or self.e.mouse_moving:
            self._info("ต้องมีภาพสดและกรอบ ROI ก่อนเก็บสี", C_R)
            return
        self.target = list(test.sample_rgb)
        self.color_changed()

    def _set(self, d):
        self.avg_half.setChecked(d.get("avg_divide_by_two", True))
        self.cell = None
        self.target = d.get("rgb_target")
        self.color_on.setChecked(d.get("rgb_enabled", False))
        self.tolerance.setValue(d.get("rgb_tolerance", 30))
        self.coverage.setValue(d.get("rgb_percent", 20))
        self.color_changed()
        self.station_min_ct = d.get("min_ct", DEF["min_ct"])
        self.mode.blockSignals(True)
        self.mode.setCurrentIndex(1 if d.get("count_mode") == "still" else 0)
        self.mode.blockSignals(False)
        self.ent["still_s"].setEnabled(self.mode.currentData() == "still")
        for k, en in self.ent.items(): en.setText(str(d.get(k, DEF[k])))

    def on_station(self, *_):
        self.delete_btn.setEnabled(self.cb.currentText() != self.NEW)
        s = self.cb.currentText()
        if s == self.NEW:
            used = self.e.used_names | {c["name"] for c in CFG["channels"]}; n = 1
            while f"ST{n}" in used: n += 1
            self.name.setText(f"ST{n}"); self._set(DEF); self.cell = self.roi = None; self.e.test = None
            self._info("② ลากกรอบบนภาพ Live ด้านซ้าย ให้คลุมจุดที่ชิ้นงาน/แขนเครื่องผ่าน (เลี่ยงตัวหนังสือ OSD)")
        else:
            c = next(c for c in CFG["channels"] if c["name"] == s)
            self.name.setText(s); self._set(c); self.set_roi(c["cell"], c["roi"])
            self._info(f"แก้ {s}: ลากกรอบใหม่ได้ หรือปรับ threshold แล้วกด ACCEPT")

    def num(self, k):
        try: return float(self.ent[k].text())
        except ValueError: return float(DEF[k])

    def push_th(self, *_):
        if self.e.test:
            self.e.test.set_th(self.num("on_th"), self.num("off_th"), int(self.num("min_on")), int(self.num("min_off")), self.num("still_s"), self.num("stop_th"))

    def set_roi(self, cell, roi):
        self.cell, self.roi = cell, roi
        self.e.test = RoiTest(cell, roi, self.num("on_th"), self.num("off_th"),
                              int(self.num("min_on")), int(self.num("min_off")), self.num("still_s"), self.mode.currentData(), self.station_min_ct, self.num("stop_th"), self.color_settings())
        self._info(f"กรอบอยู่ช่อง CH{cell:02d}  →  ③ กดวัด Noise ตอนไม่มีชิ้นงาน แล้วรอชิ้นงานผ่าน 2-3 รอบ")

    def idle(self):
        if self.e.test: self.e.test.start_idle(time.monotonic())

    def reset(self):
        if self.e.test: self.e.test.reset_stats()

    def use_sug(self):
        s = self.e.test.suggest() if self.e.test else None
        if s:
            self.ent["on_th"].setText(str(s[0])); self.ent["off_th"].setText(str(s[1]))
            self.push_th(); self.reset()

    def tick(self):
        if self.isMinimized() or self.app.isMinimized() or not self.isVisible(): return
        t = self.e.test; self.graph.t = t
        rgb = t.rgb if t and not self.e.auto_reason and not self.e.mouse_moving else None
        self.rgb_label.setText("Detect RGB · " + ("R {}   G {}   B {}".format(*rgb) if rgb else "—"))
        if t and rgb and self.color_on.isChecked() and self.target:
            self.rgb_label.setText(self.rgb_label.text() + f"   ·   พื้นที่สีตรง {t.channel.color_area:.1f}%")
        if t:
            self.v_now.setText(f"{t.m.act:.1f}")
            self.v_noise.setText("วัด..." if t.idle_until else ("-" if t.noise is None else f"{t.noise:.1f}"))
            self.v_peak.setText(f"{t.peak:.1f}")
            red = t.m.state == "ACTIVE"
            self.v_state.setText("แดง" if red else "เขียว")
            self.v_state.setStyleSheet(f"font-size:26px;font-weight:bold;color:{C_R if red else C_G}")
            s = t.suggest()
            self.sug.setText(f"แนะนำ: on = {s[0]}, off = {s[1]}   |   Peak/Noise = {s[2]}x → {s[3]}" if s
                             else "แนะนำ: ต้องมีค่า Noise และ Peak ก่อน")
            iv = t.intervals[-8:]; txt = f"ผลทดสอบ: นับแล้ว {t.count} รอบ"
            if iv:
                txt += f"  |  เริ่มถึงเริ่ม ล่าสุด: {', '.join(map(str, iv))} s  |  เฉลี่ย {statistics.mean(iv):.1f} s"
                if min(iv) < self.num("std_ct") * 0.5:
                    txt += "\n⚠ มีช่วงสั้นกว่าครึ่งของ Std CT → ตรวจช่วงนิ่งกลางรอบและเวลานิ่งเพื่อจบรอบ"
            self.res.setText(txt)
        else:
            for w in (self.v_now, self.v_noise, self.v_peak, self.v_state): w.setText("-")
        self.graph.update()

    def accept_roi(self):
        if self.cell is None:
            self._info("ยังไม่ได้ลากกรอบ", C_R); return
        nm = self.name.text().strip() or "ST?"
        try:
            still_s = float(self.ent["still_s"].text())
            if not math.isfinite(still_s) or still_s <= 0: raise ValueError
        except ValueError:
            self._info("เวลานิ่งเพื่อจบรอบต้องเป็นจำนวนวินาทีที่มากกว่า 0", C_R); return
        ch = {"count_mode": self.mode.currentData(), "still_s": still_s, "name": nm, "cell": self.cell, "roi": self.roi,
              "on_th": self.num("on_th"), "off_th": self.num("off_th"),
              "min_on": int(self.num("min_on")), "min_off": int(self.num("min_off")),
              "std_ct": self.num("std_ct"), "min_ct": self.station_min_ct, "stop_th": self.num("stop_th"), "enable": True}
        if self.color_on.isChecked() and self.target is None:
            self._info("เลือกสีตัวอย่างก่อนเปิดใช้ RGB", C_R)
            return
        ch["avg_divide_by_two"] = self.avg_half.isChecked()
        ch.update(self.color_settings())
        if ch["off_th"] >= ch["on_th"]:
            self._info("off ต้องน้อยกว่า on", C_R); return
        if nm != self.cb.currentText() and any(c["name"] == nm for c in CFG["channels"]):
            self._info("Station name already in use: " + nm, C_R)
            return
        try:
            self.e.apply_station(ch)
        except (ValueError, OSError) as exc:
            self._info(str(exc), C_R)
            return
        self.reload_names(nm)
        self._info(f"✔ บันทึก {nm} แล้ว  → เลือก + NEW station เพื่อเพิ่มสถานีถัดไป", C_G)

    def delete_station(self):
        name = self.cb.currentText()
        if name == self.NEW: return
        answer = QMessageBox.question(self, "ลบสถานี", f"ลบสถานี {name} ออกจากการตั้งค่า? ข้อมูล CSV เดิมจะยังอยู่",
                                      QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes: return
        try:
            self.e.delete_station(name)
        except OSError as error:
            self._info(str(error), C_R)
            return
        self.reload_names(self.NEW)
        self.on_station()
        self.app.drag = None
        self._info(f"ลบสถานี {name} แล้ว", C_G)

    def disable(self):
        s = self.cb.currentText()
        if s != self.NEW:
            self.e.disable_station(s); self._info(f"ปิด {s} แล้ว (ข้อมูลเดิมยังอยู่)", C_GR)

    def done(self, result):
        if self.app.setup is self:
            self.timer.stop()
            self.e.setup_mode(False)
            self.app.setup = None
            self.app.drag = None
        super().done(result)
        self.deleteLater()


# ------------------------------------------------------------------ Main window
ICT = timezone(timedelta(hours=7))


class StationTimeline(QWidget):
    TRACK_HEIGHT = 32
    ROW_HEIGHT = 40

    def __init__(self):
        super().__init__()
        self.names = []
        self.intervals = {}
        self.origin = 0
        self.fit_tracks()

    def refresh(self, names, day=None):
        import sqlite3
        if day is None:
            day = (datetime.now(ICT) - timedelta(hours=8)).date()
        start = datetime(day.year, day.month, day.day, 8, tzinfo=ICT)
        self.origin = start.timestamp()
        self.names = names
        self.intervals = {name: [] for name in names}
        path = os.path.join(DATA, "station_activity.sqlite3")
        if os.path.isfile(path):
            db = sqlite3.connect(path, timeout=0.1)
            try:
                for name, begin, end, running in db.execute(
                    "SELECT station,start,end,running FROM activity WHERE end>=? AND start<? ORDER BY start,id",
                    (self.origin, self.origin + 86400)):
                    self.intervals.setdefault(name, []).append((begin, end, running))
            except sqlite3.OperationalError as exc:
                self.setToolTip(str(exc))
            finally:
                db.close()
        self.names = list(self.intervals)
        self.fit_tracks()
        self.update()

    def fit_tracks(self):
        fm = self.fontMetrics()
        self.axis_height = fm.height() + 10
        self.label_margin = (fm.horizontalAdvance("08:00 +1") + 1) // 2 + 4
        self.name_width = min(160, max([48] + [fm.horizontalAdvance(n) + 8 for n in self.names]))
        left = max(self.name_width, self.label_margin)
        spacing = fm.horizontalAdvance("08:00 +1") + 6
        self.setMinimumSize(left + 24 * spacing + self.label_margin,
                            self.axis_height + self.ROW_HEIGHT * max(1, len(self.names)))

    def track_geometry(self):
        left = max(self.name_width, self.label_margin)
        return left, max(1, self.width() - left - self.label_margin)

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return super().mousePressEvent(event)
        x, y = event.position().x(), event.position().y() - self.axis_height
        left, width = self.track_geometry()
        row = int(y // self.ROW_HEIGHT)
        if 0 <= row < len(self.names) and y % self.ROW_HEIGHT <= self.TRACK_HEIGHT and left <= x <= left + width:
            self.show_intervals(self.names[row], self.origin + (x - left) * 86400 / width)

    def show_intervals(self, name, stamp):
        dialog = QDialog(self)
        dialog.setWindowTitle(f"การทำงานของสถานี · {name}")
        area = self.screen().availableGeometry()
        dialog.resize(min(780, area.width()-24), min(470, area.height()-50))
        layout = QVBoxLayout(dialog)
        clicked = datetime.fromtimestamp(stamp, ICT)
        heading = QLabel(f"{name}   ·   ประวัติการทำงาน")
        heading.setTextFormat(Qt.PlainText)
        heading.setStyleSheet("font-size:19px;font-weight:bold;color:#163744")
        layout.addWidget(heading)
        layout.addWidget(QLabel(f"จุดที่คลิก  {clicked:%d/%m/%Y  %H:%M:%S} น.  (เวลาไทย)"))
        summary = QLabel("ไม่มีข้อมูลการทำงาน ณ จุดที่คลิก")
        summary.setWordWrap(True)
        summary.setStyleSheet("background:#edf3f5;color:#173746;padding:8px;font-size:15px;font-weight:bold")
        layout.addWidget(summary)
        table = QTableWidget(0, 5)
        table.setHorizontalHeaderLabels(["สถานะ", "วันที่เริ่ม", "เวลาเริ่ม", "ถึงเวลา", "เวลาที่ตรวจพบ"])
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        table.horizontalHeader().setMinimumSectionSize(84)
        table.verticalHeader().hide()
        table.verticalHeader().setDefaultSectionSize(30)
        table.setWordWrap(False)
        table.setShowGrid(False)
        table.setAlternatingRowColors(True)
        table.setStyleSheet("QTableWidget{background:white;alternate-background-color:#f4f7f8;color:#173746;"
                            "selection-background-color:#d4e8fc;selection-color:#14324a}"
                            "QHeaderView::section{background:#e8eff2;color:#264955;padding:4px;border:0}")
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setSelectionMode(QAbstractItemView.SingleSelection)
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        layout.addWidget(table)
        selected = None
        descriptions = []
        groups = [(state, list(parts)) for state, parts in
                  groupby(self.intervals[name], key=lambda part: part[2])]
        for index, (running, parts) in enumerate(groups):
            spans = []
            for lo, hi, _ in parts:
                lo, hi = max(lo, self.origin), min(hi, self.origin + 86400)
                if hi <= lo:
                    continue
                if spans and lo <= spans[-1][1]:
                    spans[-1] = (spans[-1][0], max(spans[-1][1], hi))
                else:
                    spans.append((lo, hi))
            if not spans:
                continue
            begin, end = spans[0][0], spans[-1][1]
            hit = any(lo <= stamp < hi for lo, hi in spans)
            if not running and index + 1 == len(groups):
                if hit:
                    since = datetime.fromtimestamp(begin, ICT)
                    summary.setText(f"เริ่มหยุด {since:%d/%m %H:%M:%S} · รอยืนยันการกลับมาทำงาน")
                continue
            if not running:
                end = groups[index + 1][1][0][0]
            row = table.rowCount()
            table.insertRow(row)
            first, last = (datetime.fromtimestamp(v, ICT) for v in (begin, end))
            seconds = int(sum(hi - lo for lo, hi in spans))
            duration = " ".join(text for number, text in (
                (seconds//3600, f"{seconds//3600} ชม."), (seconds//60%60, f"{seconds//60%60} นาที"),
                (seconds%60, f"{seconds%60} วิ.")) if number) or "0 วิ."
            status = "ทำงาน" if running else "หยุด"
            until = last.strftime("%H:%M:%S") + (" (+1)" if first.date() != last.date() else "")
            end_label = "บันทึกถึง" if running else "กลับมาทำงาน"
            descriptions.append(f"{status}ตั้งแต่ {first:%d/%m %H:%M:%S}   ·   {end_label} {last:%d/%m %H:%M:%S}   ·   เวลาที่ตรวจพบ {duration}")
            for col, value in enumerate((status, first.strftime("%d/%m/%Y"), first.strftime("%H:%M:%S"),
                                         until, f"{seconds//3600:02}:{seconds//60%60:02}:{seconds%60:02}")):
                item = QTableWidgetItem(value)
                item.setTextAlignment(Qt.AlignCenter)
                if col == 0:
                    item.setForeground(QColor("#00604f" if running else "#854800"))
                    item.setBackground(QColor("#d7f2e9" if running else "#fff0cf"))
                table.setItem(row, col, item)
            if hit:
                selected = row
        def update_summary():
            rows = table.selectionModel().selectedRows()
            if rows:
                summary.setText(descriptions[rows[0].row()])
        table.itemSelectionChanged.connect(update_summary)
        if selected is None:
            table.setFocusPolicy(Qt.ClickFocus)
        else:
            table.selectRow(selected)
        close = QPushButton("ปิด")
        close.setMinimumSize(80, 32)
        close.clicked.connect(dialog.accept)
        layout.addWidget(close, 0, Qt.AlignRight)
        if selected is not None:
            QTimer.singleShot(0, lambda: table.scrollToItem(table.item(selected, 0), QAbstractItemView.PositionAtCenter))
        dialog.exec()

    def paintEvent(self, event):
        p = QPainter(self)
        fm = p.fontMetrics()
        left, width = self.track_geometry()
        for i, name in enumerate(self.names):
            y = self.axis_height + self.ROW_HEIGHT * i
            p.setPen(QColor("#173746"))
            p.drawText(QRectF(0,y,left-4,self.TRACK_HEIGHT), Qt.AlignVCenter, fm.elidedText(name, Qt.ElideRight, left-4))
            track = QRectF(left,y,width,self.TRACK_HEIGHT)
            p.fillRect(track, QColor("#e2e8ec"))
            for begin, end, running in self.intervals[name]:
                lo = max(0, begin-self.origin)
                hi = min(86400, end-self.origin)
                if hi > lo:
                    p.fillRect(QRectF(left+width*lo/86400,y,max(1,width*(hi-lo)/86400),self.TRACK_HEIGHT),
                               QColor("#008575" if running else "white"))
            p.setPen(QColor("#9bafb6"))
            p.drawRect(track)
        for h in range(25):
            x = left + width*h/24
            label = "08:00 +1" if h == 24 else f"{(8+h)%24:02}:00"
            tw = fm.horizontalAdvance(label)
            p.setPen(QColor("#365664"))
            p.drawText(round(x - tw / 2), fm.ascent()+2, label)
            p.drawLine(round(x), self.axis_height - 5, round(x), self.axis_height - 1)
        if not self.names:
            p.drawText(4, 38, "ยังไม่มีสถานี")
        p.end()


class HourlyPlot(QWidget):
    def __init__(self):
        super().__init__()
        self.counts = [0] * 24
        self.display(self.counts)

    def display(self, counts):
        self.counts = list(counts)
        fm = self.fontMetrics()
        slot = max(fm.horizontalAdvance("00:00"), fm.horizontalAdvance(str(max(counts)))) + 8
        self.setMinimumSize(60 + slot * 24, 105)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        fm = p.fontMetrics()
        p.fillRect(self.rect(), QColor("white"))
        step = max(1, math.ceil(max(self.counts) / 4))
        limit = 4 * step
        left = fm.horizontalAdvance(str(limit)) + 12
        slot = (self.width() - left - 6) / 24
        bottom = self.height() - fm.height() - 7
        height = bottom - fm.height() - 6
        for tick in range(5):
            y = bottom - tick * height / 4
            p.setPen(QColor("#deeaed"))
            p.drawLine(QPointF(left, y), QPointF(left + slot * 24, y))
            p.setPen(QColor("#365664"))
            p.drawText(QRectF(0, y - fm.height()/2, left - 5, fm.height()),
                       Qt.AlignRight | Qt.AlignVCenter, str(tick * step))
        for i, count in enumerate(self.counts):
            x = left + i * slot
            bar_height = height * count / limit
            y = bottom - bar_height
            if count:
                p.fillRect(QRectF(x + slot * 0.16, y, slot * 0.68, bar_height), QColor("#008575"))
            p.setPen(QColor("#153846"))
            p.drawText(QRectF(x, y - fm.height() - 2, slot, fm.height()), Qt.AlignCenter, str(count))
            p.drawText(QRectF(x, bottom + 3, slot, fm.height()), Qt.AlignCenter, f"{(8+i)%24:02}:00")
        p.end()


class CycleHistory(QWidget):
    def __init__(self):
        super().__init__()
        self.signature = None
        self.follow = True
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 3, 4, 2)
        layout.setSpacing(3)
        nav = QHBoxLayout()
        nav.addWidget(QLabel("สถานี"))
        self.station = QComboBox()
        self.station.addItem("ทุกสถานี", None)
        self.station.setMinimumContentsLength(6)
        self.station.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        nav.addWidget(self.station)
        nav.addStretch()
        self.date = QDateEdit()
        self.date.setDisplayFormat("dd/MM/yyyy")
        self.date.setCalendarPopup(True)
        self.date.setMinimumHeight(34)
        self.station.setMinimumHeight(34)
        for label, offset in [("‹", -1), ("›", 1)]:
            button = QPushButton(label)
            button.setMinimumSize(36, 34)
            button.setStyleSheet("font-size:18px")
            button.setAccessibleName("วันก่อนหน้า" if offset < 0 else "วันถัดไป")
            button.clicked.connect(lambda checked=False, n=offset: self.date.setDate(self.date.date().addDays(n)))
            nav.addWidget(button)
            if offset == -1:
                nav.addWidget(self.date)
            else:
                self.next_button = button
        current = QPushButton("วันนี้")
        current.setMinimumSize(52, 34)
        current.clicked.connect(self.go_current)
        nav.addWidget(current)
        layout.addLayout(nav)
        self.summary = QLabel()
        layout.addWidget(self.summary)
        self.plot = HourlyPlot()
        views = QTabWidget()
        plot_scroll = QScrollArea()
        plot_scroll.setWidgetResizable(True)
        plot_scroll.setFrameShape(QFrame.NoFrame)
        plot_scroll.setWidget(self.plot)
        views.addTab(plot_scroll, "รายชั่วโมง")
        self.stops = QTableWidget(0, 3)
        self.stops.setHorizontalHeaderLabels(["สถานี", "เริ่มหยุด (ประมาณ)", "กลับมาทำงาน"])
        self.stops.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.stops.verticalHeader().hide()
        self.stops.setEditTriggers(QAbstractItemView.NoEditTriggers)
        views.addTab(self.stops, "ช่วงหยุดเครื่อง")
        layout.addWidget(views, 1)
        self.period = QLabel()
        layout.addWidget(self.period)
        self.date.dateChanged.connect(self.select_day)
        self.station.currentIndexChanged.connect(self.refresh)
        self.go_current()

    def select_day(self):
        self.follow = False
        self.refresh()

    def go_current(self):
        self.follow = True
        self.refresh()

    def refresh(self):
        today = datetime.now(ICT).date()
        current = QDate(today.year, today.month, today.day)
        self.date.blockSignals(True)
        self.date.setMaximumDate(current)
        if self.follow:
            self.date.setDate(current)
        self.date.blockSignals(False)
        self.next_button.setEnabled(self.date.date() < current)
        day = self.date.date().toPython()
        start = datetime(day.year, day.month, day.day, 8, tzinfo=ICT)
        end = start + timedelta(days=1)
        # Log filenames and timestamps use the capture computer's local time.
        first = start.astimezone().date()
        last = (end - timedelta(seconds=1)).astimezone().date()
        paths = [log_path(first + timedelta(days=i)) for i in range((last - first).days + 1)]
        try:
            stamps = [os.stat(path) if os.path.exists(path) else None for path in paths]
            configured = tuple(c["name"] for c in CFG["channels"])
            selected = self.station.currentData()
            divisors = avg_divisors()
            signature = (day, selected, configured, divisors, [(st.st_size, st.st_mtime_ns) if st else None for st in stamps])
            if signature == self.signature:
                return
            rows = [row for path in paths for row in read_csv(path)]
        except OSError:
            self.summary.setText("อ่านประวัติไม่ได้ กำลังลองอีกครั้ง")
            self.signature = None
            self.plot.display([0] * 24)
            self.stops.setRowCount(0)
            self.period.clear()
            return
        names = sorted(set(configured) | {r["station"] for r in rows if r.get("station")})
        if names != [self.station.itemData(i) for i in range(1, self.station.count())]:
            self.station.blockSignals(True)
            self.station.clear()
            self.station.addItem("ทุกสถานี", None)
            for name in names:
                self.station.addItem(name, name)
            self.station.setCurrentIndex(max(0, self.station.findData(selected)) if selected else 0)
            self.station.blockSignals(False)
            selected = self.station.currentData()
        buckets = [[] for _ in range(24)]
        counts = [0] * 24
        stops = []
        for row in rows:
            try:
                stamp = datetime.strptime(row["date"] + " " + row["red_now"], DFMT + " " + TFMT).astimezone(ICT)
                if not start <= stamp < end or (selected and row.get("station") != selected):
                    continue
                hour = int((stamp - start).total_seconds() // 3600)
                counts[hour] += row["type"] in ("CYCLE", "COUNT")
                if row["type"] == "STOP":
                    stopped = stamp - timedelta(seconds=float(row["stop_s"]))
                    stops.append((stamp, stopped, row["station"]))
                if row["type"] in ("CYCLE", "TIMING"):
                    # Match the Avg CT convention in station_stats.
                    seconds = float(row["cycle_s"]) / divisors.get(row["station"], 2)
                    if 0 <= seconds < float("inf"):
                        buckets[hour].append(seconds)
            except (TypeError, KeyError, ValueError):
                continue
        samples = [v for bucket in buckets for v in bucket]
        mean = f"{statistics.mean(samples):.2f}" if samples else "—"
        self.summary.setText(f"จำนวนครั้งรายชั่วโมง     ·     รวม {sum(counts)} ครั้ง     ·     เฉลี่ย {mean} วินาที")
        self.plot.display(counts)
        self.stops.setRowCount(len(stops))
        for index, (resume, stopped, station) in enumerate(sorted(stops, reverse=True)):
            for col, text in enumerate((station, stopped.strftime("%d/%m %H:%M:%S"), resume.strftime("%d/%m %H:%M:%S"))):
                self.stops.setItem(index, col, QTableWidgetItem(text))
        self.period.setText(f"{start:%d/%m/%Y} 08:00  –  {end:%d/%m/%Y} 08:00 · เวลาไทย")
        self.signature = signature


class MachineStatusBadge(QStyledItemDelegate):
    def paint(self,painter,option,index):
        label = index.data()
        ink,background = {"ทำงาน":("#087050","#e0f2eb"),"หยุดทำงาน":("#96580f","#fff1dd"),
                          "ไม่มีสัญญาณ":("#52666d","#eaf0f1")}[label]
        text = "●  "+label
        width = min(option.rect.width()-4,option.fontMetrics.horizontalAdvance(text)+14)
        rect = QRectF(0,0,width,22)
        rect.moveCenter(QPointF(option.rect.center()))
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(background))
        painter.drawRoundedRect(rect,10,10)
        painter.setPen(QColor(ink))
        painter.drawText(rect,Qt.AlignCenter,text)
        painter.restore()


class MachineShiftTimeline(StationTimeline):
    """One track per station across just the selected shift."""
    COLORS = ("#179576", "#ecaa51", "#b6c7cb")

    def fit_tracks(self):
        self.setMinimumWidth(260)
        self.setFixedHeight(28 * max(1,len(self.names)) + 24)

    def display(self, names, intervals, start, finish):
        self.origin = start
        self.finish = finish
        self.names = list(names)
        self.intervals = {name: [] for name in self.names}
        for name, lo, hi, state in intervals:
            if name in self.intervals and lo < finish and hi > start:
                self.intervals[name].append((max(lo,start),min(hi,finish),state))
        self.fit_tracks()
        self.update()

    def track_geometry(self):
        left = min(120,max([56]+[self.fontMetrics().horizontalAdvance(n)+8 for n in self.names]))
        return left,max(1,self.width()-left-4)

    def paintEvent(self,event):
        p = QPainter(self)
        left,width = self.track_geometry()
        if not self.names:
            p.drawText(self.rect(),Qt.AlignCenter,"ไม่มีสถานีในช่วงที่เลือก")
            return
        duration = self.finish-self.origin
        for i,name in enumerate(self.names):
            y = 28*i+3
            p.setPen(QColor("#244940"))
            p.drawText(QRectF(0,y,left-6,20),Qt.AlignLeft|Qt.AlignVCenter,
                       p.fontMetrics().elidedText(name,Qt.ElideRight,left-6))
            track = QRectF(left,y,width,20)
            path = QPainterPath()
            path.addRoundedRect(track,4,4)
            p.save()
            p.setClipPath(path)
            p.fillRect(track,QColor(self.COLORS[2]))
            for lo,hi,running in self.intervals[name]:
                x = left+width*(lo-self.origin)/duration
                p.fillRect(QRectF(x,y,width*(hi-lo)/duration,20),QColor(self.COLORS[0 if running else 1]))
            p.restore()
        y = 28*len(self.names)
        for fraction,align in ((0,Qt.AlignLeft),(.5,Qt.AlignHCenter),(1,Qt.AlignRight)):
            stamp = datetime.fromtimestamp(self.origin+duration*fraction,ICT)
            p.drawText(QRectF(left,y,width,20),align|Qt.AlignVCenter,stamp.strftime("%H:%M"))

    def mousePressEvent(self,event):
        x,y = event.position().x(),event.position().y()-3
        left,width = self.track_geometry()
        row = int(y//28)
        if event.button()==Qt.LeftButton and 0<=row<len(self.names) and y%28<20 and left<=x<left+width:
            self.show_intervals(self.names[row],self.origin+(x-left)*(self.finish-self.origin)/width)


class OverviewChart(QWidget):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.values = []
        self.labels = []
        self.setMinimumSize(165, 108)

    def display(self, values, labels):
        self.values, self.labels = values, labels
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        if self.kind == "status":
            d = min(w - 16, h - 24)
            rect = QRectF((w-d)/2, 4, d, d)
            colors = ["#119878", "#efad65", "#dce4e2"]
            start = 90 * 16
            total = sum(self.values)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(colors[-1]))
            p.drawEllipse(rect)
            for value, color in zip(self.values, colors):
                span = round(5760 * value / total) if total else 0
                p.setBrush(QColor(color))
                p.drawPie(rect, start, -span)
                start -= span
            p.setBrush(QColor("white"))
            p.drawEllipse(rect.adjusted(d*.13,d*.13,-d*.13,-d*.13))
            p.setPen(QColor("#153d38"))
            percent = f"{100*self.values[0]/total:.1f}%" if total else "—"
            p.drawText(rect, Qt.AlignCenter, percent)
            p.drawText(QRectF(0,h-20,w,20),Qt.AlignCenter,"เขียว ทำงาน  ·  ส้ม หยุด  ·  เทา ไม่มีข้อมูล")
            return
        left, top, bottom = 30, 10, h-22
        width = max(1,w-left-10)
        peak = max([v for v in self.values if v is not None]+[1])
        for i in range(3):
            y = bottom-(bottom-top)*i/2
            p.setPen(QColor("#dfebe7"))
            p.drawLine(QPointF(left,y),QPointF(w-8,y))
            p.setPen(QColor("#536d68"))
            p.drawText(QRectF(0,y-8,left-3,16),Qt.AlignRight|Qt.AlignVCenter,f"{peak*i/2:.0f}")
        step = width/max(1,len(self.values))
        label_width = max((p.fontMetrics().horizontalAdvance(t) for t in self.labels),default=36)+6
        prev = None
        for i,v in enumerate(self.values):
            x = left+(i+.5)*step
            if v is not None:
                y = bottom-v*(bottom-top)/peak
                if self.kind == "bars":
                    p.fillRect(QRectF(x-step*.32,y,step*.64,bottom-y),QColor("#209a7c"))
                else:
                    point = QPointF(x,y)
                    p.setPen(QPen(QColor("#128566"),2))
                    if prev is not None:
                        p.drawLine(prev,point)
                    p.drawEllipse(point,2,2)
                    prev = point
            else:
                prev = None
            if i % max(1,math.ceil(label_width/step)) == 0:
                p.setPen(QColor("#536d68"))
                p.drawText(QRectF(max(0,min(w-label_width,x-label_width/2)),bottom+2,label_width,18),Qt.AlignCenter,self.labels[i])


class OverviewBanner(QFrame):
    def paintEvent(self, event):
        from PySide6.QtGui import QLinearGradient, QPainterPath
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        w,h = self.width(),self.height()
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(self.rect()),12,12)
        painter.setClipPath(clip)
        gradient = QLinearGradient(0,0,w,0)
        gradient.setColorAt(0,QColor("#103735"))
        gradient.setColorAt(1,QColor("#164b42"))
        painter.fillRect(self.rect(),gradient)
        painter.setPen(QPen(QColor(100,180,152,30),1))
        for i in range(12):
            x = w*(.48+i*.05)
            painter.drawLine(QPointF(x,0),QPointF(x,h))
        for coords,dashed in [([(.47,.95),(.54,.95),(.58,.58),(.64,.58),(.67,.7),(.72,.7),(.77,.12),(.83,.12),(.86,.30),(.90,.30),(.94,-.08)],False),
                              ([(.65,1),(.68,.84),(.77,.84),(.81,.57),(.87,.57),(.91,.39),(1,.39)],True)]:
            painter.setPen(QPen(QColor("#509b82"),1.4,Qt.DashLine if dashed else Qt.SolidLine))
            painter.drawPolyline(QPolygonF([QPointF(x*w,y*h) for x,y in coords]))


def overview_icon(name, color="#286653"):
    from PySide6.QtGui import QIcon
    paths = {
        "camera": "M3 6h12v12H3z M15 10l6-3v10l-6-3",
        "grid": "M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z",
        "cycle": "M20 10a8 8 0 1 0-1 7 M20 4v6h-6",
        "clock": "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0z M12 7v5l4 2",
        "target": "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0z M16 12a4 4 0 1 1-8 0 4 4 0 0 1 8 0z",
        "play": "M7 4l13 8-13 8z",
        "pause": "M8 5v14 M16 5v14",
        "hourglass": "M5 3h14 M5 21h14 M7 3v3c0 3 3 4 5 6-2 2-5 3-5 6v3 M17 3v3c0 3-3 4-5 6 2 2 5 3 5 6v3",
        "machine": "M3 19V9l6 3V8l6 3 1-7h4l1 15z M7 16h1 M12 16h1",
        "trend": "M3 4v16h18 M6 15l5-6 4 3 5-7",
        "bell": "M4 17h16l-2-3v-4a6 6 0 0 0-12 0v4z M10 20q2 3 4 0",
        "filter": "M3 5h18 M6 10h12 M9 15h6 M11 19h2",
        "download": "M12 3v12 M7 10l5 5 5-5 M4 16v4h16v-4",
        "back": "M20 12H4 M10 6l-6 6 6 6",
    }
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="48" height="48">'
           f'<path d="{paths[name]}" fill="none" stroke="{color}" stroke-width="1.8" '
           'stroke-linecap="round" stroke-linejoin="round"/></svg>')
    pix = QPixmap()
    pix.loadFromData(svg.encode(), "SVG")
    return QIcon(pix)


class ProductionOverview(QWidget):
    def __init__(self, app):
        super().__init__()
        self.app = app
        self.cache = None
        self.setObjectName("production")
        self.setStyleSheet("""
            QWidget#production, QWidget#overviewBody {background:#f3f7f6}
            QWidget {font-family:'Segoe UI Variable Text','Noto Sans Thai','Leelawadee UI',sans-serif;font-size:13px}
            QLabel {color:#223f40;font-size:13px}
            QFrame#sheet {background:white;border:1px solid #dfe9e6;border-radius:9px}
            QLabel#strong {font-weight:600;font-size:15px}
            QPushButton,QDateEdit,QComboBox {background:white;color:#20443d;border:1px solid #d8e5df;border-radius:6px;padding:5px}
            QPushButton:hover {background:#e2f2eb}
        """)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0,0,0,0)
        outer.setSpacing(0)
        sidebar = QFrame()
        self.sidebar = sidebar
        sidebar.setFixedWidth(176)
        sidebar.setStyleSheet("QFrame{background:white} QPushButton{text-align:left;padding:8px;color:#355851;border:0} QPushButton:hover{background:#f0f6f3} QPushButton:checked{background:#dcefe6;color:#10533f;font-weight:bold}")
        nav = QVBoxLayout(sidebar)
        nav.setSpacing(5)
        brand_row = QHBoxLayout()
        camera = QLabel()
        camera.setPixmap(overview_icon("camera","white").pixmap(18,18))
        camera.setFixedSize(28,28)
        camera.setAlignment(Qt.AlignCenter)
        camera.setStyleSheet("background:#12644f;border-radius:7px")
        brand_row.addWidget(camera)
        brand = QLabel("CCTV Cycle Time")
        brand.setObjectName("strong")
        brand_row.addWidget(brand)
        nav.addLayout(brand_row)
        nav.addWidget(QLabel("      Production Monitor"))
        nav.addSpacing(24)
        nav.addWidget(QLabel("พื้นที่ทำงาน"))
        sidebar_scroll = QScrollArea()
        sidebar_scroll.setFrameShape(QFrame.NoFrame)
        sidebar_scroll.setWidgetResizable(True)
        sidebar_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        sidebar_scroll.setWidget(sidebar)
        self.nav_scroll = sidebar_scroll
        outer.addWidget(sidebar_scroll)
        scroll, content = scroll_content(self)
        content.setObjectName("overviewBody")
        outer.addWidget(scroll,1)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(28,12,28,16)
        layout.setSpacing(10)
        self.crumb = QLabel()
        layout.addWidget(self.crumb)
        banner = self.banner = OverviewBanner()
        banner.setMinimumHeight(125)
        heading = QVBoxLayout(banner)
        heading.setContentsMargins(21,12,18,12)
        for text,size,weight in [("PRODUCTION OVERVIEW",10,600),("CCTV Cycle Time Dashboard",28,700),
                                 ("ติดตามภาพรวมการผลิต และเวลารอบการทำงานของทุกเครื่องจักร",12,400)]:
            label = QLabel(text)
            label.setStyleSheet(f"color:white;background:transparent;font-size:{size}px;font-weight:{weight}")
            heading.addWidget(label)
            if size == 28:
                self.page_heading = label
            if size == 12:
                self.page_description = label
        self.subtitle = QLabel()
        self.subtitle.setStyleSheet("color:#c2ded4;background:transparent;font-size:11px")
        heading.addWidget(self.subtitle)
        layout.addWidget(banner)
        def sheet():
            panel = QFrame()
            panel.setObjectName("sheet")
            return panel
        filter_card = sheet()
        filter_card.setObjectName("filterBar")
        icons = os.path.join(BASE, "icons").replace(os.sep, "/")
        filter_card.setStyleSheet("""
            QFrame#filterBar {background:#fff;border:1px solid #d9e6e3;border-radius:12px}
            QFrame#filterBar QLabel {color:#21403e;font-size:12px}
            QFrame#filterBar QDateEdit, QFrame#filterBar QComboBox, QPushButton#period {
                background:white;color:#173a36;border:1px solid #d5e3df;border-radius:6px;
                font-size:12px;padding:0px 21px 0px 9px}
            QFrame#filterBar QDateEdit, QFrame#filterBar QComboBox {padding:0px 0px 0px 6px}
            QFrame#filterBar QDateEdit:hover, QFrame#filterBar QComboBox:hover, QPushButton#period:hover {
                border-color:#7fae9e;background:#fbfdfc}
            QFrame#filterBar QDateEdit:focus, QFrame#filterBar QComboBox:focus {border-color:#25866b}
            QDateEdit::drop-down, QComboBox::drop-down {subcontrol-origin:border;subcontrol-position:center right;
                border:0;width:22px;background:transparent}
            QDateEdit::down-arrow {image:url("ICON_DIR/filter-calendar.svg");width:12px;height:12px}
            QComboBox::down-arrow {image:url("ICON_DIR/filter-chevron.svg");width:12px;height:12px}
            QPushButton#period::menu-indicator, QPushButton#exportFilter::menu-indicator {
                subcontrol-origin:padding;subcontrol-position:center right;right:7px;width:10px;height:10px;
                image:url("ICON_DIR/filter-chevron.svg")}
            QPushButton#exportFilter {background:#14644f;border:1px solid #14644f;border-radius:6px;
                color:white;font-size:12px;font-weight:600;padding:0px 20px 0px 8px}
            QPushButton#exportFilter:hover {background:#0e5040}
            QPushButton#exportFilter::menu-indicator {image:url("ICON_DIR/filter-chevron-white.svg")}
        """.replace("ICON_DIR",icons))
        self.filter_grid = QGridLayout(filter_card)
        self.filter_grid.setContentsMargins(10,8,10,9)
        self.filter_grid.setHorizontalSpacing(6)
        self.filter_grid.setVerticalSpacing(6)
        self.first, self.last = QDateEdit(), QDateEdit()
        today = datetime.now(ICT).date()
        self.station = QComboBox()
        self.station.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.station.addItem("ทุกสถานี",None)
        self.shift = QComboBox()
        for name, hours in (("กะเช้า (08–16)", (8,8)), ("กะบ่าย (16–00)", (16,8)),
                            ("กะดึก (00–08)", (0,8)), ("ทุกกะ (00–24)", (0,24))):
            self.shift.addItem(name,hours)
        self.grouping = QComboBox()
        self.grouping.addItems(["รายชั่วโมง","รายวัน"])
        self.filter_label = QWidget()
        filter_name = QHBoxLayout(self.filter_label)
        filter_name.setContentsMargins(0,0,0,0)
        filter_name.setSpacing(4)
        filter_icon = QLabel()
        filter_icon.setPixmap(overview_icon("filter").pixmap(14,14))
        filter_name.addWidget(filter_icon)
        filter_name.addWidget(QLabel("ตัวกรอง"))
        self.filter_label.setFixedHeight(34)
        self.filter_fields = []
        for text,editor in (("วันที่เริ่ม",self.first),("วันที่สิ้นสุด",self.last),("สถานี",self.station),("กะการผลิต",self.shift),("แสดงข้อมูล",self.grouping)):
            if isinstance(editor,QDateEdit):
                editor.setCalendarPopup(True)
                editor.setDisplayFormat("dd/MM/yyyy")
                editor.setDate(QDate(today.year,today.month,today.day))
            field = QWidget()
            col = QVBoxLayout(field)
            col.setContentsMargins(0,0,0,0)
            col.setSpacing(3)
            caption = QLabel(text)
            caption.setBuddy(editor)
            caption.setStyleSheet("font-weight:500;color:#28413e")
            col.addWidget(caption)
            editor.setFixedHeight(34)
            editor.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Fixed)
            editor.setAccessibleName(text)
            col.addWidget(editor)
            self.filter_fields.append(field)
        self.quick = QPushButton("ช่วงเวลา")
        quick_menu = QMenu(self.quick)
        for label,offset,days in (("วันนี้",0,1),("เมื่อวาน",1,1),("7 วันล่าสุด",0,7),("30 วันล่าสุด",0,30)):
            quick_menu.addAction(label,lambda checked=False,o=offset,n=days:self.set_period(o,n))
        self.quick.setMenu(quick_menu)
        self.quick.setObjectName("period")
        self.quick.setFixedHeight(34)
        self.export_button = QPushButton(overview_icon("download","white"), "ส่งออก")
        self.export_button.setObjectName("exportFilter")
        self.export_button.setFixedHeight(34)
        export_menu = QMenu(self.export_button)
        export_menu.addAction("ส่งออกตารางหน้านี้ (CSV)", lambda:self.export_filtered(False))
        export_menu.addAction("ส่งออกรายการดิบที่กรอง (CSV)", lambda:self.export_filtered(True))
        self.export_button.setMenu(export_menu)
        self.raw_rows = []
        layout.addWidget(filter_card)
        self.filter_columns = 0
        self.arrange_filters()
        self.sections = QStackedWidget()
        layout.addWidget(self.sections,1)
        # Each section scrolls independently so a wide chart cannot stretch the shared filters.
        def section():
            pane, body = scroll_content(self.sections)
            self.sections.addWidget(pane)
            area = QVBoxLayout(body)
            area.setContentsMargins(2,4,2,4)
            return area
        layout = section()
        overview_title = QLabel("ภาพรวมการผลิต")
        overview_title.setObjectName("strong")
        layout.addWidget(overview_title)
        cards = QHBoxLayout()
        self.metrics = []
        for name,unit,sub,icon,bg,fg in [
                ("จำนวนรอบทั้งหมด","รอบ","Total Cycle Count","cycle","#e3f5ed","#178365"),
                ("เวลารอบเฉลี่ย","วินาที","Average Cycle Time","clock","#e7f1fa","#428bb8"),
                ("เวลามาตรฐานเฉลี่ย","วินาที","Standard Cycle Time","target","#efe9fa","#8265ae"),
                ("เครื่องที่กำลังทำงาน","เครื่อง","สถานะล่าสุด","play","#e3f5eb","#42966a"),
                ("เครื่องที่หยุดทำงาน","เครื่อง","สถานะล่าสุด","pause","#fff0dd","#b58136"),
                ("เวลาหยุดสะสม","นาที","Total Downtime","hourglass","#fceae7","#ba6558")]:
            card = sheet()
            box = QVBoxLayout(card)
            box.setSpacing(2)
            badge = QLabel()
            badge.setPixmap(overview_icon(icon,fg).pixmap(17,17))
            badge.setFixedSize(25,25)
            badge.setAlignment(Qt.AlignCenter)
            badge.setStyleSheet(f"color:{fg};background:{bg};border-radius:6px;font-size:16px")
            box.addWidget(badge)
            box.addWidget(QLabel(name))
            line = QHBoxLayout()
            value = QLabel("—")
            value.setStyleSheet("font-weight:600;font-size:24px;color:#163c38")
            line.addWidget(value);line.addWidget(QLabel(unit));line.addStretch()
            box.addLayout(line)
            caption = QLabel(sub)
            caption.setStyleSheet("color:#627e78;font-size:11px")
            box.addWidget(caption)
            self.metrics.append(value)
            cards.addWidget(card,1)
        layout.addLayout(cards)
        charts = QHBoxLayout()
        self.plots = []
        self.chart_titles = []
        for kind,name,description in (("bars","จำนวนรอบรายชั่วโมง","ปริมาณการผลิตในแต่ละช่วงเวลา"),("line","แนวโน้มเวลาต่อรอบ","ค่าเฉลี่ยเวลารอบการผลิต (วินาที)"),("status","สัดส่วนสถานะการทำงาน","สัดส่วนเวลาของสถานีที่เลือก")):
            card = sheet()
            box = QVBoxLayout(card)
            title = QLabel(name)
            self.chart_titles.append(title)
            title.setObjectName("strong")
            box.addWidget(title)
            box.addWidget(QLabel(description))
            plot = OverviewChart(kind)
            box.addWidget(plot,1)
            charts.addWidget(card,4 if kind!="status" else 3)
            self.plots.append(plot)
        layout.addLayout(charts,3)
        bottom = QHBoxLayout()
        machine_card,alert_card = sheet(),sheet()
        left,right = QVBoxLayout(machine_card),QVBoxLayout(alert_card)
        left.addWidget(QLabel("สถานะเครื่องจักร"))
        self.table = app.summary_table()
        left.addWidget(self.table)
        right.addWidget(QLabel("แจ้งเตือนล่าสุด"))
        self.alerts = QListWidget()
        right.addWidget(self.alerts)
        bottom.addWidget(machine_card,5);bottom.addWidget(alert_card,2)
        layout.addLayout(bottom,2)
        machines = section()
        station_card = sheet()
        station_box = QVBoxLayout(station_card)
        station_heading = QLabel("สถานะรายสถานี")
        station_heading.setObjectName("strong")
        station_box.addWidget(station_heading)
        station_box.addWidget(QLabel("สถานะ ณ สิ้นสุดช่วงที่เลือก · เวลารอบเป็นวินาที"))
        self.machine_table = self.detail_table(["เครื่องจักร / สถานี","สถานะล่าสุด","จำนวนรอบ","ล่าสุด (วิ.)",
                                               "เฉลี่ย (วิ.)","มาตรฐาน (วิ.)","ต่ำสุด / สูงสุด (วิ.)","หยุด (ครั้ง)","เวลาหยุด"])
        self.machine_table.setItemDelegateForColumn(1,MachineStatusBadge(self.machine_table))
        self.machine_table.horizontalHeader().setMinimumSectionSize(100)
        self.machine_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.machine_table.horizontalHeader().setSectionResizeMode(0,QHeaderView.ResizeToContents)
        self.machine_table.verticalHeader().setDefaultSectionSize(40)
        station_box.addWidget(self.machine_table)
        machines.addWidget(station_card)
        track_card = sheet()
        track_box = QVBoxLayout(track_card)
        day_row = QHBoxLayout()
        track_title = QLabel("ไทม์ไลน์การทำงาน")
        track_title.setObjectName("strong")
        day_row.addWidget(track_title)
        day_row.addStretch()
        self.track_day = QDateEdit()
        self.track_day.setDisplayFormat("dd/MM/yyyy")
        self.track_day.setCalendarPopup(True)
        self.track_day.setDate(self.last.date())
        self.track_day.setAccessibleName("วันที่ไทม์ไลน์")
        day_row.addWidget(self.track_day)
        track_box.addLayout(day_row)
        track_box.addWidget(QLabel("ช่วงเวลาที่แต่ละสถานีทำงาน หยุด หรือไม่มีสัญญาณ"))
        self.machine_tracks = MachineShiftTimeline()
        track_box.addWidget(self.machine_tracks)
        track_box.addWidget(QLabel('<span style="color:#179576">●</span> ทำงาน　'
                                   '<span style="color:#ecaa51">●</span> หยุดทำงาน　'
                                   '<span style="color:#8da5aa">●</span> ไม่มีสัญญาณ / ไม่มีข้อมูล'))
        machines.addWidget(track_card)
        machines.addStretch()
        self.track_day.dateChanged.connect(self.refresh)
        performance = section()
        self.performance_plot = OverviewChart("line")
        performance.addWidget(self.performance_plot,1)
        self.hour_table = self.detail_table(["ชั่วโมง", "จำนวนรอบ", "Avg CT (วินาที)"])
        performance.addWidget(self.hour_table,2)
        status = section()
        self.status_plot = OverviewChart("status")
        status.addWidget(self.status_plot,1)
        self.state_table = self.detail_table(["สถานี", "ทำงาน (นาที)", "หยุด (นาที)", "ไม่มีข้อมูล (นาที)"])
        status.addWidget(self.state_table,2)
        notices = section()
        self.notice_table = self.detail_table(["สถานี", "กลับมาทำงาน (เวลาไทย)", "หยุดนาน (นาที)"])
        notices.addWidget(self.notice_table)
        self.nav_buttons = []
        self.page_descriptions = ["ติดตามภาพรวมการผลิต และเวลารอบการทำงานของทุกเครื่องจักร",
                                  "จำนวนรอบ เวลารอบ และเวลาหยุดแยกตามสถานี",
                                  "จำนวนรอบและเวลารอบเฉลี่ยจำแนกตามชั่วโมง",
                                  "เวลาทำงาน เวลาหยุด และช่วงที่ไม่มีข้อมูลตามสถานี",
                                  "ประวัติช่วงหยุดที่สิ้นสุดแล้ว เรียงจากล่าสุด"]
        for index,(icon,label) in enumerate((("grid","ภาพรวม"),("machine","สถานะเครื่องจักร"),
                                             ("trend","วิเคราะห์ประสิทธิภาพ"),("clock","สัดส่วนสถานะ"),
                                             ("bell","การแจ้งเตือน"))):
            button = QPushButton(overview_icon(icon),label)
            button.setCheckable(True)
            button.setCursor(Qt.PointingHandCursor)
            button.clicked.connect(lambda checked=False, page=index: self.show_section(page))
            self.nav_buttons.append(button)
            nav.addWidget(button)
        self.show_section(0)
        nav.addStretch()
        back = QPushButton(overview_icon("back"), "กลับหน้าหลัก")
        back.clicked.connect(app.back_to_main)
        nav.addWidget(back)
        self.first.dateChanged.connect(lambda: self.date_changed(self.first))
        self.last.dateChanged.connect(lambda: self.date_changed(self.last))
        for combo in (self.station,self.shift,self.grouping):
            combo.currentIndexChanged.connect(self.refresh)

    def set_period(self, offset, days):
        last = datetime.now(ICT).date()-timedelta(days=offset)
        first = last-timedelta(days=days-1)
        for editor,day in ((self.first,first),(self.last,last)):
            editor.blockSignals(True)
            editor.setDate(QDate(day.year,day.month,day.day))
            editor.blockSignals(False)
        self.refresh()

    def export_filtered(self, raw):
        self.refresh()
        if raw:
            headers = FIELDS
            records = [[row.get(key,"") for key in headers] for row in self.raw_rows]
        else:
            table = (self.table,self.machine_table,self.hour_table,self.state_table,self.notice_table)[self.sections.currentIndex()]
            headers = [table.horizontalHeaderItem(col).text() for col in range(table.columnCount())]
            records = [[table.item(row,col).text() for col in range(table.columnCount())] for row in range(table.rowCount())]
        tag = self.first.date().toString("yyyyMMdd")+"-"+self.last.date().toString("yyyyMMdd")
        path,_ = QFileDialog.getSaveFileName(self,"ส่งออกข้อมูลที่กรอง",f"dashboard_{tag}.csv","CSV (*.csv)")
        if path:
            try:
                with open(path,"w",encoding="utf-8-sig",newline="") as output:
                    writer = csv.writer(output)
                    writer.writerow(headers)
                    writer.writerows(records)
            except OSError as exc:
                QMessageBox.warning(self,"ส่งออก CSV",str(exc))


    def date_changed(self, changed):
        if self.first.date() > self.last.date():
            other = self.last if changed is self.first else self.first
            other.blockSignals(True)
            other.setDate(changed.date())
            other.blockSignals(False)
        self.refresh()

    def arrange_filters(self):
        compact = self.width() < 940
        self.sidebar.setFixedWidth(150 if compact else 176)
        self.nav_scroll.setFixedWidth(self.sidebar.width()+2)
        columns = 8 if self.width() >= 1220 else (4 if self.width() >= 880 else 2)
        if columns == self.filter_columns:
            return
        self.filter_columns = columns
        widgets = [self.filter_label,*self.filter_fields,self.quick,self.export_button]
        # Keep desktop controls compact; only the gutter before Export grows.
        for widget,preferred in zip(widgets,(60,106,106,156,112,93,77,88)):
            widget.setMinimumWidth(preferred if columns==8 else 0)
            widget.setMaximumWidth(preferred if columns==8 else 16777215)
            self.filter_grid.removeWidget(widget)
        if getattr(self,"machine_section_active",False):
            widgets.remove(self.filter_fields[-1])
        for col in range(9):
            self.filter_grid.setColumnStretch(col,0)
        if columns == 8:
            for col,widget in enumerate(widgets):
                self.filter_grid.addWidget(widget,0,8 if widget is self.export_button else col,Qt.AlignBottom)
            self.filter_grid.setColumnStretch(7,1)
        else:
            self.filter_grid.addWidget(self.filter_label,0,0,1,columns)
            for i,widget in enumerate(widgets[1:]):
                self.filter_grid.addWidget(widget,1+i//columns,i%columns,Qt.AlignBottom)
            for col in range(columns):
                self.filter_grid.setColumnStretch(col,1)

    def resizeEvent(self,event):
        super().resizeEvent(event)
        if hasattr(self,"filter_columns"):
            self.arrange_filters()

    def show_section(self,index):
        self.machine_section_active = index==1
        self.banner.setVisible(index!=1)
        self.filter_fields[-1].setVisible(index!=1)
        self.filter_columns = 0
        self.arrange_filters()
        self.sections.setCurrentIndex(index)
        for i,button in enumerate(self.nav_buttons):
            button.setChecked(i==index)
        label = self.nav_buttons[index].text()
        self.crumb.setText(label if index==1 else "แดชบอร์ด   /   " + label)
        self.crumb.setStyleSheet("font-size:20px;font-weight:600" if index==1 else "")
        self.page_heading.setText(label if index else "CCTV Cycle Time Dashboard")
        self.page_description.setText(self.page_descriptions[index])
        self.sections.currentWidget().verticalScrollBar().setValue(0)

    def detail_table(self, headers):
        table = QTableWidget(0,len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        table.verticalHeader().hide()
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setAlternatingRowColors(True)
        table.setShowGrid(False)
        return table

    def detail_rows(self,table,rows):
        table.setRowCount(len(rows))
        for i,row in enumerate(rows):
            for j,value in enumerate(row):
                item = QTableWidgetItem(str(value))
                item.setTextAlignment(Qt.AlignCenter)
                table.setItem(i,j,item)

    def refresh(self):
        import sqlite3
        first, last = self.first.date().toPython(), self.last.date().toPython()
        now = datetime.now(ICT)
        start = datetime(first.year,first.month,first.day,tzinfo=ICT)
        offset, length = self.shift.currentData()
        start += timedelta(hours=offset)
        end = datetime(last.year,last.month,last.day,tzinfo=ICT)+timedelta(hours=offset+length)
        day_count = (last-first).days+1
        daily = self.grouping.currentIndex()==1
        # Cumulative seconds inside the selected shifts, used for clipping multi-day intervals.
        def elapsed(stamp):
            delta = min(max(stamp-start.timestamp(),0), (end-start).total_seconds())
            days, remainder = divmod(delta,86400)
            return days*length*3600 + min(remainder,length*3600)
        self.chart_titles[0].setText("จำนวนรอบ"+self.grouping.currentText())
        self.hour_table.horizontalHeaderItem(0).setText("วันที่" if daily else "ชั่วโมง")
        self.track_day.blockSignals(True)
        self.track_day.setDateRange(self.first.date(),self.last.date())
        self.track_day.blockSignals(False)
        track_day = self.track_day.date().toPython()
        track_start = datetime(track_day.year,track_day.month,track_day.day,offset,tzinfo=ICT).timestamp()
        selected = self.station.currentData()
        files = [log_path(day) for day in available_dates() if start.astimezone().date() <= day <= end.astimezone().date()]
        database = os.path.join(DATA,"station_activity.sqlite3")
        try:
            signature = (first,last,track_day,offset,length,daily,selected,self.app.e.counting,avg_divisors(), tuple((c["name"],c.get("std_ct"),c.get("enable",True)) for c in CFG["channels"]),
                         [(path,os.stat(path).st_mtime_ns) for path in files+[database] if os.path.exists(path)],int(now.timestamp())//15)
            if signature == self.cache:
                return
            rows = []
            for path in sorted(files):
                for row in read_csv(path):
                    t = datetime.strptime(row["date"]+" "+row["red_now"],DFMT+" "+TFMT).astimezone(ICT)
                    if start <= t < end and offset <= t.hour < offset+length:
                        rows.append((t,row))
            intervals = []
            if os.path.isfile(database) and start < end:
                with sqlite3.connect(database,timeout=.1) as db:
                    intervals = db.execute("SELECT station,start,end,running FROM activity WHERE end>=? AND start<? ORDER BY start,id",(start.timestamp(),end.timestamp())).fetchall()
                db.close()
            standards = {c["name"]: c.get("std_ct",DEF["std_ct"]) for c in CFG["channels"] if c.get("enable",True)}
            for _,row in rows:
                standards.setdefault(row["station"],row["std_ct_s"])
            for name,*_ in intervals:
                standards.setdefault(name,DEF["std_ct"])
            names = list(standards)
            if names != [self.station.itemData(i) for i in range(1,self.station.count())]:
                self.station.blockSignals(True)
                self.station.clear()
                self.station.addItem("ทุกสถานี",None)
                for name in names: self.station.addItem(name,name)
                self.station.setCurrentIndex(max(0,self.station.findData(selected)) if selected else 0)
                self.station.blockSignals(False)
                selected = self.station.currentData()
            groups = {n:[] for n in names if not selected or n==selected}
            counts = [0]*(day_count if daily else length)
            samples = [[] for _ in counts]
            divisors = avg_divisors()
            self.raw_rows = [row for _,row in rows if row["station"] in groups]
            for t,row in rows:
                name = row["station"]
                if name in groups:
                    groups[name].append(row)
                    bucket = (t.date()-first).days if daily else t.hour-offset
                    counts[bucket] += row["type"] in ("CYCLE","COUNT")
                    if row["type"] in ("CYCLE","TIMING"):
                        samples[bucket].append(float(row["cycle_s"])/divisors.get(name,2))
            stats = [station_stats(n,standards[n],records) for n,records in groups.items()]
            self.app.fill_summary(self.table,stats)
            # For completed shifts, use the last instant before the boundary.
            cutoff = min(now.timestamp(),end.timestamp())
            if cutoff >= start.timestamp():
                within_day = (cutoff-start.timestamp()) % 86400
                cutoff -= max(0,within_day-length*3600)
            self.machine_tracks.display(groups,intervals,track_start,track_start+length*3600)
            channel_info = {c["name"]:c for c in CFG["channels"]}
            last_states = {}
            for name,lo,hi,state in intervals:
                if hi > start.timestamp() and lo < cutoff and hi >= cutoff-(20 if cutoff==now.timestamp() else 0.001):
                    last_states[name] = state
            machine_rows = []
            for r in stats:
                n = r["station"]
                state = last_states.get(n) if cutoff>=start.timestamp() else None
                label = "ไม่มีสัญญาณ" if state is None else ("ทำงาน" if state else "หยุดทำงาน")
                def number(key):
                    return "—" if r[key]=="" else f"{float(r[key]):.1f}"
                minutes = r["stop_total_s"]/60
                elapsed_text = f"{int(minutes//60)} ชม. {minutes%60:g} นาที" if minutes>=60 else f"{minutes:g} นาที"
                machine_rows.append((n,label,r["n_cycle"],number("last_s"),number("avg_ct_s"),number("std_ct_s"),
                                     number("min_ct_s")+" / "+number("max_ct_s"),r["n_stop"],elapsed_text))
            self.detail_rows(self.machine_table,machine_rows)
            for i,r in enumerate(stats):
                n = r["station"]
                meta = channel_info.get(n,{})
                identity = self.machine_table.item(i,0)
                identity.setTextAlignment(Qt.AlignLeft|Qt.AlignVCenter)
                identity.setIcon(overview_icon("machine"))
                if meta.get("display_name"):
                    identity.setText(f"{meta['display_name']}\n{n}")
                if r["avg_ct_s"]!="" and r["avg_ct_s"]>float(r["std_ct_s"]):
                    self.machine_table.item(i,5).setForeground(QColor("#a55a12"))
            self.machine_table.setMinimumHeight(min(360,50+40*max(1,len(stats))))
            self.alerts.clear()
            notices = []
            for stamp,row in reversed(rows):
                if row["type"] == "STOP" and row["station"] in groups:
                    notices.append((row["station"],stamp.strftime("%d/%m/%Y %H:%M:%S"),f'{float(row["stop_s"])/60:.2f}'))
                    self.alerts.addItem(f"{stamp:%d/%m %H:%M}   {row['station']}   หยุด {float(row['stop_s']):g} วินาที")
            if not self.alerts.count():
                self.alerts.addItem("ไม่มีช่วงหยุดในช่วงวันที่เลือก")
            self.detail_rows(self.notice_table,notices)
            station_seconds = {n:[0.,0.] for n in groups}
            seconds = [0.,0.]
            latest = {}
            for n,lo,hi,state in intervals:
                if n in groups:
                    span = max(0,elapsed(min(hi,now.timestamp()))-elapsed(lo))
                    seconds[0 if state else 1] += span
                    station_seconds[n][0 if state else 1] += span
                    latest[n] = (hi,state)
            live = [state for hi,state in latest.values() if 0<=now.timestamp()-hi<=20 and self.app.e.counting and start <= now < end and offset <= now.hour < offset+length]
            flat = [v for hour in samples for v in hour]
            duration = elapsed(now.timestamp())*len(groups)
            values = [f"{sum(counts):,}", f"{statistics.mean(flat):.1f}" if flat else "—",
                      f"{statistics.mean(float(standards[n]) for n in groups):.1f}" if groups else "—",
                      live.count(1),live.count(0),f"{sum(r['stop_total_s'] for r in stats)/60:g}"]
            labels = ([(first+timedelta(days=i)).strftime("%d/%m/%Y") for i in range(day_count)] if daily
                      else [f"{i:02}:00" for i in range(offset,offset+length)])
            active_hours = [hour for hour in range(len(labels)) if counts[hour] or samples[hour]]
            visible = slice(active_hours[0],active_hours[-1]+1) if active_hours else slice(None)
            self.plots[0].display(counts[visible],labels[visible])
            self.plots[1].display([statistics.mean(h) if h else None for h in samples[visible]],labels[visible])
            self.plots[2].display(seconds+[max(0,duration-sum(seconds))],[])
            self.performance_plot.display(self.plots[1].values,self.plots[1].labels)
            self.status_plot.display(self.plots[2].values,[])
            self.detail_rows(self.hour_table,[(labels[h],counts[h],f"{statistics.mean(samples[h]):.2f}" if samples[h] else "—")
                                              for h in range(len(labels))])
            period = elapsed(now.timestamp())
            self.detail_rows(self.state_table,[(n,f"{on/60:.1f}",f"{off/60:.1f}",f"{max(0,period-on-off)/60:.1f}")
                                              for n,(on,off) in station_seconds.items()])
            for widget,value in zip(self.metrics,values): widget.setText(str(value))
            self.subtitle.setText(f"{self.shift.currentText()}   ·   {first:%d/%m/%Y} – {last:%d/%m/%Y}   ·   เวลาไทย" if first<=last else "กรุณาเลือกวันที่สิ้นสุดหลังวันที่เริ่ม")
            self.cache = signature
        except (OSError,sqlite3.Error,ValueError,TypeError,KeyError,csv.Error):
            self.subtitle.setText("อ่านข้อมูลไม่ได้ กรุณาตรวจสอบไฟล์บันทึก")
            for widget in self.metrics: widget.setText("—")
            for plot in [*self.plots,self.performance_plot,self.status_plot]: plot.display([],[])
            for table in (self.table,self.machine_table,self.hour_table,self.state_table,self.notice_table):
                table.setRowCount(0)
            self.alerts.clear()
            self.raw_rows = []
            self.machine_tracks.display([],[],track_start,track_start+length*3600)
            self.cache = None


class App(QWidget):
    COLS = (("station", "St."), ("last_s", "Last"), ("avg_ct_s", "Avg CT"), ("std_ct_s", "Std"),
            ("n_cycle", "N"), ("n_stop", "Stop"), ("stop_total_min", "Stop min"))

    def __init__(self, eng):
        super().__init__(); self.e = eng; self.setup = None; self.drag = None
        self.setWindowTitle("CCTV Cycle Time v1.4 (PySide6)")
        self.setObjectName("dashboard")
        self.setStyleSheet("""
            QWidget#dashboard { background:#eaf0f2; color:#123343; }
            QFrame#controls, QFrame#history { background:white; border:1px solid #c5d7e2; border-radius:7px; }
            QFrame#controls QLabel#sectionTitle { color:#12394a; font-size:20px; font-weight:bold; padding-bottom:3px; }
            QLabel#sectionTitle { color:#14384a; font-size:15px; font-weight:bold; }
            QTabWidget::pane { background:white; border:0; border-top:1px solid #d5e2e8; }
            QTabBar::tab { min-height:24px; padding:3px 8px; color:#345261; background:white; }
            QTabBar::tab:selected { background:#e1f1ed; color:#006b61; border-radius:5px; }
            QTableWidget { background:white; color:#203944; alternate-background-color:#f3f7f8; border:0; }
            QHeaderView::section { background:#f2f7f8; color:#324c59; padding:4px; border:0; }
        """)
        shell = QVBoxLayout(self)
        shell.setContentsMargins(0,0,0,0)
        self.pages = QStackedWidget()
        shell.addWidget(self.pages)
        self.main_page = QWidget()
        self.pages.addWidget(self.main_page)
        L = QVBoxLayout(self.main_page)
        L.setContentsMargins(6, 4, 6, 8)
        L.setSpacing(6)
        header = QHBoxLayout()
        title = QLabel("CCTV  /  Cycle Time")
        title.setStyleSheet("color:#123343;font-size:18px;font-weight:bold")
        header.addWidget(title)
        header.addStretch()
        self.status = QLabel()
        self.status.setWordWrap(True)
        header.addWidget(self.status)
        L.addLayout(header)
        self.video = VideoLabel(self)
        L.addWidget(self.video, 60)
        body = QHBoxLayout()
        body.setSpacing(5)
        body_scroll, body_content = scroll_content(self)
        body.setContentsMargins(0, 0, 0, 0)
        body_content.setLayout(body)
        L.addWidget(body_scroll, 40)

        controls = QFrame()
        controls.setObjectName("controls")
        body.addWidget(controls, 27)
        panel = QVBoxLayout(controls)
        panel.setContentsMargins(10, 7, 10, 8)
        panel.setSpacing(6)
        panel.setAlignment(Qt.AlignVCenter)
        heading = QLabel("ควบคุมการทำงาน")
        heading.setObjectName("sectionTitle")
        heading.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        panel.addWidget(heading)
        actions = [
            ("ตั้งค่าพื้นที่ตรวจจับ (ROI)", "#783bd2", "white", self.open_setup),
            ("ส่งออก CSV", "#006bc4", "white", lambda: ExportDialog(self).exec()),
            ("รีเซ็ต", "#ca2843", "white", self.e.user_reset),
            ("พักการนับ", "#ffb524", "#382200", self.e.user_pause),
            ("เริ่มนับ", "#008046", "white", self.e.user_start),
            ("Dashboard", "#175777", "white", self.open_overview),
        ]
        for label, background, foreground, callback in actions:
            button = QPushButton(label)
            button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            button.setMinimumHeight(36)
            button.setMaximumHeight(46)
            button.setCursor(Qt.PointingHandCursor)
            button.setStyleSheet(
                f"QPushButton{{background:{background};color:{foreground};border:1px solid transparent;"
                "border-radius:5px;text-align:center;padding:3px 9px;font-size:14px;font-weight:bold}"
                "QPushButton:hover,QPushButton:focus{border-color:#446574}"
                "QPushButton:pressed{border-color:#146745}"
            )
            button.clicked.connect(callback)
            panel.addWidget(button, 1)

        history = QFrame()
        history.setObjectName("history")
        body.addWidget(history, 73)
        history_layout = QVBoxLayout(history)
        history_layout.setContentsMargins(6, 4, 6, 4)
        history_layout.setSpacing(2)
        history_title = QLabel("สรุปเวลารอบ")
        history_title.setObjectName("sectionTitle")
        history_layout.addWidget(history_title)
        tabs = QTabWidget()
        history_layout.addWidget(tabs)
        self.chart = QTableWidget(0, 2)
        self.chart.setHorizontalHeaderLabels(["สถานี", "เวลารอบเฉลี่ย (วินาที)"])
        self.chart.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.chart.verticalHeader().hide()
        self.chart.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.chart.setSelectionMode(QAbstractItemView.NoSelection)
        self.chart.setStyleSheet("QProgressBar{background:#eef2f6;border:0;text-align:center;color:#102033} QProgressBar::chunk{background:#7bcac0;border-radius:3px}")
        graph_page = QWidget()
        graph_layout = QVBoxLayout(graph_page)
        graph_layout.setContentsMargins(2, 2, 2, 2)
        graph_layout.setSpacing(3)
        graph_layout.addWidget(self.chart, 1)
        date_row = QHBoxLayout()
        date_row.addWidget(QLabel("การทำงานของสถานี · วันที่เริ่มกะ"))
        self.activity_date = QDateEdit()
        self.activity_date.setDisplayFormat("dd/MM/yyyy")
        self.activity_date.setCalendarPopup(True)
        shift = (datetime.now(ICT) - timedelta(hours=8)).date()
        self.activity_date.setMaximumDate(QDate(shift.year, shift.month, shift.day))
        self.activity_date.setDate(self.activity_date.maximumDate())
        date_row.addWidget(self.activity_date)
        current_shift = QPushButton("กะปัจจุบัน")
        date_row.addWidget(current_shift)
        date_row.addStretch()
        graph_layout.addLayout(date_row)
        graph_layout.addWidget(QLabel("08:00–08:00 วันถัดไป · เขียว = ทำงาน   ขาว = หยุด   เทา = ไม่มีข้อมูล"))
        self.follow_shift = True
        self.activity_date.dateChanged.connect(self.select_activity_date)
        current_shift.clicked.connect(self.current_activity_shift)
        timeline_scroll, timeline_content = scroll_content(graph_page)
        timeline_layout = QVBoxLayout(timeline_content)
        timeline_layout.setContentsMargins(0, 0, 0, 0)
        self.timeline = StationTimeline()
        timeline_layout.addWidget(self.timeline)
        timeline_layout.addStretch()
        graph_layout.addWidget(timeline_scroll, 1)
        tabs.addTab(graph_page, "กราฟเวลารอบ")

        data_page = QWidget()
        data_layout = QVBoxLayout(data_page)
        data_layout.setContentsMargins(3, 3, 3, 3)
        data_layout.setSpacing(3)
        data_layout.addWidget(QLabel("สรุปปัจจุบัน"))
        self.tv = self.summary_table()
        data_layout.addWidget(self.tv, 1)
        data_layout.addWidget(QLabel("สรุปตามช่วงวันที่และเวลา (เวลาไทย)"))
        controls = QHBoxLayout()
        self.range_start = QDateTimeEdit()
        self.range_end = QDateTimeEdit()
        shift = (datetime.now(ICT) - timedelta(hours=8)).date()
        for label, editor, day in (("ตั้งแต่", self.range_start, shift),
                                   ("ถึง", self.range_end, shift + timedelta(days=1))):
            editor.setCalendarPopup(True)
            editor.setDisplayFormat("dd/MM/yyyy HH:mm:ss")
            editor.setDateTime(QDateTime(QDate(day.year, day.month, day.day), QTime(8, 0)))
            controls.addWidget(QLabel(label))
            controls.addWidget(editor)
        apply_range = QPushButton("แสดงข้อมูล")
        apply_range.clicked.connect(self.load_range)
        controls.addWidget(apply_range)
        controls.addStretch()
        data_layout.addLayout(controls)
        self.range_status = QLabel("เลือกช่วงเวลาแล้วกดแสดงข้อมูล")
        self.range_status.setWordWrap(True)
        data_layout.addWidget(self.range_status)
        self.range_table = self.summary_table()
        data_layout.addWidget(self.range_table, 1)
        self.chart.setShowGrid(False)
        self.chart.setAlternatingRowColors(True)
        tabs.addTab(data_page, "ตารางข้อมูล")
        self.history = CycleHistory()
        tabs.addTab(self.history, "ประวัติเวลารอบ")
        tabs.setCurrentWidget(self.history)
        tabs.currentChanged.connect(lambda: self.history.refresh() if self.history.isVisible() else None)
        self.msg = QLabel("")
        self.msg.setStyleSheet("color:#007668;font-size:14px")
        self.msg.hide()
        panel.addWidget(self.msg)
        self.overview = ProductionOverview(self)
        self.pages.addWidget(self.overview)
        QShortcut(QKeySequence(Qt.Key_Escape), self, activated=self.escape_page)
        self.t_draw = QTimer(self); self.t_draw.timeout.connect(self.draw)
        self.t_draw.start(int(1000 / CFG.get("view_fps", 8)))
        self.t_ref = QTimer(self); self.t_ref.timeout.connect(self.refresh); self.t_ref.start(1000)
        self.refresh()

    def open_overview(self):
        self.pages.setCurrentWidget(self.overview)
        self.overview.refresh()

    def back_to_main(self):
        self.pages.setCurrentWidget(self.main_page)
        self.refresh()

    def escape_page(self):
        if self.pages.currentWidget() == self.overview:
            self.back_to_main()
        else:
            self.close()

    def summary_table(self):
        table = QTableWidget(0, len(self.COLS))
        table.setHorizontalHeaderLabels([label for _, label in self.COLS])
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        table.verticalHeader().hide()
        table.verticalHeader().setDefaultSectionSize(34)
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setSelectionMode(QAbstractItemView.NoSelection)
        table.setShowGrid(False)
        table.setAlternatingRowColors(True)
        table.setMinimumHeight(75)
        return table

    def fill_summary(self, table, rows):
        table.setRowCount(len(rows))
        for row, stats in enumerate(rows):
            bg = QColor("#FCE4D6") if stats["n_stop"] else QColor("white")
            for col, (key, _) in enumerate(self.COLS):
                item = QTableWidgetItem(str(stats[key]))
                item.setTextAlignment(Qt.AlignCenter)
                item.setBackground(bg)
                if col == 0:
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                table.setItem(row, col, item)

    def load_range(self):
        start, end = (editor.dateTime().toPython().replace(tzinfo=ICT)
                      for editor in (self.range_start, self.range_end))
        self.range_table.setRowCount(0)
        if end < start:
            self.range_status.setText("กรุณาเลือกเวลาสิ้นสุดตั้งแต่เวลาเริ่มต้นเป็นต้นไป")
            return
        grouped = {}
        standards = {c["name"]: c.get("std_ct", DEF["std_ct"]) for c in CFG["channels"]}
        skipped = 0
        try:
            first_day, last_day = start.astimezone().date(), end.astimezone().date()
            for day in sorted(available_dates()):
                if not first_day <= day <= last_day:
                    continue
                for row in read_csv(log_path(day)):
                    try:
                        stamp = datetime.strptime(row["date"] + " " + row["red_now"], DFMT + " " + TFMT).astimezone(ICT)
                    except (TypeError, KeyError, ValueError):
                        skipped += 1
                        continue
                    if start <= stamp <= end:
                        name = row["station"]
                        standards.setdefault(name, row["std_ct_s"])
                        grouped.setdefault(name, []).append(row)
            rows = [station_stats(name, standards[name], records) for name, records in grouped.items()]
        except (OSError, ValueError, KeyError, TypeError, csv.Error):
            self.range_status.setText("อ่านข้อมูลช่วงที่เลือกไม่ได้ โปรดตรวจสอบไฟล์บันทึก")
            return
        self.fill_summary(self.range_table, rows)
        result = f"{len(rows)} สถานี" if rows else "ไม่มีข้อมูลในช่วงนี้"
        if skipped:
            result += f" · ข้าม {skipped} รายการที่อ่านเวลาไม่ได้"
        self.range_status.setText(f"{start:%d/%m/%Y %H:%M:%S} – {end:%d/%m/%Y %H:%M:%S} · {result}")

    def select_activity_date(self):
        self.follow_shift = False
        self.refresh()

    def current_activity_shift(self):
        self.follow_shift = True
        self.refresh()

    def show_dashboard(self):
        area = self.screen().availableGeometry()
        self.resize(min(1600, int(area.width() * 0.92)),
                    min(900, int(area.height() * 0.86)))
        self.showNormal()
        frame = self.frameGeometry()
        frame.moveCenter(area.center())
        self.move(frame.topLeft())

    def open_setup(self):
        if self.setup is None:
            RoiSetup(self)
            return
        if self.setup.isMinimized():
            self.setup.showNormal()
        else:
            self.setup.show()
        self.setup.raise_()
        self.setup.activateWindow()

    def draw(self):
        if self.isMinimized(): return
        e = self.e; v = e.view
        if v is None: return
        v = v.copy(); H, W = v.shape[:2]
        for k in (1, 2, 3):
            cv2.line(v, (W * k // 4, 0), (W * k // 4, H), (0, 255, 255), 1)
            cv2.line(v, (0, H * k // 4), (W, H * k // 4), (0, 255, 255), 1)
        now = time.monotonic()
        with e.lock: chs = list(e.chs)
        for c in chs:
            x, y, w, h = c.roi_rect(W, H)
            col = (0, 0, 255) if c.state == "ACTIVE" else (0, 255, 0)
            if not e.counting: col = (128, 128, 128)
            cv2.rectangle(v, (x, y), (x + w, y + h), col, 2)
            el = ""
            if e.counting:
                started = c.last_t
                idle_since = c.quiet_since
                if idle_since is not None:
                    elapsed = max(0, (c.paused_at if c.paused_at is not None else now) - idle_since)
                    label = "STOP" if elapsed >= c.stop_th else "WAIT"
                    el = f" {label} {int(elapsed)}s"
                elif started is not None:
                    el = f" {int(max(0, now - started))}s"
            cv2.putText(v, c.name + el, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        t = e.test
        if self.setup and t:
            x, y, w, h = roi_to_px(t.cell, t.roi, W, H)
            col = (0, 0, 255) if t.m.state == "ACTIVE" else (0, 255, 255)
            cv2.rectangle(v, (x, y), (x + w, y + h), col, 3)
            cv2.putText(v, f"TEST {t.m.act:.1f}", (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        if self.drag and self.drag[0] and self.drag[1]:
            (x0, y0), (x1, y1) = self.drag
            cv2.rectangle(v, (int(x0 * W), int(y0 * H)), (int(x1 * W), int(y1 * H)), (255, 0, 255), 2)
        if e.mouse_moving:
            cv2.putText(v, "MOUSE MOVING", (8, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
        self.video.setPixmap(bgr_to_pixmap(v).scaled(self.video.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))                     # แสดงจาก RAM เท่านั้น

    def _status(self, text, color):
        self.status.setText(text.strip())
        self.status.setStyleSheet(f"background:{color};color:white;font-size:13px;font-weight:bold;padding:3px 9px;border-radius:5px")

    def refresh(self):
        if self.isMinimized(): return
        if self.pages.currentWidget() == self.overview:
            self.overview.refresh()
            return
        e = self.e
        if e.setup:
            self._status("■ ROI SETUP  (หยุดนับจริงชั่วคราว)", C_O)
        elif e.counting:
            self._status(f"กำลังนับ  ·  {datetime.now():%d/%m/%Y %H:%M:%S}", C_G)
        else:
            why = e.auto_reason or "USER"
            hint = {"MOUSE": "เมาส์ขยับที่จอหลัก กด START เพื่อนับต่อ", "GRID": "จอหลักไม่ได้อยู่หน้า 16 ช่อง",
                    "NO SIGNAL": "ไม่มีสัญญาณภาพ", "USER": "หยุดโดยผู้ใช้"}[why]
            self._status(f"พักการนับ  ·  {hint}", C_R)
        if self.history.isVisible():
            self.history.refresh()
        rows = e.summary()
        self.fill_summary(self.tv, rows)
        if self.timeline.isVisible():
            shift = (datetime.now(ICT) - timedelta(hours=8)).date()
            current = QDate(shift.year, shift.month, shift.day)
            self.activity_date.blockSignals(True)
            self.activity_date.setMaximumDate(current)
            if self.follow_shift:
                self.activity_date.setDate(current)
            self.activity_date.blockSignals(False)
            self.timeline.refresh([r["station"] for r in rows], self.activity_date.date().toPython())
        self.chart.setRowCount(max(1, len(rows)))
        if not rows:
            self.chart.removeCellWidget(0, 1)
            self.chart.takeItem(0, 0)
            self.chart.setItem(0, 1, QTableWidgetItem("ยังไม่มีสถานี  ·  เพิ่มสถานีในเมนูตั้งค่าพื้นที่ตรวจจับ"))
        peak = max((row["avg_ct_s"] or 0 for row in rows), default=0)
        for r, s in enumerate(rows):
            self.chart.setItem(r, 0, QTableWidgetItem(str(s["station"])))
            bar = self.chart.cellWidget(r, 1)
            if bar is None:
                bar = QProgressBar()
                bar.setRange(0, 1000)
                self.chart.setCellWidget(r, 1, bar)
            average = s["avg_ct_s"]
            bar.setValue(round(1000 * (average or 0) / peak) if peak else 0)
            bar.setFormat(f"{average:.2f} s" if average != "" else "รอข้อมูล")

    def closeEvent(self, ev):
        if self.setup: self.setup.close()
        super().closeEvent(ev)


if __name__ == "__main__":
    import sys
    qapp = QApplication(sys.argv)
    qapp.setFont(QFont("Noto Sans Thai", 9))
    eng = Engine(); eng.start()
    w = App(eng); w.show_dashboard()
    sys.exit(qapp.exec())
