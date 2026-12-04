#!/bin/bash
# เปิดโปรแกรมหลัก  (กด Esc ที่หน้าจอเพื่อออก)
APP_DIR="$(cd "$(dirname "$0")" && pwd)"; cd "$APP_DIR"; mkdir -p logs
if pgrep -f "cctv_ct.py" >/dev/null; then echo "โปรแกรมเปิดอยู่แล้ว"; exit 0; fi
for i in $(seq 1 15); do ls /dev/video* >/dev/null 2>&1 && break; sleep 1; done
ls /dev/video* >/dev/null 2>&1 || echo "$(date) WARN: ไม่พบ /dev/video* (Capture card ยังไม่เสียบ?)" >> logs/run.log
echo "$(date) START" >> logs/run.log
PY=python3; [ -x venv/bin/python ] && PY=venv/bin/python
exec "$PY" cctv_ct.py >> logs/run.log 2>&1
