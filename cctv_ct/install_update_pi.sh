#!/bin/bash
# ติดตั้งอัปเดต ระบบตรวจมาร์คกระจก v8 บน Raspberry Pi
# ใช้: วางไฟล์นี้ + โฟลเดอร์ update_v8 ในโฟลเดอร์โปรแกรมเดิม แล้วรัน  bash install_update_pi.sh
set -e
cd "$(dirname "$0")"
[ -f update_v8/master_prep.py ] || { echo "[X] ไม่พบโฟลเดอร์ update_v8"; exit 1; }
TS=$(date +%Y%m%d_%H%M%S); BK="backup_before_v8_$TS"; mkdir -p "$BK"
for f in update_v8/*.py; do n=$(basename "$f"); [ -f "$n" ] && cp -p "$n" "$BK/"; done
for f in settings.json plus_settings.json sharp_config.json; do [ -f "$f" ] && cp -p "$f" "$BK/"; done
echo "[1/4] สำรองไฟล์เดิมไว้ที่ $BK"
cp -f update_v8/*.py .
echo "[2/4] คัดลอกไฟล์ใหม่แล้ว"
echo "[3/4] ติดตั้งไลบรารี (ต้องใช้อินเทอร์เน็ต / รหัส sudo)"
sudo apt-get update -y || true
sudo apt-get install -y python3-opencv python3-numpy python3-tk fonts-thai-tlwg fonts-noto-core || true
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
$PY -c "import fitz" 2>/dev/null || $PY -m pip install pymupdf 2>/dev/null || \
  $PY -m pip install --break-system-packages pymupdf || true
echo "[4/4] ตรวจระบบ ..."
if $PY selftest_update.py; then
  echo "[OK] อัปเดตเสร็จ — เปิดโปรแกรม:  bash run_mark_inspect.sh"
else
  echo "[!] มีรายการไม่ผ่าน — คืนค่าเดิม: cp $BK/*.py ."
fi
