#!/bin/bash
# บันทึก grid_ref.png (กด g) และ cursor.png (กด c), ออก q
APP_DIR="$(cd "$(dirname "$0")" && pwd)"; cd "$APP_DIR"
pkill -f "python3 .*cctv_ct.py" 2>/dev/null && { echo "ปิดโปรแกรมหลักก่อน (ใช้กล้องพร้อมกันไม่ได้)"; sleep 2; }
echo "g = บันทึกหน้า 16 ช่อง (ไม่มีเมาส์/เมนู) | c = ลากกรอบลูกศรเมาส์ แล้วกด Enter | q = ออก"
python3 calibrate.py
ls -l grid_ref.png cursor.png 2>/dev/null
read -r -p "กด Enter เพื่อปิด"
