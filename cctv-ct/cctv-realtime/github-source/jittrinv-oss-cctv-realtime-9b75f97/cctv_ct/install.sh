#!/bin/bash
# ============================================================
#  CCTV Cycle Time v1.4 (PySide6) - installer for Raspberry Pi OS (Bookworm, 64-bit)
#  ใช้:   cd ~/cctv_ct && bash install.sh
#  ตัวเลือก: bash install.sh --autostart     (เปิดโปรแกรมเองตอนบูต)
#            bash install.sh --no-autostart
# ============================================================
set -e
APP_DIR="$(cd "$(dirname "$0")" && pwd)"
DESK="$HOME/Desktop"; APPS="$HOME/.local/share/applications"; AUTO="$HOME/.config/autostart"
echo "== CCTV Cycle Time installer =="
echo "Folder: $APP_DIR"

echo "[1/6] ติดตั้งแพ็กเกจ (ต้องต่ออินเทอร์เน็ต)..."
sudo apt update
sudo apt install -y python3-opencv python3-numpy python3-venv python3-pip v4l-utils \
     fonts-thai-tlwg fonts-noto-core fonts-dejavu-core unzip libxcb-cursor0 libegl1 libxkbcommon-x11-0

echo "[1b/6] ติดตั้ง PySide6..."
PY=python3
if sudo apt install -y python3-pyside6.qtwidgets python3-pyside6.qtgui python3-pyside6.qtcore 2>/dev/null \
   && python3 -c "import PySide6.QtWidgets" 2>/dev/null; then
  echo "  PySide6 จาก apt (Raspberry Pi OS Trixie)"; rm -rf "$APP_DIR/venv"
else
  echo "  apt ไม่มี PySide6 (Bookworm) -> ติดตั้งผ่าน pip ใน venv (ต้องเป็น OS 64-bit)"
  [ "$(uname -m)" = "aarch64" ] || { echo "  ERROR: ต้องใช้ Raspberry Pi OS 64-bit"; exit 1; }
  python3 -m venv --system-site-packages "$APP_DIR/venv"
  "$APP_DIR/venv/bin/pip" install --upgrade pip
  "$APP_DIR/venv/bin/pip" install PySide6-Essentials
  PY="$APP_DIR/venv/bin/python"
fi

echo "[2/6] สิทธิ์กล้อง (กลุ่ม video)..."
sudo usermod -aG video "$USER" || true

echo "[3/6] เตรียมโฟลเดอร์..."
mkdir -p "$APP_DIR/data" "$APP_DIR/export" "$APP_DIR/logs"
chmod +x "$APP_DIR"/*.sh

echo "[4/6] ตรวจ Python..."
"$PY" - <<'PY'
import cv2, numpy, PySide6
print("  OpenCV", cv2.__version__, "| numpy", numpy.__version__, "| PySide6", PySide6.__version__)
PY

echo "[5/6] สร้าง Shortcut บน Desktop และเมนู..."
mkdir -p "$DESK" "$APPS"
mk() {  # name file exec icon terminal
cat > "$APPS/$2.desktop" <<D
[Desktop Entry]
Type=Application
Name=$1
Exec=$3
Icon=$4
Terminal=$5
Categories=Utility;
D
cp "$APPS/$2.desktop" "$DESK/$2.desktop"; chmod +x "$DESK/$2.desktop" "$APPS/$2.desktop"
gio set "$DESK/$2.desktop" metadata::trusted true 2>/dev/null || true
}
mk "CCTV Cycle Time"        cctv_ct_run   "bash $APP_DIR/run.sh"        camera-video          false
mk "CCTV Calibrate"         cctv_ct_cal   "bash $APP_DIR/calibrate.sh"  preferences-system    true
mk "CCTV Check Camera"      cctv_ct_check "bash $APP_DIR/check.sh"      utilities-terminal    true
mk "CCTV Data Folder"       cctv_ct_data  "xdg-open $APP_DIR/export"    folder                false
mk "Internet"               web_internet  "xdg-open https://www.google.com"   web-browser     false
mk "GitHub Copilot (Web)"   web_copilot   "xdg-open https://github.com/copilot" web-browser   false
mk "CCTV Manual"            cctv_ct_man   "xdg-open $APP_DIR/manual.html" help-browser        false
# ให้ดับเบิลคลิก Desktop แล้วรันเลย ไม่ถามทุกครั้ง
LC="$HOME/.config/libfm/libfm.conf"; mkdir -p "$(dirname "$LC")"
if [ -f "$LC" ] && grep -q quick_exec "$LC"; then sed -i 's/quick_exec=.*/quick_exec=1/' "$LC"
elif [ -f "$LC" ]; then sed -i '/^\[config\]/a quick_exec=1' "$LC"
else printf "[config]\nquick_exec=1\n" > "$LC"; fi

echo "[6/6] Autostart..."
AS="$1"
if [ -z "$AS" ]; then read -r -p "  เปิดโปรแกรมอัตโนมัติตอนบูตไหม? [Y/n] " a; [[ "$a" =~ ^[Nn] ]] && AS="--no-autostart" || AS="--autostart"; fi
mkdir -p "$AUTO"
if [ "$AS" = "--autostart" ]; then
cat > "$AUTO/cctv_ct.desktop" <<D
[Desktop Entry]
Type=Application
Name=CCTV Cycle Time
Exec=bash -c "sleep 10; bash $APP_DIR/run.sh"
X-GNOME-Autostart-enabled=true
D
  echo "  autostart: ON"
else rm -f "$AUTO/cctv_ct.desktop"; echo "  autostart: OFF"; fi

echo
echo "== ติดตั้งเสร็จ =="
echo "  - ถ้ายังไม่เคยรีบูตหลังติดตั้ง ให้รีบูต 1 ครั้ง:  sudo reboot"
echo "  - ตรวจกล้อง: ดับเบิลคลิก 'CCTV Check Camera'"
echo "  - ครั้งแรก: 'CCTV Calibrate' (g = grid, c = cursor) -> แล้วเปิด 'CCTV Cycle Time' -> ROI SETUP"
echo "  - (ไม่บังคับ) VS Code + GitHub Copilot:  bash $APP_DIR/install_copilot.sh"
