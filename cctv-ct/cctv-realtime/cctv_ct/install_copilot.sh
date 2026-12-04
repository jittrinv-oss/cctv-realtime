#!/bin/bash
# (ไม่บังคับ) ติดตั้ง VS Code + GitHub Copilot สำหรับแก้โค้ดบน Pi
# ต้องมี: อินเทอร์เน็ต, บัญชี GitHub ที่มีสิทธิ์ Copilot, แนะนำ Pi 4 RAM >= 4GB
set -e
APP_DIR="$(cd "$(dirname "$0")" && pwd)"
sudo apt update
sudo apt install -y code
code --install-extension GitHub.copilot-chat --force || true
code --install-extension GitHub.copilot --force || true
code --install-extension ms-python.python --force || true
D="$HOME/Desktop/cctv_ct_code.desktop"
cat > "$D" <<X
[Desktop Entry]
Type=Application
Name=Edit CCTV Code (VS Code + Copilot)
Exec=code $APP_DIR
Icon=com.visualstudio.code
Terminal=false
X
chmod +x "$D"; cp "$D" "$HOME/.local/share/applications/" 2>/dev/null || true
gio set "$D" metadata::trusted true 2>/dev/null || true
echo "เสร็จ: เปิด 'Edit CCTV Code' แล้วกดไอคอน Accounts (มุมซ้ายล่าง) -> Sign in with GitHub เพื่อใช้ Copilot"
