#!/usr/bin/env bash
# Cambia únicamente ExecStart del servicio instalado. No modifica su plantilla.
set -euo pipefail
cd "$(dirname "$0")/.."
destino=/etc/systemd/system/vio-pi.service.d/90-vins-v2.conf
marca='# pi5_visor v2'
case "${1:-}" in
 activar)
   test -f apps/visor_web.py && test -f pi5_visor/__main__.py || exit 1
   test "$(systemctl show -p WorkingDirectory --value vio-pi)" = "$PWD" || { echo "Directorio de servicio distinto del proyecto"; exit 1; }
   py="$PWD/.venv-rpi/bin/python"
   [[ -x "$py" && "$py" =~ ^/[a-zA-Z0-9._/-]+$ ]] || { echo "Comprueba la ruta del entorno .venv-rpi"; exit 1; }
   "$py" -m pi5_visor --help >/dev/null
   if sudo test -e "$destino"; then echo "Ya existe $destino. Comprueba systemctl cat vio-pi"; exit 1; fi
   tmp=$(mktemp)
   trap 'rm -f "$tmp"' EXIT
   printf '%s\n' "$marca" '[Service]' 'ExecStart=' "ExecStart=$py -m pi5_visor --vivo --inicio reposo --ligero --cada 2" > "$tmp"
   sudo install -D -m 0644 "$tmp" "$destino"
   ;;
 restaurar)
   sudo grep -Fxq "$marca" "$destino" || { echo "No se encontró el ajuste de pi5_visor"; exit 1; }
   sudo rm -- "$destino"
   ;;
 *) echo "Usa activar o restaurar"; exit 1;;
esac
sudo systemctl daemon-reload
sudo systemctl start vio-visor-web
sudo systemctl restart vio-pi
systemctl is-enabled vio-pi || true
systemctl show vio-pi -p ExecStart
