#!/usr/bin/env bash
# Ejecutar desde la raíz, con el entorno virtual activado. El visor web permanece activo.
set -eu
destino=${1:?Indica un directorio nuevo para la captura}
[[ ! -e "$destino" ]] || { echo "La carpeta ya existe"; exit 1; }
python -m pi5_v5 --help >/dev/null
if systemctl is-active --quiet vio-pi; then
    sudo -v
    trap 'sudo systemctl start vio-pi' EXIT
    sudo systemctl stop vio-pi
fi
python -m pi5_v5 --vivo --inicio reposo --ligero --guardar --limite 1200 --salida "$destino"
