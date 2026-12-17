#!/usr/bin/env bash
# Copia los diagnósticos sin sobrescribir y compara cada copia antes de desmontar.
set -euo pipefail
(( $# > 0 )) || { echo "Indica los ZIP que quieres copiar"; exit 1; }
destino=$(findmnt -nro TARGET -S LABEL=ESD-USB)
dev=$(findmnt -nro SOURCE -S LABEL=ESD-USB)
[[ -n "$destino" && "$destino" != / && "$destino" != *$'\n'* && -d "$destino" && -b "$dev" ]]
for archivo in "$@"; do
    [[ -f "$archivo" && "$archivo" == *.zip ]]
    copia="$destino/$(basename -- "$archivo")"
    if [[ ! -e "$copia" ]]; then
        cp -vn -- "$archivo" "$copia"
    fi
    sync
    cmp -- "$archivo" "$copia"
    echo "Verificado $copia"
done
udisksctl unmount -b "$dev"
udisksctl power-off -b "$dev"
