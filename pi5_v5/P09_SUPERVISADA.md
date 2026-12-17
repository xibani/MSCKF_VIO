# Etapa 44.2 · Lanzador supervisado de P09

Descomprime el ZIP en la raíz de MSCKF_VIO junto a la V5 RC1 existente. Solo se añaden tres archivos. No cambia el servicio instalado ni el algoritmo.

```bash
python -m pytest -q pi5_v5/test_p09_segura.py
export P09="datos/p09_$(date +%Y%m%d_%H%M%S)"
echo "$P09"
python -m pi5_v5.p09_segura "$P09"
```

Usa una terminal que mantengas abierta. El lanzador recuerda si vio-pi estaba activo, lo detiene durante P09 y solicita restaurarlo al salir. No toca vio-visor-web. No ejecutes p09.sh a la vez. Si el primer intento se bloquea antes de registrar un fotograma, conserva la carpeta con sufijo _sin_inicio y permite un único reintento. Los tiempos se miden por progreso del archivo, por lo que un disco bloqueado también puede disparar el límite. El cierre forzado puede dejar archivos parciales. Ningún programa garantiza recuperación ante corte eléctrico, SIGKILL del supervisor, bloqueo del kernel o fallo de sudo.

Mantén el montaje en A. Al aparecer las primeras poses ok espera 10 s. Haz cuatro ciclos rápidos, lentos, lentos y rápidos. Cada trayecto rápido dura 1,5 s y cada lento 4 s. Espera 6 s en cada extremo. Deja terminar las 1200 imágenes. Para cancelar pulsa Ctrl+C una vez y espera. Si aparece un aviso I2C y el lanzador indica captura completa, conserva los registros y revisa los contadores.

```bash
systemctl is-active vio-pi vio-visor-web
python -m pi5_v5.exportar "$P09"
python -m pi5_v5.validar "$P09"
```

Exporta y valida solo si la sesión está completa. Si vio-pi estaba activo y no se recupera, ejecuta sudo systemctl start vio-pi y revisa el vídeo en la tablet. Si se repite el timeout, conserva la salida de terminal y los registros del kernel.
