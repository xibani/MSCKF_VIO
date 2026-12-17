# V5 RC2 · Etapa 44.2 · Ejecución manual

Candidata para el proyecto MSCKF_VIO de la Raspberry Pi 5. Se aplica sobre la V5 de `696643d` o `ce19420`. Mantiene las dependencias de V3 y V4. No activa servicios ni borra las versiones anteriores. El ZIP es una actualización, no un proyecto independiente.

## Instalar sobre la copia local

Deja el ZIP en la raíz del proyecto. Ejecuta cada comando por separado. La segunda orden guarda una copia de la carpeta V5 en tu directorio personal con la fecha y hora. La tercera sobrescribe los archivos de V5 que figuran en el ZIP. Si tienes modificaciones propias revisa primero las diferencias.

```bash
vio
```

```bash
cp -a pi5_v5 "$HOME/pi5_v5_antes_rc2_$(date +%Y%m%d_%H%M%S)"
```

```bash
python -m zipfile -e VINS_Pi5_V5_RC2_manual.zip .
```

Se actualizan `__main__.py`, `validar.py` y este documento. Se añaden `vivo.py` y `test_manual.py`. El resto de módulos, la calibración piloto y el código C++ permanecen en su sitio. Los dos lanzadores antiguos pueden seguir en disco. La aplicación no los importa ni los ejecuta.

## 1. Comprobación local sin sensores

```bash
python -m pytest -q pi5_v5/test_v5.py pi5_v5/test_manual.py
```

Las pruebas usan datos simulados, un proceso IMU de prueba y puertos locales efímeros. No lanzan una sesión real. El test heredado de reversión sustituye las operaciones de administración por dobles de prueba. No hace falta parar el servicio para este paso.

## 2. Reproducción de las dos capturas existentes

Las rutas siguientes proceden del manual de RC1. Si cambiaste de carpeta, usa las rutas que contienen `entrada.ab43` y `cero437_acf04b3928/`. Cada sesión debe incluir su resumen y las trayectorias por tramo. Los ZIP de diagnóstico no sustituyen al archivo de entrada.

```bash
python -m pi5_v5.validar --cero437 datos/ab43_20261217_104021 datos/p08_20261217_123831
```

Cada comparación utiliza una carpeta temporal. Espera una confirmación de trayectoria idéntica por sesión. Exige 1200 imágenes, mismos estados, poses, desfase temporal y CSV idénticos por tramo. Ante una diferencia conserva los originales. No hace falta repetir los movimientos. La reproducción usa CPU, por lo que conviene hacerla fuera de una sesión que quieras medir.

## 3. Primera sesión en reposo

Solo después de la regresión offline, deja el conjunto quieto frente a una escena con textura. Si ya activaste el entorno, no hace falta volver a ejecutar `vio`. Mantén el visor habitual en el puerto 8000. Deja activo `vio-visor-web` y detén únicamente el estimador automático si está en marcha.

```bash
sudo systemctl stop vio-pi
```

Espera a que termine el comando. La comprobación siguiente es opcional. Para continuar, el estado del motor debe ser `inactive`. Es normal que esta consulta devuelva un código de salida distinto de cero cuando está inactivo.

```bash
systemctl is-active vio-pi
```

```bash
python -m pi5_v5 --vivo --inicio reposo --ligero --sin-mapa --salida datos/prueba_v5_manual
```

Usa un nombre nuevo si la carpeta ya existe. Al omitir `--salida`, V5 crea un nombre con fecha y hora. No pases `--cada 2`. V5 selecciona una imagen de cada dos en vivo y conserva todas las muestras IMU recibidas. El modo ligero usa 80 puntos y dos iteraciones. No se guarda la entrada original. `--sin-mapa` evita además escribir paquetes con JPEG de keyframes. El vídeo del visor sigue activo.

Espera a ver la exposición fija, el arranque y estados `ok`. Observa unos 30 s sin tocar «Nueva prueba». El primer estado puede ser degradado mientras se forman las pistas. Busca un PID constante, tramo 000, poses regulares y ausencia de crecimiento sostenido de la edad. Pulsa **Ctrl+C una vez** y espera a recuperar el prompt. La sesión debe mostrar los contadores y el motivo del cierre.

Si el motor estaba activo antes y se ha confirmado el cierre, restáuralo manualmente.

```bash
sudo systemctl start vio-pi
```

Esto inicia la versión ya configurada en el equipo. Si el programa indica que no ha podido confirmar el cierre, evita arrancar otro lector simultáneamente. Conserva la salida y el error. El programa no fuerza cierres, no relanza la adquisición y no cambia la configuración de arranque.

## 4. Interpretar el resultado

| Evidencia | Interpretación |
| --- | --- |
| `ejecucion.json` | PID, motivo de fin, error si lo hubo, calibración, opciones, pérdidas de cola y errores I2C. |
| `resumen.json` | Imágenes sincronizadas, poses, estados, arranques y edad. Si falta la clave `reinicios`, su recuento es cero. |
| `estado.csv` | Estado y número de tramo por imagen. Busca el motivo inmediatamente anterior al cambio de tramo. |
| `huecos.csv` | Intervalos IMU superiores a 7,5 ms antes de interpolar. El corte del estimador requiere más de 30 ms. |
| `tramo_000/vio_trayectoria.csv` | Poses válidas del primer origen local. Cada nuevo origen con poses válidas crea otra carpeta. |

En reposo se espera un único tramo, sin pérdidas de cola ni reinicios. Los errores I2C se conservan como aviso al estimar. Una pérdida de cola sigue dando fallo y una comprobación explícita de sensores sigue siendo estricta. Revisa los intervalos reales antes de aceptar la sesión. «SIN DATOS» en la web solo indica que falta un paquete reciente en el canal de poses.

## 5. Siguientes pasos manuales, cuando el reposo sea estable

Usa el mismo procedimiento de parada y restauración en cada sesión. Cambia una variable cada vez. Para movimiento, conserva el perfil sin grabación.

```bash
python -m pi5_v5 --vivo --inicio reposo --ligero --sin-mapa --salida datos/v5_movimiento
```

Para aislar el coste de grabación, repite el perfil con un límite corto de 300 imágenes sincronizadas, aproximadamente 30 s a 10 Hz. Espera al límite. El cierre anticipado deja un archivo parcial.

```bash
python -m pi5_v5 --vivo --inicio reposo --ligero --sin-mapa --guardar --limite 300 --salida datos/v5_grabacion
```

La reproducción se comprueba por separado, sin visor y sin sensores.

```bash
python -m pi5_v5.validar datos/v5_grabacion
```

Para extraer solo los diagnósticos tras cerrar la sesión, sin imágenes ni mapa, existe la orden siguiente. No sobrescribe un ZIP ya existente.

```bash
python -m pi5_v5.exportar datos/v5_grabacion
```

Una entrada `entrada.ab43.parcial` queda reservada para revisión. No la renombres como completa. El nombre definitivo indica que se alcanzó el límite sin interrupción ni pérdidas de cola y se cerró la captura. La calidad de la estimación requiere comprobar los estados y la reproducción. El formato AB43 no registra el botón de reinicio. Evita usarlo en una captura de referencia.

Una vez comprobado el visor, quedarán P09 independiente y el movimiento libre. No cambies la configuración de arranque para estas pruebas.

## Volver atrás

V4 sigue disponible con su comando original, dejando el motor automático detenido durante la sesión. Para recuperar la carpeta V5 previa, con V5 detenida aparta la carpeta candidata y copia de vuelta la copia de seguridad que creaste al instalar. No superpongas las dos versiones al restaurar.

**Commit sugerido** — Etapa 44.2 — Recupera la ejecución manual de V5, limita las esperas de cámara y verifica el cierre de la IMU, el visor y las grabaciones AB43.
