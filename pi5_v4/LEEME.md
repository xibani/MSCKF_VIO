# Etapa 41 · VINS V4 para Raspberry Pi 5

Complemento para MSCKF_VIO con pi5_v3 instalado (referencia 60e539a). Mantén pi5_v3 en el repositorio. La V4 reutiliza su sesión, geometría, captura y configuración de servicios. El ZIP añade únicamente pi5_v4. No reemplaza ficheros de V3 ni cambia calibraciones.

## Puesta en marcha

Descomprime junto a pi5_v3 en la raíz y ejecuta con el usuario del servicio y el entorno .venv-rpi. Hace falta g++ con C++17. Si no está instalado, usa sudo apt install g++. El núcleo se compila localmente sin Eigen, CMake ni pybind11. El binario se guarda en ~/.cache/pi5_v4 y se recompila al cambiar el código fuente o las opciones. No se suben binarios a Git.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pi5_v4.nativo
python -m pytest -q pi5_v4
```

Para comparar en condiciones similares, detén la captura mientras dura la prueba. El siguiente bloque restaura la V3 al salir, incluso si falla la comparación. Ejecuta este bloque con la V3 activa antes de instalar V4.

```bash
(
  set -e
  sudo systemctl stop vio-pi
  trap 'sudo systemctl start vio-pi' EXIT
  python -m pi5_v4.comparar --repeticiones 3 --cada 2
  python -m pi5_v4.comparar --repeticiones 3 --cada 1
)
```

Con --cada 2 se procesan las imágenes alternas (10 Hz con la cámara actual). Con --cada 1 se evalúan las 20 imágenes por segundo de la secuencia. En ambos casos se conservan todas las muestras de IMU. El comparador comprueba que las poses se emitan en los mismos instantes y detecta diferencias superiores a 1 mm o a 0,001 por entrada de rotación respecto a V3 para el mismo perfil. Si falla, conserva V3 y comunica el error.

Para activar el mismo perfil de 10 Hz con visor y mantener el arranque automático, deja la Pi inmóvil, mirando a una escena con textura, y ejecuta:

```bash
python -m pi5_v4.servicio activar
python -m pi5_v4.servicio estado
```

Usa la URL habitual de la tablet. El vídeo indica VINS V4 y se conserva Nueva prueba. El instalador comprueba el directorio, compila antes de cambiar el servicio y añade /etc/systemd/system/vio-pi.service.d/99-vins-v4.conf. Mantiene la habilitación y el ajuste anterior de V3. Si no consigue confirmar posición y vídeo tras instalarlo, intenta recuperar V3. El servidor de la tablet no se sustituye. Para desactivar V4 usa el comando siguiente antes de quitar pi5_v4 o cambiar los ajustes de V3.

```bash
python -m pi5_v4.servicio v3
```

## Medición real

Después de unos 60 segundos de prueba con movimiento y reposo, sin detener la captura, ejecuta:

```bash
python -m pi5_v4.medir
```

Lee el estado.csv de la sesión V4 más reciente. También acepta una carpeta explícita. Los tiempos de visor en vivo miden el envío de pose y la preparación del trabajo de vídeo. La compresión y el transporte de la imagen a la tablet quedan fuera de ese tiempo. El grupo sin ZUPT de reposo puede incluir giros, arranque y pequeñas vibraciones. El tiempo total y la edad deben interpretarse juntos. Una edad que crece continuamente indica retraso acumulado. Los contadores finales de vídeo se guardan en resumen.json al parar limpiamente. El mapa y los CSV crecen durante el servicio. Vigila el espacio libre. No hay limpieza automática.

Prueba opcional de 20 Hz sin cambiar el arranque. Hazla solo si el benchmark en la Pi deja margen respecto a 50 ms por imagen. Con el visor abierto y la V4 ya activada:

```bash
(
  set -e
  sudo systemctl stop vio-pi
  trap 'sudo systemctl start vio-pi' EXIT
  python -m pi5_v4 --vivo --inicio reposo --ligero --cada 1 --limite 1200 --salida datos/v4_20hz_01
)
python -m pi5_v4.medir datos/v4_20hz_01
```

Utiliza otra carpeta en cada repetición. Si aparecen errores I2C, se conserva el diagnóstico de V3. No abras otra aplicación que lea la IMU a la vez.

## Cambios técnicos y verificación

- nucleo.cpp implementa el paso de preintegración de punto medio, los jacobianos de sesgo, la propagación de covarianza y la acumulación por bloques de factores visuales en doble precisión.
- nativo.py usa ctypes, valida las dimensiones y conserva los campos del estimador. motor.py integra el prior de marginalización blanqueado y reutiliza información inercial solo si la covarianza permanece idéntica.
- enlace.py transmite las poses desde el filtro y separa el dibujo y JPEG en un hilo con una sola imagen pendiente. Si el vídeo se retrasa, una imagen nueva sustituye la pendiente. Esta política no descarta muestras del estimador. El cierre de bucles y la evaluación offline de V3 siguen siendo compatibles.
- El comparador alterna el orden de las versiones. Genera 10 s sintéticos, calcula P50 y P95 tras los primeros 3 s y alinea la primera pose sin reescalar. Incluye JPEG síncrono para comparar la misma carga y sustituye el envío UDP por una función local. No mide la latencia de la red, el hardware de captura ni el efecto del hilo de vídeo en vivo.

Resultados locales x86-64, con el mismo número de poses en cada comparación:

| Perfil | Repeticiones | P50 V3 / V4 (ms) | P95 V3 / V4 (ms) | RMSE V3 / V4 (mm) |
|---|---:|---:|---:|---:|
| 10 Hz | 3 | 28,80 / 18,96 | 44,02 / 26,50 | 17,2071 / 17,2071 |
| 20 Hz | 2 | 26,48 / 18,87 | 34,09 / 24,36 | 19,8076 / 19,8076 |

La diferencia máxima de posición entre versiones fue inferior a 0,001 mm en ambas comparaciones. La distinta frecuencia cambia el resultado de la estimación. La prueba de 20 Hz no implica precisión superior. El servicio se verificó con unidades de prueba y llamadas simuladas. El arranque físico de V4 y el rendimiento ARM quedan por medir.

## Mensaje de commit sugerido

Etapa 41: optimiza la preintegración IMU y los factores visuales en C++ y desacopla el vídeo del estimador VINS
