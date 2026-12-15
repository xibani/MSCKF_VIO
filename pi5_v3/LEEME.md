# VINS V3 · Raspberry Pi 5

Copia la carpeta pi5_v3 a la raíz de MSCKF_VIO, junto a apps, vio y vins. Conserva pi5_visor para la comparación y para volver a la V2. La V3 no necesita el paquete pi5_arranque. No se modifican los ficheros del proyecto ni los YAML.

## Primera instalación

Cierra con Ctrl+C las instancias manuales de captura y del servidor web. Si ya hay servicios, puedes dejarlos instalados. Ejecuta desde la raíz con tu usuario habitual y el entorno de la Pi. Si está funcionando el servicio de captura y quieres medir sin esa carga, páralo con sudo systemctl stop vio-pi antes de comparar.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q pi5_v3
python -m pi5_v3.comparar --repeticiones 3
python -m pi5_v3.servicio activar
```

El último comando solicita sudo para los cambios de sistema. Mantén la placa inmóvil frente a una escena con textura. Se habilitan vio-visor-web y vio-pi, se inicia el visor y se reinicia la captura. El instalador comprueba el flujo de imágenes y poses en http://127.0.0.1:8000/eventos. Si falla la comprobación, los servicios siguen configurados. La instalación presupone la ruta .venv-rpi/bin/python y los puertos originales del proyecto.

Al encender la Pi en lo sucesivo, deja la placa quieta hasta ver una posición válida. Abre en la tablet la URL de siempre, por ejemplo http://svo-raspi.local:8000. El vídeo muestra VINS V3. El servidor no abre el navegador de la tablet. Nueva prueba requiere de nuevo reposo y crea otro tramo. Si quieres arrancar la V2 conocida con el mismo mecanismo, usa python -m pi5_v3.servicio v2.

## Control

```bash
python -m pi5_v3.servicio estado
systemctl is-enabled vio-pi vio-visor-web
journalctl -u vio-pi -u vio-visor-web -n 50 --no-pager
sudo systemctl stop vio-pi
sudo systemctl start vio-pi
```

Las dos últimas órdenes sirven para parar y reanudar manualmente la captura. Evita abrir la IMU en dos programas a la vez. La V3 usa inicio en reposo, perfil ligero, una imagen de cada dos, vídeo y mapa. La cámara y el sensor seguirán activos aunque cierres la tablet. El servicio crea una carpeta datos/vins_* por ejecución. Vigila el espacio libre. No hay borrado automático de registros. Para una sesión temporal sin mapas, detén vio-pi y ejecuta python -m pi5_v3 --vivo --inicio reposo --ligero --cada 2 --sin-mapa.

## Reversión

El ajuste /etc/systemd/system/vio-pi.service.d/99-pi5-v3.conf tiene prioridad sobre el ajuste anterior de V2. Si faltaban las unidades, la herramienta las crea con el usuario y el directorio actuales. El comando siguiente quita el ajuste de V3, elimina las unidades creadas por este instalador y restablece la habilitación anterior. Deja la captura parada. No elimina los datos.

```bash
python -m pi5_v3.servicio restaurar
```

## Validación y rendimiento

El comparador crea una captura sintética de 10 s en una carpeta temporal con las calibraciones locales. Alterna el orden V2 y V3. Usa los mismos datos, 80 puntos como máximo, dos iteraciones, IMU completa y una imagen de cada dos. Incluye JPEG y mapa, sin transmisión UDP ni dispositivo físico. Informa de los tiempos por imagen aceptada desde el segundo 3, del tiempo de sesión y del RMSE tras alinear la primera pose sin cambiar escala. Rechaza diferencias temporales o desviaciones entre versiones superiores a 1 mm o 0,001 por entrada de la matriz de rotación.

En Linux x86-64, con cuatro repeticiones por versión y semilla del proyecto, se obtuvieron 79 poses y 51 imágenes por repetición. P50 de 36,195 a 27,064 ms, P95 de 43,781 a 34,297 ms. RMSE de 17,207 mm en ambas. Es una comparativa de esta secuencia. La Pi puede dar tiempos diferentes.

Se agrupan triangulaciones por número de observaciones, se descartan valores atípicos por lotes y se reutilizan índices visuales solo dentro de una optimización. Se evalúan los residuos de IMU sin jacobianos en los pasos candidatos. La linealización conserva los jacobianos originales. No se ha tocado la calibración ni el tratamiento de los fallos de I2C.

En estado.csv se añaden imu_ms, klt_ms, estimador_mapa_ms, visor_ms y quieto. El tiempo total incluye más tareas que la suma de esas columnas. El campo edad_ms mide hasta el envío local, sin la red y el navegador. Los tiempos se registran en la Pi durante el uso normal. El resumen final se escribe al detener el proceso de forma ordenada.

Se probó el visor HTTP/UDP original en local. Se validaron las unidades con systemd-analyze verify usando un directorio de prueba y la lógica de activación/restauración con un gestor simulado. No se ha probado un arranque físico de tu Pi.
