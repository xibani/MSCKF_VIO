# VINS V2 en el visor web de la Pi

El paquete añade pi5_visor junto a apps, vio y vins en la raíz de MSCKF_VIO. Incluye la V2 y utiliza apps.visor_web sin sustituir sus ficheros. No hace falta copiar nada a la tablet. Usa el entorno habitual. Solo un proceso debe leer la cámara y la IMU.

## Prueba manual

Desde la raíz, después de extraer el ZIP, comprueba los servicios y los tests.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q pi5_visor
systemctl status vio-pi vio-visor-web --no-pager
```

Si tienes los servicios del proyecto, detén el estimador anterior y deja el visor encendido.

```bash
sudo systemctl stop vio-pi
sudo systemctl start vio-visor-web
```

Si no tienes los servicios instalados, cierra el antiguo proceso de captura y ejecuta python -m apps.visor_web en otra terminal desde la raíz. No arranques un segundo visor si ya está en ejecución. En la terminal principal:

```bash
python -m pi5_visor --vivo --inicio reposo --ligero --cada 2
```

Abre la dirección habitual, por ejemplo http://svo-raspi.local:8000 o la IP de la Pi en el puerto 8000. Usa tu red de confianza. Mantén el conjunto apoyado hasta que aparezca posición. El vídeo indica VINS V2, tramo, errores I2C acumulados, XYZ, pistas, tiempo de cálculo y edad al comenzar a dibujar. La gráfica de trayectoria, la orientación y el panel de cierre son los existentes. La cifra de cierre mide distancia al origen dividida por recorrido estimado. No indica que se haya aplicado el cierre visual offline.

Pulsa dos veces Nueva prueba. El visor vacía la trayectoria y envía la orden al estimador. Deja la placa quieta unos segundos para que arranque el siguiente tramo. Comprueba en consola el reinicio y la creación de tramo_001 cuando haya poses válidas. El número de tramo cambia también ante pérdida de seguimiento o corte de IMU. El total de reinicios incluye los manuales y estados.boton permite contarlos aparte.

Ctrl+C cierra la sesión. Si antes estaba funcionando vio-pi y deseas volver al programa anterior, ejecuta sudo systemctl start vio-pi después de parar la prueba manual. Si usas un servicio para la captura, páralo antes de lanzar cualquier otro módulo que abra la IMU, incluso los diagnósticos antiguos que no conocen pi5_visor.

## Activación persistente opcional

Solo para el servicio vio-pi ya instalado con el mismo WorkingDirectory y entorno .venv-rpi. Detén el proceso manual con Ctrl+C. Inspecciona primero systemctl cat vio-pi. Desde la raíz:

```bash
bash pi5_visor/servicio.sh activar
journalctl -u vio-pi -f
```

Se añade únicamente /etc/systemd/system/vio-pi.service.d/90-vins-v2.conf para reemplazar ExecStart y se reinicia vio-pi. Se conserva el estado de habilitación del servicio. Si está deshabilitado y quieres inicio automático, ejecuta sudo systemctl enable vio-pi. Si antes estaba deshabilitado, revierte ese cambio por separado con sudo systemctl disable vio-pi. Para retirar el ajuste y reiniciar el programa anterior:

```bash
bash pi5_visor/servicio.sh restaurar
```

El script se ha comprobado con bash -n. La instalación systemd requiere comprobación física en tu Pi. Con el perfil persistente mantén la placa inmóvil al inicio. El programa crea carpetas bajo datos y sigue escribiendo durante toda la sesión. Vigila el espacio libre. No hay rotación de archivos. Para ahorrar disco puedes utilizar --sin-mapa en ejecución manual.

## Protocolo y validación

El proceso envía poses válidas a localhost por UDP 5005 y JPEG con pistas por UDP 5006, hasta unas 5 imágenes/s. Recibe reiniciar en localhost UDP 5007. Se leen los puertos de los YAML. Al arrancar o cambiar automáticamente de marco local, una marca de orientación sin posición con tiempo cero activa la limpieza por retroceso del reloj del servidor original. Puede verse momentáneamente la orientación identidad. El reinicio manual usa el borrado nativo del servidor. El servidor no confirma al navegador que el estimador haya recibido la orden. Comprueba el número de tramo. El mapa se guarda en disco y no se transmite al visor de mapas del PC.

El resumen incluye visor, con envíos y fallos locales. UDP no garantiza recepción. Si no aparece vídeo, revisa el servicio del visor y que los puertos coincidan. Comprueba la edad de las imágenes con el conjunto en movimiento. Para medir carga sin JPEG, repite el comando añadiendo --sin-video. Con --grabacion el envío es opcional, añade --visor para ver una captura EuRoC en el visor local. La reproducción funciona a la velocidad del procesador. Los CSV de resultados por sí solos no contienen vídeo.

Validación local de 38 pruebas en Linux x86-64, incluidos el receptor original, /eventos, /foto, /reiniciar y la separación de tramos. La latencia final se mide en la Raspberry. El campo edad_ms del CSV incluye el envío local y excluye la entrega al navegador.
