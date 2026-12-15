# VINS monocular en Raspberry Pi 5 · Guía de pruebas

Complemento en Python para xibani/MSCKF_VIO, main revisada en 7478bed51347ed2a5960e9f5d492cce181c53dea. Se apoya en el VINS propio de las etapas 33–37. El objetivo es obtener poses métricas de la IMU en un marco local y probar la corrección de deriva al volver a un lugar. El estimador y los sensores siguen siendo los de tu proyecto.

## 1. Copia y prueba sin hardware

En la Pi, con el entorno del proyecto activo, sitúate en la raíz que contiene las carpetas apps, captura, config, vio, vins y tests. Si prefieres conservar tu árbol de trabajo limpio, usa una copia local del proyecto. El ZIP contiene una sola carpeta nueva. Si ya existe pi5_vins, evita mezclar versiones.

```bash
unzip -n ~/VINS_Pi5.zip
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m herramientas.info_entorno
python -m pytest -q pi5_vins
python -m pi5_vins.test_lote
```

Ajusta únicamente la ruta del ZIP si lo has copiado en otro sitio. El paquete utiliza NumPy, SciPy, OpenCV, PyYAML y las dependencias del repositorio. Los tests necesitan pytest, matplotlib y los módulos originales de tests. En vivo hacen falta Picamera2 y smbus2 del entorno de la Pi. No se descargan modelos. Si falla la importación de tests.test_vins_optimizador, comprueba desde la raíz qué resuelve `python -c "import tests; print(tests.__path__)"`. Algunos entornos instalan un paquete externo llamado tests.

Los tests escriben simulaciones en directorios temporales. Para ejecutar además la selección original de VINS y comparación usada como referencia:

```bash
python -m pytest -q tests/test_vins_*.py tests/test_comparar_estimadores.py
```

## 2. Comprueba el montaje

Revisa que sea el mismo conjunto que calibraste. La configuración que leí selecciona OV5647 a 640 × 480, 20 imágenes/s y MPU-6050 a 200 Hz, ±500 °/s, ±4 g. El modelo pinhole por sí solo no identifica sensor, lente ni modo de lectura. El código utiliza la interfaz de captura de Picamera2 del proyecto. Otra cámara o una cámara USB pueden requerir cambios de captura y calibración.

- `config/camara_intrinsecos.yaml` contiene fx = 621,18, fy = 620,84 y distorsión de cinco coeficientes. El comentario inicial habla de valores provisionales, pero los datos incluyen un ajuste de 28 imágenes y RMS 0,4544 px. Comprueba que corresponden al objetivo, enfoque y resolución actuales.
- `config/camara_imu.yaml` indica t_imu = t_sensor + 11,372641 ms, con valores individuales de 2,215, 11,531 y 11,373 ms. El brazo de palanca [24, 0, 35] mm se midió con regla. Si cambió el soporte, repite la calibración extrínseca y temporal. No sumes el desfase a mano.
- Usa la calibración y el ruido de tu MPU en imu_calibracion.yaml e imu_ruido.yaml. Si cambiaste de placa IMU, repite las mediciones. La autocomprobación detecta fallos gruesos, pero no valida ejes, extrínseca ni desfase fino.

Sin otros lectores de la IMU o cámara, deja la placa sobre una mesa mirando a una escena iluminada, fija y con textura. Mantén el conjunto quieto hasta que termine.

```bash
python -m pi5_vins --vivo --comprobar
```

Se esperan 120 imágenes. El diagnóstico comprueba frecuencias medias dentro del 10 %, marcas ordenadas, huecos máximos por debajo de 30 ms en IMU y 250 ms en cámara, solape superior al 80 %, gravedad a menos de 0,6 m/s² de 9,81, desviación del giro por eje inferior a 0,5 °/s y mediana de al menos 30 esquinas. Las pérdidas de cola y errores I²C deben quedar a cero. Si falla, revisa primero la métrica que salió de rango. El arranque de cámara puede incluir muestras inerciales previas.

## 3. Primera trayectoria

```bash
python -m pi5_vins --vivo --inicio reposo --ligero --cada 2 --salida datos/mesa_01
```

Deja la Pi inmóvil unos segundos hasta ver «ok». Espera dos segundos más, trasládala suavemente, frena y vuelve al origen. Termina con Ctrl+C. La salida debe ser una carpeta nueva. Si se pierde el seguimiento en modo reposo, vuelve a dejar la placa quieta. Este modo funciona mejor si puedes arrancar sobre una mesa.

Para iniciar en movimiento:

```bash
python -m pi5_vins --vivo --inicio visual_inercial --ligero --cada 2 --salida datos/movimiento_01
```

Empieza con un segundo de reposo y haz traslaciones laterales suaves con cambios de velocidad, manteniendo objetos cercanos y lejanos a la vista. Los giros sin traslación apenas generan paralaje. Si aparece «escala sin determinar», prueba con más variación de velocidad y buena iluminación. El primer ajuste puede tardar segundos. El CSV empieza cuando se acepta la inicialización y hay seguimiento.

## 4. Medir precisión y carga

- **Recta**. Con arranque en reposo, marca dos puntos separados exactamente 2 m. Espera al primer «ok» antes de moverte. Detente sobre la segunda marca con la misma orientación de la placa. Termina allí. Ejecuta `python -m pi5_vins.evaluar datos/recta_01/tramo_000 --recta 2` cambiando la ruta por la sesión de la recta. El error compara posiciones de los extremos, sin ajustar la escala.
- **Lazo**. En otra sesión vuelve a la posición y orientación iniciales después de un recorrido con suficiente textura y desplazamiento. Compara los resultados antes y después del cierre con los comandos siguientes. Para medir deriva bruta usa la trayectoria original.
- **Pérdida**. Tapa la cámara durante al menos cinco imágenes procesadas. Debe quedar registrado el fallo y abrirse un tramo nuevo al recuperar el seguimiento. Cada tramo tiene su propio origen. Nunca sumes sus distancias como si hubiera continuidad.

```bash
python -m pi5_vins.evaluar datos/mesa_01/tramo_000 --lazo
python -m pi5_vins.cierre datos/mesa_01/tramo_000
python -m pi5_vins.evaluar datos/mesa_01/tramo_000 --lazo
```

El cierre usa el mapa disperso, candidatos cercanos del proyecto, flujo óptico de ida y vuelta, PnP con RANSAC en ambas direcciones y el grafo de vio/grafo.py. Requiere al menos 12 keyframes con los ajustes actuales, 12 inliers por sentido y acuerdo geométrico. Si no encuentra coincidencias conserva el original. Si las acepta escribe vio_corregida.csv aparte, sin sobrescribir. Es local y offline. Puede fallar con grandes cambios de vista, escenas repetitivas o deriva superior al radio de búsqueda. Límite de 600 nodos por la memoria del grafo denso. No relocaliza entre tramos ni reconstruye el mapa corregido.

## 5. Diagnóstico y repetición

```bash
python -m pi5_vins --grabacion datos/MI_GRABACION --ligero --cada 2 --salida datos/replay_01
python -m pi5_vins --grabacion datos/MI_GRABACION --ligero --cada 2 --original --salida datos/replay_02
```

Sustituye MI_GRABACION por una captura del proyecto en formato EuRoC con mav0. Usa la calibración de esa captura. Para simulaciones del proyecto añade `--sin-calibracion-acc` porque la corrección física de la MPU no corresponde a esos datos. El modo en vivo guarda resultados, no las muestras crudas. Para repetir exactamente una prueba utiliza primero el grabador del repositorio.

| Fichero | Qué revisar |
|---|---|
| estado.csv | Tiempo de cámara y tiempo corregido en ns, motivo de arranque, seguimiento, puntos de ventana, coste, iteraciones, duración y edad de la imagen al terminar |
| resumen.json | Poses, reinicios, percentiles de cálculo y edad de las últimas 2000 poses aceptadas |
| ejecucion.json | Opciones, configuración del estimador, calibración de cámara y contadores de captura al finalizar normalmente |
| tramo_NNN/vio_trayectoria.csv | Tiempo, posición en metros y R_w_i en orden de filas. Compatible con vio.pipeline.leer_poses |
| tramo_NNN/mapa.paquetes | Puntos y keyframes para la fase de cierre, salvo con --sin-mapa |

A 20 Hz hay 50 ms por imagen. Con `--cada 2` son 100 ms y se mantienen las muestras de IMU. El perfil ligero limita a 80 puntos y dos iteraciones por imagen tras inicializar. Comprueba si la edad de las imágenes vuelve a bajar después del arranque. Si crece de forma sostenida, prueba `--sin-mapa`, luego `--cada 3` y compara la misma secuencia offline. La cola de captura admite 240 imágenes y aborta al llenarse. El percentil de cálculo excluye espera de sensores, sincronización y escritura del registro de diagnóstico. La edad incluye captura y cola.

El módulo sesion.py corta ante huecos de IMU superiores a 30 ms, huecos entre imágenes procesadas superiores a 500 ms, estados inválidos, velocidad superior a 8 m/s o cinco imágenes con menos de ocho pistas seguidas. Son valores de partida para movimiento a mano. «ok» indica que superó esos controles, sin garantía de precisión métrica. Con pocas pistas se omite la pose. La memoria de grises se limita a la ventana y el historial de cada pista KLT a 64 entradas. Se conserva la preintegración y la marginalización originales.

El programa no enciende el visor UDP. Para volver al flujo original basta con ejecutar apps.pi_vio como antes. El cierre y los reinicios son funciones de este complemento. No hay calibración en línea, modelado explícito de obturador rodante ni relocalización global persistente.
