# Etapa 42 · Perfil de V4 a cadencia de cámara

Extrae el ZIP en la raíz de MSCKF_VIO. Añade tres archivos dentro de pi5_v4. No altera el servicio, la captura ni los parámetros del estimador. Requiere V4 y sus dependencias. Desde el entorno habitual:

```bash
python -m pytest -q pi5_v4/test_perfilar.py
```

Para evitar competencia con la captura real cuando vio-pi está activo, ejecuta en Bash:

```bash
(
  set -e
  sudo systemctl stop vio-pi
  trap 'sudo systemctl start vio-pi' EXIT
  python -m pi5_v4.perfilar --cada 1 --repeticiones 2
)
```

Cada repetición ejecuta la misma captura sintética de 10 s dos veces, alternando el orden en la siguiente repetición. Para el perfil de 10 Hz usa --cada 2. Si el servicio ya estaba parado, basta con el comando Python. La prueba precarga las imágenes, entrega cada una cuando le corresponde según un reloj monotónico y procesa las atrasadas en orden. Se simula que ya hay muestras de IMU para interpolar. No usa los sensores, el navegador ni sockets. La edad de una pose es el tiempo transcurrido desde su instante programado hasta terminar el cálculo, incluyendo preparación del vídeo en serie o encolado en modo hilo. No mide la latencia de pantalla.

- serie reproduce la compresión JPEG en el hilo del filtro.
- hilo activa el mismo mecanismo de vídeo independiente de V4 en vivo. Si el hilo está ocupado, solo se conserva el último JPEG pendiente de preparar.
- perfil.json reúne ambas ejecuciones. En cada subcarpeta se guardan estado.csv y detalle.csv. La evaluación temporal comienza en el segundo 3. Se contrastan todas las poses entre modos, también durante el reposo. No subas las carpetas de datos a Git.

La espera aproximada es max(0, edad_ms − ms). Incluye planificación, sincronización y cola. cambio_espera_ms compara las medianas de los últimos y primeros segundos de la parte evaluada. Un valor positivo persistente en varias ejecuciones sugiere retraso acumulado. Conviene mirar también espera_max_ms y espera_final_ms. Un pico aislado que se recupera no equivale a una cola creciente.

Las medias incluyen ceros cuando una función no se ejecuta en una imagen. optimizar incluye linealizar, evaluar_coste y resolver_schur. La marginalización también puede llamar a linealizar. No sumes métricas anidadas. estimador_mapa_ms incluye el estimador y la preparación del mapa, no todo el guardado en disco. En modo hilo, visor_ms excluye el trabajo en segundo plano. Los tiempos contienen una pequeña sobrecarga de instrumentación. Con 20 Hz el periodo nominal es de 50 ms.

Mensaje de commit sugerido

Etapa 42: mide el coste del estimador y el retraso acumulado con vídeo síncrono y asíncrono
