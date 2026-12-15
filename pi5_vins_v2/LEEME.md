# VINS Pi 5 · Arranque alineado

Extrae la carpeta pi5_vins_v2 junto a vio, vins y captura en la raíz de MSCKF_VIO. Conserva la versión anterior para comparar. Usa el entorno habitual. Solo un lector físico de la IMU a la vez.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q pi5_vins_v2
python -m pi5_vins_v2 --vivo --inicio reposo --ligero --cada 2 --limite 300 --salida datos/quieta_v2
cat datos/quieta_v2/resumen.json
```

La primera prueba dura unos 30 s más el ajuste de exposición. Mantén todo inmóvil sobre la misma superficie mirando a una escena con textura. La salida debe ser una carpeta nueva. Para repetir, cambia el nombre. Si hubo errores de bus el proceso avisa al final, revisa los contadores en ejecucion.json.

En modo reposo se conservan los últimos dos segundos configurados antes de la foto. La muestra final se reserva para propagar hasta el instante corregido de la cámara. Si falta historial se sigue acumulando en lugar de integrar antes de tiempo. El detector original decide si hubo reposo. El criterio se repite al reiniciar. Este método presupone que permanece quieta hasta el primer estado. Con arranque en movimiento usa --inicio visual_inercial, que sigue con el algoritmo anterior.

En resumen.json, arranques contiene espera_ms, g_media, residual_m_s2, z_modelo_mm y z_primera_mm por tramo en reposo. La primera imagen puede quedar marcada como degradada por falta de pistas previas y no aparecer en el fichero de poses. En la consola normalmente aparece la segunda. El módulo no resta una constante a Z ni recalibra la IMU. El valor vertical estimado al final de la prueba de mesa sirve para medir deriva aparente.

El campo imu y huecos.csv se calculan sobre marcas reales antes de interpolar. Un intervalo superior a 7,5 ms es una alerta para 200 Hz, no una prueba de error eléctrico. Los contadores I2C del proceso son agregados. La ruta del adaptador se obtiene en /sys/bus/i2c/devices y queda a null si no se puede comprobar. El módulo no cambia la velocidad del bus ni la configuración de los sensores.

Para la prueba de 60 cm, cambia --salida a datos/recta_v2, quita --limite 300 y termina con Ctrl+C tras el segundo reposo. Mantén la misma orientación en ambos apoyos. Usa python -m pi5_vins_v2.evaluar datos/recta_v2/tramo_000 --recta 0.6. Para una ida y vuelta usa otra carpeta y --lazo. El cierre local offline sigue disponible con python -m pi5_vins_v2.cierre seguido de la ruta del tramo.

Validación local de la versión nueva en Linux x86-64, 36 pruebas superadas. Incluye inicio con residual de gravedad, inicio con datos parciales, rechazo de giro, reinicio tras discontinuidad, sysfs simulado y huecos. Falta la validación en la Raspberry real.
