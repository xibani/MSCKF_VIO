# Diagnóstico de arranque de VINS

Extrae la carpeta junto a pi5_vins en la raíz de MSCKF_VIO. Requiere el paquete anterior y tu entorno habitual. No sustituye el programa principal ni cambia YAML. Cierra otros lectores de la IMU y la cámara.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q pi5_arranque
python -m pi5_arranque datos/arranque_01
```

Usa una carpeta nueva. Deja el montaje inmóvil desde antes del comando hasta que termine. Se toman 60 imágenes, se cierra la captura y se procesa una de cada dos. No se guardan las imágenes. El modo original conserva todas las muestras y el alineado selecciona para el arranque los dos segundos inmediatamente anteriores a la primera imagen, dejando una muestra para propagar. Ambos usan la misma calibración y el mismo estimador.

En comparacion.json contrasta espera_ms y z_segunda_mm con el segundo estado de la consola. z_final_mm es la última altura tras unos tres segundos de imágenes. z_modelo_mm predice la primera altura en reposo a partir de la norma de la media. En z.csv aparecen incluso los estados degradados. En imu.csv la primera fila tiene dt_ms de cero por convenio. El umbral 7,5 ms marca intervalos largos para 200 Hz, sin determinar su causa. Los tiempos se expresan en nanosegundos del reloj monotónico. bus.json identifica el adaptador y los contadores agregados del proceso, que no fechan excepciones concretas. Se aborta ante un hueco de IMU superior a 30 ms antes de una imagen.

Un arranque alineado con menor error confirmaría la contribución del intervalo previo a la imagen. No corrige el sesgo del sensor, errores durante el movimiento ni problemas eléctricos. La prueba requiere reposo real durante todo el arranque. Un desplazamiento antes de la primera imagen se perdería al recortar.
