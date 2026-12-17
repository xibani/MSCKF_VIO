# Etapa 43.6 · Acelerómetro MPU6050

Extrae en la raíz de MSCKF_VIO. Requiere el entorno de la V4, scipy y los módulos de las etapas 43.1, 43.3 y 43.4. No reemplaza config/imu_calibracion.yaml. Mantén las grabaciones originales y sus resultados votos434.

## 1. Comparación offline sin calibración

```bash
export P07=datos/ab43_20261217_104021
export P08=datos/p08_20261217_123831
python -m pytest -q pi5_ab436
python -m pi5_ab436 comparar "$P07" "$P08"
```

El control votos434 se lee de los resultados previos. cruda436 omite la corrección del acelerómetro y conserva la votación. Los resultados nuevos se guardan en carpetas separadas. Comprueba nombre y g de arranque en la salida de consola. La opción sin_calibracion_acc de ejecucion.json pertenece al analizador de argumentos original y no refleja la sustitución temporal del cargador en esta prueba.

## 2. Adquisición estática

Utiliza un soporte rígido no conductor, por ejemplo una caja de cartón firme y cuñas. Inmoviliza la base en el soporte, sin cargar la lente, ventilador, GPIO ni cables, mantén ventilación y holgura. Nunca desmontes la IMU. Si una postura no puede apoyarse de forma estable, usa una cercana. La orientación exacta es libre. Mantén los seis sentidos y evita repeticiones en el ajuste. Los lados se entienden mirando en la dirección de la cámara. No hace falta marcar 60 cm.

```bash
export CAL="datos/cal436_$(date +%Y%m%d_%H%M%S)"
echo "$CAL"
sudo systemctl stop vio-pi
python -m pi5_ab436 capturar "$CAL"
sudo systemctl start vio-pi
```

Ejecuta cada línea por separado. Reactiva el servicio también si interrumpes la prueba. Antes de reactivarlo vuelve a poner el conjunto en A. El programa guía las posturas y descarta ventanas con errores I2C o movimiento por encima de los umbrales de selección. Pulsa Intro cuando esté apoyado y espera la aceptación antes de moverlo. Conserva posturas.jsonl. Si se cancela, comienza en un directorio nuevo. La temperatura es la del chip. No se aplica compensación térmica.

Las primeras 12 orientaciones ajustan tres sesgos y tres escalas con pérdida robusta. Los seis controles no participan en el ajuste. Los dos apoyos normales permiten comparar repetibilidad. No se estiman desalineaciones ni se verifica la orientación absoluta. El ajuste radial no sustituye a la validación dinámica.

## 3. Evaluación y reproducción

```bash
python -m pi5_ab436 evaluar "$CAL"
python -m pi5_ab436 comparar "$P07" "$P08" --candidata "$CAL/candidata.yaml"
```

El segundo comando usa el YAML candidato solo en memoria. El nombre cal436_ incluye una huella de ese archivo. Compara residuos de control, cierres individuales, peor ciclo, distancias XY y reinicios. La temperatura y el estado del sensor de las sesiones históricas pueden diferir. El programa reutiliza los resúmenes existentes y no sobrescribe resultados. No instales la candidata automáticamente.
