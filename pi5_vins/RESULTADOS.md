# Validación en el equipo de desarrollo

Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, OpenCV 4.14.0, Linux x86-64. Para reproducir las condiciones del benchmark usa un hilo de OpenBLAS y OMP. El equipo no tenía la cámara ni la IMU conectadas.

| Prueba | Resultado |
|---|---|
| Selección del repositorio, tests/test_vins_*.py y tests/test_comparar_estimadores.py | 72 pasaron |
| Extensión pi5_vins | 31 pasaron |
| Simulación de 6 s, arranque en reposo, cámara ideal de los tests, 20 Hz | 79 poses, RMSE de posición 0,01124 m |
| Simulación de 10 s con los intrínsecos y extrínsecos del repositorio, modo ligero, una imagen de cada dos, arranque en reposo | 79 poses, RMSE 0,01719 m |
| Misma simulación de 10 s, arranque visual-inercial | 52 poses, RMSE 0,02022 m |
| Cierre artificial entre 12 nodos con imagen repetida y 1 cm de deriva impuesta | 1 bucle, 80 inliers, coste del grafo de 0,05556 a 0,02500 |
| Microbenchmark de 154 observaciones no ancladas, última ejecución | Original 22,24 ms, vectorizado 4,79 ms |

El RMSE se calcula sobre las poses emitidas tras alinear la primera posición y orientación con la verdad del simulador, sin ajustar la escala. Los intervalos de salida difieren entre modos de arranque. No se pueden ordenar los modos por milímetros de diferencia. La prueba de 10 s en reposo se ejecutó por CLI. La de inicio visual-inercial se incluye en test_integracion.py. La simulación de 10 s con arranque en reposo solo produjo cuatro keyframes, insuficientes para el cierre. La comprobación de cierre usa una secuencia artificial separada.

La microprueba suma linealización, resolución mediante Schur y evaluación del coste de un problema fijo. Es la mediana de diez repeticiones tras dos de calentamiento. Excluye búsqueda de puntos, inicialización, captura y mapa. La inicialización visual-inercial original tardó alrededor de 1,9 s en la imagen de aceptación. No hay medición de rendimiento, precisión física ni estabilidad térmica de la Raspberry Pi.

Para repetir la prueba manual de 10 s desde la raíz usa un nombre de captura libre y sustituye los nombres de salida si ya existen.

```bash
python -m herramientas.grabar_simulacion --duracion 10 --carpeta pi5_test
python -m pi5_vins --grabacion datos/pi5_test --sin-calibracion-acc --inicio reposo --ligero --cada 2 --salida datos/prueba_reposo
python -m pi5_vins --grabacion datos/pi5_test --sin-calibracion-acc --inicio visual_inercial --ligero --cada 2 --salida datos/prueba_vi
python - <<'PY'
import numpy as np
from vio.pipeline import leer_poses
from herramientas.comparar_trayectoria import alinear
verdad = leer_poses("datos/pi5_test/verdad.csv")
for modo in ("reposo","vi"):
    t,p,R = leer_poses(f"datos/prueba_{modo}/tramo_000/vio_trayectoria.csv")
    v,_ = alinear(t,p,R,*verdad)
    print(modo,len(t),"poses, RMSE [m]",np.sqrt(np.mean(np.sum((p-v)**2,axis=1))))
PY
```
