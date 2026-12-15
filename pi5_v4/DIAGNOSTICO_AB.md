# Diagnóstico de retornos

Desde la raíz, ejecuta python -m pytest -q pi5_v4/test_diagnostico_ab.py y luego python -m pi5_v4.diagnostico_ab datos/vins_v4_20261215_153936_546762 10 12 13 14. Se reutiliza pi5_v4.retornos. No requiere parar los servicios. Para repetir, cambia el nombre con --salida otro.zip.

La tabla de apoyos muestra las coordenadas respecto al primer reposo de cada tramo. Para 60 cm, A es una distancia de hasta 15 cm del primer apoyo y B es de 45 a 75 cm. El signo ? marca reposos fuera de ambos intervalos. Los tiempos se cuentan desde la primera pose guardada. Se ignoran apoyos intermedios según las reglas de retornos.py. En caso de B consecutivos se usa el último. Si se pierde el primer apoyo, las letras pueden cambiar de significado.

En cada ciclo se proyecta el vector de cierre sobre la dirección horizontal estimada de la ida, su perpendicular hacia la izquierda y la vertical del mundo. El rumbo, cabeceo y alabeo son ángulos ZYX de la rotación relativa estimada entre apoyos A. La dirección verdadera de la mesa y la orientación física necesitan una referencia externa. Las discrepancias incluyen posicionamiento manual y error del estimador. Los saltos entre poses no identifican por sí mismos fallos I2C.

diagnostico_ab.zip contiene el informe, las trayectorias seleccionadas y, si existen, las filas de estado.csv de esos segmentos y los huecos de IMU solapados con ellos. No incluye imágenes ni mapas. Si el tramo sigue abierto, el último dato puede estar pendiente de escritura. No subas el ZIP de resultados al repositorio.
