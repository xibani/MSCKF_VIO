# Diagnóstico de retornos A–B–A

Extrae el ZIP en la raíz de MSCKF_VIO. El análisis solo lee trayectorias guardadas. Se puede ejecutar con el visor encendido. No cambia la calibración, los servicios ni el origen del estimador.

Desde la raíz con el entorno activo:

```bash
python -m pytest -q pi5_v4/test_retornos.py
python -m pi5_v4.retornos
```

Por defecto elige la sesión datos/vins_* con el CSV más recientemente actualizado y muestra hasta cinco tramos independientes. Comprueba la ruta impresa. Para seleccionar explícitamente una sesión usa python -m pi5_v4.retornos datos/ciclos_v2 o indica una carpeta tramo_000 o un CSV. Usa --metros 0.60 para la separación de 60 cm. El valor sirve para clasificar apoyos. Las posiciones se mantienen sin reescalar.

## Protocolo

En una mesa, señala dos esquinas o un borde y una esquina de la base en A y B para repetir también el rumbo. Evita que el cable tire del montaje. En el visor pulsa Nueva prueba una vez al inicio, espera a tener posición en A y deja 5 s adicionales de reposo. Mueve la base hasta B y vuelve a A. Mantén cada apoyo al menos 5 s. Puedes levantar la placa. Haz tres ciclos sin reiniciar. Como contraste, haz dos pruebas más pulsando Nueva prueba antes de cada una. Deja 5 s al final para que se escriba el CSV.

## Interpretación

- Primera a última pose reproduce la fórmula del visor sobre los datos guardados. La pantalla puede diferir si no llegaron todos los paquetes, si el visor arrancó más tarde o si aún no se ha vaciado el búfer del CSV.
- ciclo mm mide la distancia entre los dos apoyos A del mismo ciclo. acum mm compara con el primer apoyo A del tramo. dX, dY y dZ tienen signo y corresponden al ciclo individual. giro grados es la diferencia entre orientaciones estimadas en ambos apoyos.
- Los apoyos se estiman con ventanas de 1 s y tolerancias de 6 mm y 0,7 grados respecto al centro. Se toman medianas por eje durante la fase estable y se promedian las rotaciones. Se admite A a menos del 25 % de la separación desde el primer apoyo, y B entre el 75 y el 125 %. Se omiten paradas intermedias. Se asume que el primer reposo es A. Comprueba que coincida el número de ciclos. Un apoyo poco estable puede omitirse.
- Este diagnóstico no distingue por sí solo si un desplazamiento procede del estimador o de la colocación física. Los CSV de pose no contienen las medidas crudas de la IMU. No permite atribuir causalidad a un fallo de bus ni aplicar una corrección de escala.

Referencia con datos V2 de cinco ciclos: 11 reposos detectados, 5 retornos, cierre entre poses extremas 37,3 mm y entre medianas inicial y final 35,5 mm. La recta sin retorno no se cuenta como ciclo.
