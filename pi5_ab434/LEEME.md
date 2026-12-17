# Etapa 43.4 · Ensayo offline en P07 y P08

Extrae en la raíz junto a pi5_ab43, pi5_ab433 y pi5_v4. No hace falta parar el servicio. Conserva los archivos entrada.ab43 originales y la calibración usada en la captura.

```bash
export P07=datos/ab43_20261217_104021
export P08=datos/p08_20261217_123831
python -m pytest -q pi5_ab434
python -m pi5_ab434 "$P07" "$P08"
python -m pi5_ab434 --resumen "$P07" "$P08"
```

control434 repite doble para comprobar que la reproducción reproduce el CSV de poses y las decisiones anteriores. Si algún control da False, comparar primero las diferencias antes de atribuir efectos a la nueva regla. votos434 requiere un candidato de reposo actual y otro en las cuatro fotos previas, con un máximo de 450 ms entre votos y sin huecos entre imágenes superiores a 150 ms. El giro no sustituye al candidato rechazado. Es un ensayo diseñado a partir de ambas sesiones. Para validarlo posteriormente se necesitará otra grabación.

Las métricas usan las medianas de dos segundos a partir de los tiempos indicados en SESIONES. El cierre global usa tres segundos por extremo. No confundir las distancias XY con los cierres 3D. Si hubiera un reinicio, descarta esa ejecución para esta comparación. Los resultados se reutilizan si ya existen. No se sobrescriben resultados ni ZIP. Conserva las carpetas parciales con otros nombres si necesitas relanzar.

Opcional, con ESD-USB montado y sin otros volúmenes del dispositivo en uso, copia ambos ZIP, comprueba los bytes y expulsa la unidad con el mismo procedimiento habitual.

```bash
bash pi5_ab434/copiar_usb.sh "$P07/P07_434.zip" "$P08/P08_434.zip"
```
