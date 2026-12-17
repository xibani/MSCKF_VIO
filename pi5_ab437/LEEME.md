# 43.7 · Sesgo inicial del acelerómetro

Descomprime junto a pi5_ab434 y sus dependencias. Esta prueba solo reproduce las capturas P07 y P08. Mantén las carpetas de la etapa 43.6. No modifica la configuración ni requiere detener el servicio.

```bash
export P07=datos/ab43_20261217_104021
export P08=datos/p08_20261217_123831
export CAL=datos/cal436_20261217_133154
python -m pytest -q pi5_ab437
python -m pi5_ab437 "$P07" "$P08" --candidata "$CAL/candidata.yaml"
python -m pi5_ab437 "$P07" "$P08" --candidata "$CAL/candidata.yaml" --resumen
```

Ambas variantes usan el YAML candidato y dos votos de cinco. cero437 repite cal436 y verifica los bytes de trayectoria y ZUPT. Si algún control da False, investiga esa diferencia antes de interpretar el ensayo. radial437 inicializa b_a en ejes IMU con la componente de la discrepancia alineada con la media inicial. La orientación y las incertidumbres originales se conservan. Es una hipótesis de sesgo constante durante el arranque, sin identificar errores transversales ni de escala.

El g_media del arranque sigue mostrando el dato previo al sesgo de estado. El CSV de inicio recoge el residual una vez descontado el sesgo propuesto. Este último es cero por construcción y no constituye una métrica de validación. Compara los cierres por ciclo, el peor caso, las distancias, los reinicios y el cierre global. Un cambio del primer estado puede alterar las decisiones ZUPT posteriores.

Cada ZIP incluye los CSV de inicio, la candidata y diagnósticos sin imágenes ni entrada.ab43. Se reutilizan ejecuciones terminadas. Si se interrumpe una prueba, mueve los archivos parciales de esa variante a una carpeta aparte antes de reintentar. No reutilices resultados después de modificar el código o configuración.
