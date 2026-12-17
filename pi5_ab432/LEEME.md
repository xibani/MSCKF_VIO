# Etapa 43.2 · Ensayo offline P07

Descomprime junto a pi5_ab43 y pi5_v4. No requiere parar servicios. Conserva la configuración y calibración de la sesión original.

```bash
python -m pytest -q pi5_ab432
python -m pi5_ab432 "$AB" --resumen
python -m pi5_ab432 "$AB"
```

El directorio AB debe contener entrada.ab43, base, base_logs y sin_giro de la P07 original. Para localizarlo ejecuta grep -l 784997837000 datos/ab43_*/base_logs/zupt.csv y usa el directorio anterior a base_logs.

Puntual elimina solo tres detecciones seleccionadas retrospectivamente en esta grabación. Es un ensayo causal local, inadecuado para producción. Doble exige dos candidatos consecutivos separados como máximo 150 ms y añade aproximadamente 100 ms de espera al entrar en reposo a 10 Hz. Se mantienen los umbrales visuales y se impide que el giro reemplace al reposo vetado. El estado posterior puede cambiar.

Las ventanas [s,s+2) comienzan en 15,26,37,46,54,62,69,80 y 115 s relativos al primer registro ZUPT. Compara distancias XY locales, cierres 3D y estabilidad en las pausas. Los cierres globales usan los extremos de 3 segundos. No mezcles sesiones. Se omiten ensayos ya terminados y se mantienen los resultados previos. El ZIP de diagnóstico no contiene la grabación. Si una ejecución se interrumpe conserva la carpeta incompleta y sus registros con otros nombres antes de relanzarla.
