# Etapa 42 · Diagnóstico de recorridos horizontales

Descomprime en la raíz de MSCKF_VIO junto a pi5_v4/retornos.py. Usa el entorno habitual. El módulo lee CSV, sin tocar el servicio ni la estimación.

```bash
python -m pytest -q pi5_v4/test_cruces.py
python -m pi5_v4.cruces datos/vins_v4_20261215_153936_546762 10 12 13 14
```

Parte en A. Usa --metros 0.60 para la separación nominal. Se cuenta una excursión al alcanzar el 75 % de la separación horizontal desde la primera pose y volver dentro del 25 %. Una excursión en otra dirección también podría contar. No certifica que se haya alcanzado la marca. Analiza cada tramo por separado.

- estable exige en las tres visitas el criterio de posición y giro de retornos.py. Se elige el apoyo más largo de cada visita.
- solo XYZ indica que alguna visita solo se pudo medir con una ventana posicional de unos 0,5 s y 6 mm de tolerancia. Analiza estas filas por separado.
- sin apoyo deja el cierre vacío si falta una meseta medible. El tiempo mostrado en ese caso corresponde al centro del apoyo final si existe o a la entrada en A.
- centro(s) indica el centro temporal del apoyo de retorno desde la primera pose. El vector es A final menos A anterior en mm. El cierre es su norma 3D.

Para validar, usa guía lateral y topes a 60 cm. Deja 5 s en cada extremo y evita que el cable tire del montaje. Mantén visibles objetos con textura. Anota el número de ciclos reales para poder detectar omisiones.
