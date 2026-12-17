# Etapa 43.5 · Auditoría offline del acelerómetro

Requiere pi5_ab43, pi5_ab434 y vio. Descomprime desde la raíz del proyecto. Solo lee las sesiones y el YAML actual. No necesita sensores ni parar el servicio.

```bash
python -m pytest -q pi5_ab435
python -m pi5_ab435 datos/ab43_20261217_104021 datos/p08_20261217_123831
```

Cada fila corresponde a una ventana de 2 s de la etapa 43.4. A0 es el origen y B0 el primer extremo. Las ventanas son candidatas a reposo. Revisa dispersión y huecos antes de atribuir diferencias a la calibración. Cruda y corregida son normas de la aceleración media antes y después de aplicar el YAML actual, en m/s². Residual es corregida menos 9,80665. SigmaA y sigmaW son las normas de las desviaciones típicas por eje, en m/s² y grados/s. ax, ay y az son las medias corregidas. La última columna indica el mayor intervalo IMU interno en ms. La ventana inicial difiere de la usada por el arranque.

Una orientación repetida no permite determinar los seis parámetros. No ajustes la escala global con este ensayo. Si cambiaste de sensor o de archivo desde P07 y P08, indícalo al interpretar los resultados.
