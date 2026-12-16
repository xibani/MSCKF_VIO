# Etapa 43.1 · Velocidad y reposo

Descomprime en la raíz del proyecto, junto a pi5_v4. Usa la misma terminal y el entorno de la Pi. No cambies la calibración entre captura y reproducción. El servicio web puede seguir funcionando. Usa un único proceso de captura.

```bash
python -m pytest -q pi5_ab43
export AB="datos/ab43_$(date +%Y%m%d_%H%M%S)"
echo "$AB"
sudo systemctl stop vio-pi
python -m pi5_ab43 capturar "$AB"
sudo systemctl start vio-pi
```

La captura se detiene a las 1200 imágenes sincronizadas. No pulses reiniciar en la tablet. Si interrumpes el programa, vuelve a arrancar el servicio manualmente. Si hay aviso de I2C, conserva los registros y comprueba que existe capturar/resumen.json. En caso de fallo de captura, usa una ruta nueva al reintentar.

Partir en A y dejar 10 s quieta desde la primera pose. Hacer cuatro ciclos A-B-A en orden lento, rápido, rápido, lento. Cada desplazamiento lento dura 4 s y el rápido 1,5 s. Parar 6 s en B y 6 s en A. Dejar inmóvil hasta el final. Mantener el mismo borde y topes, sin levantar. Anotar incidencias.

```bash
python -m pi5_ab43 base "$AB"
python -m pi5_ab43 sin_reposo "$AB"
python -m pi5_ab43 sin_giro "$AB"
python -m pi5_ab43 zip "$AB"
echo "$AB/diagnostico43.zip"
```

Cada modo escribe en su propia carpeta nueva. Si cierras la terminal recupera la ruta con ls -dt datos/ab43_*/ y vuelve a definir AB con la carpeta de la sesión. No sobrescribe ensayos.

entrada.ab43 contiene imágenes grises a 10 Hz y las muestras IMU recibidas en orden, unos 370 MB. Guárdalo localmente. La reproducción usa cada imagen guardada. El ZIP excluye la entrada y el mapa. Incluye configuración, registros, tiempos, trayectorias y decisiones en *_logs/zupt.csv. Los tiempos de proceso en captura pueden aumentar por la escritura y la instrumentación.

Compara primero capturar y base por tiempo de sensor y posición. Si divergen usa base como referencia offline y revisa las causas. En sin_reposo se omite la corrección por reposo y se evita sustituirla por giro en ese fotograma. En sin_giro solo se omite la corrección por giro puro. Las decisiones posteriores pueden cambiar al cambiar el estado. Comprueba los cierres, las distancias XY y la deriva durante las pausas. Los indicadores aplica reflejan la rama de corrección invocada, no la magnitud de su efecto. Las variantes son solo diagnósticas.
