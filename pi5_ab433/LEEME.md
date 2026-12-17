# P08 · Validación independiente del reposo confirmado

Descomprime junto a pi5_ab43, pi5_ab432 y pi5_v4. Los tests comparan la regla con la etapa 43.2. La ejecución usa pi5_ab43 y V4. No modifica systemd. Reserva al menos 1,5 GB libres.

```bash
python -m pytest -q pi5_ab433
export P08="datos/p08_$(date +%Y%m%d_%H%M%S)"
echo "$P08"
sudo systemctl stop vio-pi
python -m pi5_ab433 capturar "$P08"
sudo systemctl start vio-pi
python -m pi5_ab433 comparar "$P08"
```

Ejecuta cada comando por separado. Tras la captura vuelve a arrancar el servicio aunque la captura termine con aviso. Si cambias de terminal redefine P08 con la ruta impresa. No uses la carpeta de P07.

La cámara opera con la configuración habitual. Se graba a 10 Hz con la IMU recibida. El visor sigue disponible durante la captura. No reinicies el visor ni el estimador. Deja 10 s quieta en A tras las primeras poses. Haz cuatro ciclos A-B-A en orden lento, rápido, rápido, lento. Cada trayecto lento dura 4 s y el rápido 1,5 s. Suelta el conjunto 6 s en cada extremo. Espera al límite de 1200 imágenes. Mantén la misma esquina de referencia y topes a 60 cm. Anota cualquier pausa accidental y el número de ciclos.

capturar usa confirmación doble. comparar ejecuta V4 original sobre entrada.ab43. La reproducción usa cada imagen ya seleccionada. No cambies la configuración entre ambas. El ZIP excluye imágenes y mapa. La captura permanece en local para análisis posteriores. Si no coinciden las marcas de poses, compara solo tiempos comunes e investiga los huecos. Evalúa cada ida, vuelta y retorno por separado usando los mismos intervalos físicos en ambos modos. No reutilices los tiempos de P07. La diferencia de cierre global por sí sola puede ocultar errores de signo opuesto.
