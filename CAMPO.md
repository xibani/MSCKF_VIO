# V5 CAMPO · Uso en vivo

Desde la raíz de MSCKF_VIO, con .venv-rpi activo y la instalación que usaste para 44.3.14. El paquete añade pi5_campo y utiliza el estimador de 44.3.11. Mantiene el visor web habitual.

Si vio-pi está usando la cámara y la IMU, detenlo manualmente.

```bash
sudo systemctl stop vio-pi
```

Con la placa quieta, arranca el seguimiento.

```bash
python -m pi5_campo
```

Espera a «Seguimiento activo». En el vídeo debe aparecer V5 CAMPO. Prueba un recorrido normal, con curvas, cambios de altura y paradas. Observa si la trayectoria sigue lo que haces y si se estabiliza al parar. La distancia al volver es una estimación de odometría local. No hay reconocimiento del lugar ni corrección automática de cierre de bucle.

Termina con Ctrl+C una vez. Espera a «Sesión terminada». Si habías parado vio-pi, vuelve a iniciarlo manualmente tras el cierre.

```bash
sudo systemctl start vio-pi
```

El programa deja la trayectoria por tramo, estado, huecos y resumen en una carpeta nueva datos/campo_*. No guarda imágenes ni la entrada en bruto. El comando original python -m pi5_v5 se conserva. No hace falta enviar registros.
