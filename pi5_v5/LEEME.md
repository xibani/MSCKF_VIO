# Etapa 44 · V5 candidata para la Pi de Ander

Descomprime en la raíz junto a pi5_v4. Usa el motor C++, visor y módulos de V4 y V3. No importa módulos experimentales pi5_ab*. Mantén las dependencias de V4 y el entorno .venv-rpi. Los coeficientes del YAML incluido pertenecen a la unidad calibrada el 17 de diciembre. No los uses en otro sensor. Con --calibracion puedes pasar otro YAML. config/imu_calibracion.yaml permanece intacto.

El modo ligero utiliza 80 puntos, dos iteraciones, entrada de cámara a 20 Hz y selección 1 de 2. El lector AB43 utiliza las imágenes ya seleccionadas. La velocidad cero exige candidato actual y uno de los cuatro anteriores, con 450 ms de antigüedad máxima y sin huecos mayores de 150 ms. El giro puro conserva su criterio. El estado mantiene b_a inicial cero y posterior estimación en ventana. La calibración de entrada se aplica antes de inicializar.

## 1. Comprobación offline con el servicio habitual activo

```bash
python -m pytest -q pi5_v5
python -m pi5_v5.validar datos/ab43_20261217_104021 datos/p08_20261217_123831
```

La reproducción se hace en directorios temporales. Exige coincidencia byte a byte de los CSV de trayectoria con cero437 de ambas sesiones. Si falla conserva V4 y revisa la salida. Esta prueba comprueba equivalencia, no precisión en recorridos nuevos.

## 2. Prueba independiente P09 sin cambiar el arranque

```bash
export P09="datos/p09_$(date +%Y%m%d_%H%M%S)"
echo "$P09"
bash pi5_v5/p09.sh "$P09"
systemctl is-active vio-pi vio-visor-web
python -m pi5_v5.exportar "$P09"
python -m pi5_v5.validar "$P09"
```

Ejecuta cada comando por separado. Reserva 1,5 GB. El script detiene temporalmente vio-pi si está activo y solicita su arranque al salir. Si el servicio quedara parado ejecuta sudo systemctl start vio-pi. Puede haber un aviso I2C al terminar aunque se hayan escrito los ficheros. Comprueba el resumen. No reinicies el estimador desde la tablet. El ZIP de diagnóstico no incluye entrada.ab43 ni el mapa. Conserva la entrada local.

Desde la primera pose espera 10 s quieta en A. Realiza cuatro ciclos A-B-A en orden rápido, lento, lento, rápido. Cada tramo rápido dura unos 1,5 s y cada lento unos 4 s. Deja 6 s en cada extremo y utiliza dos topes separados 60 cm. Espera al límite de 1200 imágenes. Anota cualquier incidencia. Usa los CSV para localizar las paradas reales. Los tiempos de P07 y P08 no se aplican. P09 tampoco valida movimiento tridimensional libre.

## 3. Arranque opcional tras la validación

Solo para el sistema con V4 activa mediante pi5_v4.servicio y el visor ya habilitado. Mantén la Pi quieta. Ejecuta sin sudo inicial.

```bash
python -m pi5_v5.servicio activar
python -m pi5_v5.servicio estado
```

Se añade 99-vins-v5.conf sobre el ajuste de V4. Si la comprobación inicial de vídeo y poses falla se intenta restaurar V4. Para volver manualmente ejecuta python -m pi5_v5.servicio v4. No actives V4 con otra herramienta mientras exista el ajuste de V5. El servicio normal no graba entrada.ab43. Evita abrir otros lectores de la IMU a la vez.
