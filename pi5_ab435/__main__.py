"""Diagnóstico de aceleración en reposos de P07 y P08. Solo lectura."""
import argparse
import csv
import json
from pathlib import Path
from pi5_ab43.__main__ import leer
from pi5_ab434.__main__ import SESIONES
from vio.calibracion_imu import cargar_calibracion_imu, corregir_acelerometro
from vio.constantes import G
from vio.config import RAIZ_PROYECTO
import numpy as np
import yaml


def medir(w, a, calib):
    """Norma de la media vectorial, igual que en Arranque.entregar."""
    ac = corregir_acelerometro(a, *calib)
    v = ac.mean(axis=0)
    return (np.linalg.norm(a.mean(axis=0)), np.linalg.norm(v), np.linalg.norm(v)-G,
            np.linalg.norm(ac.std(axis=0)), np.degrees(np.linalg.norm(w.std(axis=0))),
            *v)


def muestras(f):
    # Las imágenes se descartan en streaming, sin guardarlas en memoria.
    filas = [(t,*w,*a) for tipo,t,*resto in leer(f) if tipo=='imu' for w,a in [resto]]
    if not filas:
        raise ValueError('Captura sin IMU')
    t = np.array([r[0] for r in filas],dtype=np.int64)
    x = np.array([r[1:] for r in filas],float)
    if np.any(np.diff(t)<=0) or not np.isfinite(x).all():
        raise ValueError('IMU fuera de orden o con datos no finitos')
    return t,x[:,:3],x[:,3:]


def analizar(ruta,calib):
    with (ruta/'base_logs/zupt.csv').open() as f:
        origen = int(next(csv.DictReader(f))['sensor_ns'])
    if origen not in SESIONES:
        raise ValueError('Ventanas disponibles solo para P07 y P08')
    nombre, inicios, _ = SESIONES[origen]
    j = json.loads((ruta/'base/resumen.json').read_text())
    print(nombre, 'g registrada al arrancar',round(j['arranques'][0]['g_media'],5))
    with (ruta/'entrada.ab43').open('rb') as f:
        t,w,a = muestras(f)
    # La IMU y la cámara están separadas por el desfase de la sesión.
    s = (t-origen-int(j['td_ns']))*1e-9
    print('Apoyo  s   n   cruda  corregida residual sigmaA sigmaW_dps   ax     ay     az   hueco_ms')
    for i,ini in enumerate(inicios):
        m = (s>=ini)&(s<ini+2)
        if m.sum()<2:
            print('Sin cobertura',ini)
            continue
        valores = medir(w[m],a[m],calib)
        print(f'{"AB"[i%2]}{i//2} {ini:5} {m.sum():4}',*(f'{v:7.4f}' for v in valores),
              f'{np.diff(t[m]).max()/1e6:6.2f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rutas',type=Path,nargs='+')
    args = parser.parse_args()
    archivo = RAIZ_PROYECTO/'config/imu_calibracion.yaml'
    calib = cargar_calibracion_imu(ruta=archivo)
    if any(v.shape!=(3,) or not np.isfinite(v).all() for v in calib) or np.any(calib[1]<=0):
        parser.error('Sesgo o escala inválidos')
    info = yaml.safe_load(archivo.read_text()).get('info') or {}
    print('Fecha',info.get('fecha'),'errores I2C de calibración',info.get('errores_i2c'))
    print('Sesgo',calib[0],'escala',calib[1])
    for cara,a in (info.get('medias_por_posicion') or {}).items():
        v = corregir_acelerometro(a,*calib)
        print(cara, v.round(4),'norma',round(float(np.linalg.norm(v)),5))
    for ruta in args.rutas:
        analizar(ruta,calib)


if __name__=='__main__':
    main()
