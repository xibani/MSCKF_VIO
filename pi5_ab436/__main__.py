"""43.6. Calibración diagonal multiposición, validación independiente y replay."""
import argparse
import json
import signal
import time
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.optimize import least_squares
from vio.config import cargar_config
from vio.constantes import G
from vio.calibracion_imu import cargar_calibracion_imu, guardar_calibracion_imu

# Referencias físicas aproximadas. El ajuste no exige que coincidan con los ejes IMU.
CARAS = ['normal en A','boca abajo','lateral izquierdo abajo','lateral derecho abajo',
         'extremo de la cámara abajo, dejando libre la lente','extremo contrario abajo']
POSES = CARAS + ['a medio camino entre '+CARAS[i]+' y '+CARAS[j]
                 for i,j in [(0,2),(1,3),(0,4),(1,5),(2,4),(3,5)]]
CONTROL = ['normal en A','normal inclinada hacia la derecha unos 40 grados',
           'boca abajo inclinada hacia la izquierda unos 40 grados',
           'normal inclinada hacia el extremo contrario a la cámara',
           'lateral derecho inclinado hacia la cámara','normal en A otra vez']


def residuos(x, calib):
    b,k = calib
    return np.linalg.norm((np.asarray(x)-b)/k,axis=1)-G


def ajustar(x):
    """Minimiza el error radial de cada media, con pérdida robusta y escalas positivas."""
    x = np.asarray(x,float)
    if x.shape != (12,3) or not np.isfinite(x).all():
        raise ValueError('Se requieren 12 orientaciones válidas')
    if np.any(x.min(0)>-5) or np.any(x.max(0)<5):
        raise ValueError('Faltan sentidos opuestos en algún eje')
    sol = least_squares(lambda v: residuos(x,(v[:3],v[3:])), np.r_[np.zeros(3),np.ones(3)],
                        bounds=([-3]*3+[.8]*3,[3]*3+[1.2]*3),loss='soft_l1',
                        f_scale=.03,x_scale='jac')
    if not sol.success or sol.active_mask.any() or np.linalg.cond(sol.jac)>100:
        raise ValueError('Ajuste mal condicionado o en el límite. Revisar las orientaciones.')
    return sol.x[:3],sol.x[3:]


def calidad(filas):
    t,w,a,temp = zip(*filas)
    if not np.isfinite(np.array([*w,*a])).all() or not np.isfinite(temp).all():
        raise ValueError('Datos no finitos')
    dt = np.diff(t)*1e-6
    sa = np.linalg.norm(np.std(a,axis=0))
    sw = np.degrees(np.linalg.norm(np.std(w,axis=0)))
    media = np.mean(a,axis=0)
    # Umbrales de selección de ventanas, independientes de la calibración a evaluar.
    if min(dt)<=0 or max(dt)>10 or not 8<np.linalg.norm(media)<12 or sa>.075 or sw>.35:
        raise ValueError(f'Inestabilidad o hueco: sigmaA={sa:.3f}, sigmaW={sw:.3f}, dt={max(dt):.2f} ms')
    return dict(a=media.tolist(),temp=float(np.mean(temp)),sigma_a=float(sa),
                sigma_w_dps=float(sw),max_ms=float(max(dt)))


def capturar(ruta):
    from smbus2 import SMBus
    from captura import mpu6050, proceso_imu
    cfg = cargar_config('imu')
    if proceso_imu.avisar_si_hay_otro_lector(cfg['lectores']+
            ['pi5_ab436','pi5_v4','pi5_v3','pi5_ab43','pi5_ab433','pi5_vins','pi5_vins_v2']):
        raise SystemExit(2)
    ruta.mkdir(parents=True,exist_ok=False)
    contador = {'errores_i2c':0}
    muestras = []
    def timeout(*_):
        raise RuntimeError('La IMU no entrega datos en el plazo esperado')
    signal.signal(signal.SIGALRM,timeout)
    with SMBus(cfg['bus_i2c']) as bus:
        ajustes=mpu6050.configurar(bus,cfg)
        gen=mpu6050.leer_continuo(bus,cfg,ajustes,contador)
        for i,pose in enumerate(POSES+CONTROL):
            print(f'[{i+1}/18] {"Ajuste" if i<12 else "Control"} · {pose}')
            input('Apoya el conjunto, suéltalo y pulsa Intro ')
            while True:
                time.sleep(1)
                signal.alarm(8)
                try:
                    next(gen)  # descarta una posible lectura pendiente
                    previo=contador['errores_i2c']
                    filas=[next(gen) for _ in range(2*cfg['frecuencia_hz'])]
                finally:
                    signal.alarm(0)
                try:
                    if contador['errores_i2c']!=previo:
                        raise ValueError('Error I2C en ventana')
                    fila=calidad(filas)
                    a=np.array(fila['a'])
                    if i<12:
                        for f in muestras:
                            b=np.array(f['a'])
                            if a@b > np.cos(np.radians(20))*np.linalg.norm(a)*np.linalg.norm(b):
                                raise ValueError('Orientación parecida a otra. Cambia la inclinación.')
                    break
                except ValueError as exc:
                    print(exc)
                    input('Repite esta postura y pulsa Intro ')
            fila.update(pose=pose,errores_acumulados=contador['errores_i2c'])
            muestras.append(fila)
            print('Aceptada',a.round(3),round(fila['temp'],2),'°C')
            with (ruta/'posturas.jsonl').open('a') as f:
                print(json.dumps(fila),file=f)
    evaluar(ruta)


def evaluar(ruta):
    filas=[json.loads(s) for s in (ruta/'posturas.jsonl').read_text().splitlines()]
    if len(filas)!=18:
        raise ValueError('Captura incompleta')
    x=np.array([r['a'] for r in filas])
    actual=cargar_calibracion_imu()
    nueva=ajustar(x[:12])
    print('Sesgo candidato',nueva[0],'escala',nueva[1])
    print('Temperatura inicial/final °C',filas[0]['temp'],filas[-1]['temp'])
    print('Errores I2C acumulados',filas[-1]['errores_acumulados'])
    print('Errores de norma en m/s²')
    for nombre,c in [('cruda',(0,1)),('actual',actual),('candidata',nueva)]:
        e=residuos(x,c)
        print(nombre,'MAE ajuste',round(float(abs(e[:12]).mean()),5),
              'MAE control',round(float(abs(e[12:]).mean()),5),
              'máximo control',round(float(abs(e[12:]).max()),5))
        print('  controles',e[12:].round(5))
    archivo=ruta/'candidata.yaml'
    if not archivo.exists():
        guardar_calibracion_imu(archivo,*nueva,dict(metodo='43.6 diagonal 12+6',experimental=True))
    print('Solo para evaluación',archivo)


def comparar(sesion,candidata):
    from pi5_ab434.__main__ import SESIONES,ejecutar,informar
    import csv
    import pi5_v4.__main__ as app
    import hashlib
    with (sesion/'base_logs/zupt.csv').open() as f:
        origen=int(next(csv.DictReader(f))['sensor_ns'])
    _,ventanas,_=SESIONES[origen]
    if candidata:
        c=cargar_calibracion_imu(ruta=candidata)
        modo='cal436_'+hashlib.sha256(candidata.read_bytes()).hexdigest()[:10]
    else:
        c=None
        modo='cruda436'
    # El ejecutor de 43.4 aplica votos en todas las variantes salvo control434.
    # El cambio de cargador solo vive durante esta ejecución y no toca config/.
    if not (sesion/modo/'resumen.json').exists():
        with patch.object(app,'cargar_calibracion_imu',lambda: c):
            ejecutar(sesion,modo)
    for m in ['votos434',modo]:
        ruta=sesion/m/'resumen.json'
        if ruta.exists():
            print(sesion,m,'arranque',json.loads(ruta.read_text())['arranques'][:1])
            informar(sesion,m,origen,ventanas)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='accion',required=True)
    for accion in ['capturar','evaluar']:
        sub.add_parser(accion).add_argument('ruta',type=Path)
    p=sub.add_parser('comparar')
    p.add_argument('sesiones',type=Path,nargs='+')
    p.add_argument('--candidata',type=Path)
    a=parser.parse_args()
    if a.accion=='comparar':
        for s in a.sesiones:
            comparar(s,a.candidata)
    elif a.accion=='capturar':
        capturar(a.ruta)
    else:
        evaluar(a.ruta)


if __name__=='__main__':
    main()
