"""Etapa 43.7. Compara dos medias iniciales del prior de b_a en P07 y P08."""
import argparse
import csv
import hashlib
from pathlib import Path
from unittest.mock import patch
import zipfile
from pi5_ab434 import __main__ as ensayos
from vio.calibracion_imu import cargar_calibracion_imu
from vio.constantes import G
import numpy as np


def radial(media):
    """Proyección del residual sobre la dirección medida, en ejes IMU."""
    a = np.asarray(media, dtype=float)
    n = np.linalg.norm(a)
    if a.shape != (3,) or not np.isfinite(n) or n < 1e-8:
        raise ValueError('Media de reposo inválida')
    return (n-G)*(a/n)


def instrumentar(base, tabla, usar):
    """Se interviene después del control de reposo y antes de la preintegración."""
    class Ensayo(base):
        def _crear_vins(self,t_ns,w_m,a_m,estado=None):
            if estado is None or self.arranque_vins != 'reposo' or not self.reposo:
                raise RuntimeError('Esta comparación requiere arranque en reposo')
            # nueva_imu ya aplicó el YAML. Usamos las mismas muestras de la inclinación.
            media = np.mean([m[2] for m in self.reposo],axis=0)
            inicial = estado.copia()
            if usar:
                inicial.b_a = radial(media)
            # El optimizador conserva la incertidumbre original y puede modificar b_a.
            tabla.writerow([int(t_ns),len(self.reposo),np.linalg.norm(media)-G,
                            *inicial.b_a,np.linalg.norm(media-inicial.b_a)-G])
            return super()._crear_vins(t_ns,w_m,a_m,inicial)
    return Ensayo


def ejecutar(ruta,modo,calib,usar):
    import pi5_v4.__main__ as app
    # El ejecutor de 43.4 añade el MISMO detector 2/5 en ambas variantes.
    with (ruta/(modo+'_inicio.csv')).open('x',newline='') as f:
        tabla=csv.writer(f)
        tabla.writerow(['imu_ns','n','residual_previo','bx','by','bz','residual_inicial'])
        clase=instrumentar(app.PipelineV4,tabla,usar)
        with patch.object(app,'PipelineV4',clase), patch.object(
                app,'cargar_calibracion_imu',lambda: calib):
            ensayos.ejecutar(ruta,modo)


def procesar(ruta,yaml,solo):
    with (ruta/'base_logs/zupt.csv').open() as f:
        origen=int(next(csv.DictReader(f))['sensor_ns'])
    nombre,ventanas,_=ensayos.SESIONES[origen]
    huella=hashlib.sha256(yaml.read_bytes()).hexdigest()[:10]
    calib=cargar_calibracion_imu(ruta=yaml)
    if any(v.shape!=(3,) or not np.isfinite(v).all() for v in calib) or np.any(calib[1]<=0):
        raise ValueError('Calibración inválida')
    referencia='cal436_'+huella
    modos=['cero437_'+huella,'radial437_'+huella]
    archivo='tramo_000/vio_trayectoria.csv'
    print(nombre, ruta, 'YAML',huella)
    if not (ruta/referencia/archivo).exists():
        raise ValueError('Falta el control de 43.6 con este YAML. Comprueba la ruta.')
    for modo in modos:
        if not (ruta/modo/'resumen.json').exists():
            if solo:
                print('Pendiente',modo)
                continue
            if (ruta/modo).exists() or (ruta/(modo+'_logs')).exists():
                raise FileExistsError('Ensayo incompleto. Conserva los archivos con otro nombre.')
            ejecutar(ruta,modo,calib,modo==modos[1])
        with (ruta/(modo+'_inicio.csv')).open() as f:
            for r in csv.DictReader(f):
                print('b_a inicial en m/s²',*[round(float(r[k]),6) for k in ('bx','by','bz')])
        ensayos.informar(ruta,modo,origen,ventanas)
        if modo==modos[0]:
            for suf in ('/'+archivo,'_logs/zupt.csv'):
                ig=(ruta/(modo+suf)).read_bytes()==(ruta/(referencia+suf)).read_bytes()
                print('Control idéntico',suf,ig)
    if solo:
        return
    destino=ruta/f'{nombre}_437_{huella}.zip'
    if not destino.exists():
        with zipfile.ZipFile(destino,'x',zipfile.ZIP_DEFLATED) as z:
            z.write(yaml,'candidata.yaml')
            for m in modos:
                z.write(ruta/(m+'_inicio.csv'),m+'_inicio.csv')
                for p in [ruta/(m+'_logs')/'zupt.csv',*(ruta/m).rglob('*')]:
                    if p.is_file() and p.name in ('zupt.csv','estado.csv','ejecucion.json',
                                                 'resumen.json','vio_trayectoria.csv','huecos.csv'):
                        z.write(p,p.relative_to(ruta))
    print(destino)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rutas',nargs='+',type=Path)
    parser.add_argument('--candidata',required=True,type=Path)
    parser.add_argument('--resumen',action='store_true')
    a=parser.parse_args()
    for ruta in a.rutas:
        procesar(ruta,a.candidata,a.resumen)
