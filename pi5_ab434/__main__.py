"""43.4. Reproducción offline de P07 y P08 con dos votos en cinco imágenes."""
import argparse
import csv
import json
import sys
import zipfile
from collections import deque
from pathlib import Path
from unittest.mock import patch
from pi5_ab43.__main__ import instrumentar, leer
import numpy as np

# Solo para medir estas capturas. Cada número inicia dos segundos de apoyo.
SESIONES = {
    766611270000: ('P07', (15,26,37,46,54,62,69,80,115), 'doble'),
    3258855784000: ('P08', (9,21,35,48,60,70,82,94,117), 'capturar')
}


class Votos:
    """Hace falta un candidato actual y al menos uno en las cuatro fotos previas."""
    def __init__(self):
        self.historial = deque(maxlen=4)

    def paso(self, t, candidato):
        h = self.historial
        # A 10 Hz un hueco de más de 150 ms invalida el historial.
        if h and not 0 < t-h[-1][0] <= 150_000_000:
            h.clear()
        aceptar = candidato and any(v and t-s <= 450_000_000 for s,v in h)
        h.append((t,candidato))
        return bool(aceptar)


def clase_votos(base, tabla):
    class Ensayo(instrumentar(base, tabla, 'base')):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.votos = Votos()

        def nueva_imagen(self,t,gris):
            self.t_actual = int(t)
            return super().nueva_imagen(t,gris)

        def esta_quieto(self):
            # El padre registra el candidato y evita un giro sustitutivo si se veta.
            return self.votos.paso(self.t_actual, super().esta_quieto())
    return Ensayo


def ejecutar(ruta, modo):
    import pi5_v4.__main__ as app
    from pi5_ab433.__main__ import doble
    out = ruta/modo
    logs = ruta/(modo+'_logs')
    if out.exists() or logs.exists():
        raise FileExistsError(f'Revisa la ejecución parcial {modo} antes de repetirla')
    args = ['pi5_ab434','--grabacion',str(ruta),'--cada','1','--inicio','reposo',
            '--ligero','--salida',str(out)]
    with (ruta/'entrada.ab43').open('rb') as raw:
        logs.mkdir()
        with (logs/'zupt.csv').open('x',newline='') as f:
            w = csv.writer(f)
            with (ruta/'base_logs/zupt.csv').open() as g:
                w.writerow(next(csv.reader(g)))
            clase = (doble(app.PipelineV4,w,'capturar') if modo=='control434'
                     else clase_votos(app.PipelineV4,w))
            with patch.object(app,'PipelineV4',clase), patch.object(
                    app,'eventos_grabacion',lambda *_: leer(raw)), patch.object(sys,'argv',args):
                app.main()


def metricas(t,p,ventanas):
    # Distancia XY entre apoyos, cierre 3D local, cierre global y cambio de posición final.
    def centro(mask):
        if mask.sum()<15:
            raise ValueError('Faltan poses en una ventana de medida')
        return np.median(p[mask],axis=0)
    x = np.array([centro((t>=s)&(t<s+2)) for s in ventanas])
    pasos = 100*np.linalg.norm(np.diff(x[:,:2],axis=0),axis=1)
    cierres = 1000*np.linalg.norm(np.diff(x[::2],axis=0),axis=1)
    global_mm = 1000*np.linalg.norm(centro(t>=t[-1]-3)-centro(t<=t[0]+3))
    return np.column_stack((pasos[::2],pasos[1::2],cierres)),global_mm


def informar(ruta,modo,origen,ventanas):
    d=ruta/modo
    j=json.loads((d/'resumen.json').read_text())
    if len(j['arranques'])!=1 or j['estados'].get('reinicios'):
        print(modo,'inválido por reinicio o falta de arranque',j['estados'])
        return
    with (d/'estado.csv').open() as f:
        tiempos={int(r['imu_ns']):(int(r['sensor_ns'])-origen)*1e-9
                 for r in csv.DictReader(f) if r['estado']=='ok'}
    with (d/'tramo_000/vio_trayectoria.csv').open() as f:
        filas=[r for r in csv.reader(f) if r and not r[0].startswith('#')]
    t=np.array([tiempos[int(r[0])] for r in filas])
    p=np.array([r[1:4] for r in filas],float)
    ciclos,total=metricas(t,p,ventanas)
    print(modo,'  ida cm  vuelta cm  cierre mm')
    for i,fila in enumerate(ciclos,1):
        print(i,*(f'{v:9.2f}' for v in fila))
    print('Media / peor / global (mm)',*(round(float(x),2) for x in
          (ciclos[:,2].mean(),ciclos[:,2].max(),total)))
    if origen==3258855784000:
        print('Y (mm) a 100–102 s y 117–119 s',*(round(float(np.median(
              p[(t>=s)&(t<s+2),1])*1000),1) for s in (100,117)))


def procesar(ruta,resumen):
    with (ruta/'base_logs/zupt.csv').open() as f:
        origen=int(next(csv.DictReader(f))['sensor_ns'])
    if origen not in SESIONES:
        raise ValueError('Usa solo P07 y P08 originales')
    nombre,ventanas,doble=SESIONES[origen]
    print(nombre, ruta)
    modos=['base',doble,'control434','votos434']
    for m in modos:
        if not (ruta/m/'resumen.json').exists():
            if resumen or m in modos[:2]:
                print('Falta',m)
                continue
            ejecutar(ruta,m)
        informar(ruta,m,origen,ventanas)
    if resumen:
        return
    # Verifica que la reproducción de doble mantiene los resultados anteriores.
    for rel in ('/tramo_000/vio_trayectoria.csv','_logs/zupt.csv'):
        print('Control idéntico',rel,(ruta/(doble+rel)).read_bytes()==
              (ruta/('control434'+rel)).read_bytes())
    destino=ruta/f'{nombre}_434.zip'
    if not destino.exists():
        with zipfile.ZipFile(destino,'x',zipfile.ZIP_DEFLATED) as z:
            for m in modos:
                for p in [ruta/(m+'_logs')/'zupt.csv',*(ruta/m).rglob('*')]:
                    if p.is_file() and p.name in ('zupt.csv','estado.csv','ejecucion.json',
                             'resumen.json','vio_trayectoria.csv','huecos.csv'):
                        z.write(p,p.relative_to(ruta))
    print(destino)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rutas',nargs='+',type=Path)
    parser.add_argument('--resumen',action='store_true')
    a=parser.parse_args()
    for ruta in a.rutas:
        procesar(ruta,a.resumen)
