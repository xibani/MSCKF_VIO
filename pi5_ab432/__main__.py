"""Etapa 43.2. Solo reproducción local de P07, con las decisiones originales registradas."""
import argparse
import csv
import json
import sys
import zipfile
from pathlib import Path
from unittest.mock import patch
from pi5_ab43.__main__ import instrumentar, leer
import numpy as np

# El reloj de sensor identifica esta captura. Solo el ensayo puntual usa marcas manuales.
ORIGEN = 766611270000
PULSOS = {784997837000, 838762794000, 840161939000}
VENTANAS = (15, 26, 37, 46, 54, 62, 69, 80, 115)


def variante(base, tabla, modo):
    class Ensayo(instrumentar(base, tabla, "base")):
        anterior = None

        def nueva_imagen(self, t, gris):
            self.actual = int(t)
            return super().nueva_imagen(t, gris)

        def esta_quieto(self):
            candidato = super().esta_quieto()
            # Se mantiene reposo_detectado incluso si vetamos el factor.
            # El método solo_gira de AB43 evita sustituirlo por otra ZUPT.
            previo = self.anterior
            self.anterior = self.actual if candidato else None
            if modo == "puntual":
                return candidato and self.actual not in PULSOS
            # A 10 Hz se pide confirmación en la foto siguiente, sin saltar huecos.
            return candidato and previo is not None and 0 < self.actual-previo <= 150_000_000
    return Ensayo


def medir(t, p):
    # Posiciones representativas de cada visita, incluso si nunca alcanza 45 cm.
    centros = []
    for s in VENTANAS:
        m = p[(t >= s) & (t < s+2)]
        if len(m) < 15:
            raise ValueError(f"Faltan poses en {s} s")
        centros.append(np.median(m, axis=0))
    x = np.array(centros)
    dist = np.linalg.norm(np.diff(x[:, :2], axis=0), axis=1)*100
    cierre = np.linalg.norm(np.diff(x[::2], axis=0), axis=1)*1000
    return np.column_stack((dist[::2], dist[1::2], cierre))


def resumen(ruta, modo):
    d = ruta/modo
    if not (d/"resumen.json").exists():
        return
    j = json.loads((d/"resumen.json").read_text())
    if len(j['arranques']) != 1 or j['estados'].get('reinicios'):
        print(modo, "No comparar tramos distintos", j['estados'])
        return
    with (d/"estado.csv").open() as f:
        tiempos = {int(r['imu_ns']):(int(r['sensor_ns'])-ORIGEN)*1e-9
                   for r in csv.DictReader(f) if r['estado']=='ok'}
    with (d/"tramo_000/vio_trayectoria.csv").open() as f:
        filas = list(csv.reader(s for s in f if not s.startswith('#') and s.strip()))
    t = np.array([tiempos[int(r[0])] for r in filas])
    p = np.array([r[1:4] for r in filas],float)
    print(modo, "   ida cm   vuelta cm   cierre mm")
    for i, fila in enumerate(medir(t,p),1):
        print(i, *(f"{v:10.2f}" for v in fila))
    print("Cierre global mm", round(1000*np.linalg.norm(
        np.median(p[t>=t[-1]-3],0)-np.median(p[t<t[0]+3],0)),2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ruta',type=Path)
    parser.add_argument('--resumen',action='store_true')
    a = parser.parse_args()
    ruta = a.ruta
    with (ruta/'base_logs/zupt.csv').open() as f:
        registros = list(csv.DictReader(f))
    if int(registros[0]['sensor_ns']) != ORIGEN or not PULSOS.issubset(
            {int(r['sensor_ns']) for r in registros if r['aplica_reposo']=='1'}):
        parser.error('Este análisis usa las ventanas de la P07 original.')
    modos = ['base','sin_giro','puntual','doble']
    for modo in modos:
        if modo in modos[2:] and not a.resumen and not (ruta/modo/'resumen.json').exists():
            import pi5_v4.__main__ as app
            logs = ruta/(modo+'_logs')
            out = ruta/modo
            if logs.exists() or out.exists():
                parser.error(f"Revisa el ensayo incompleto {modo}. No se sobrescribe.")
            args = ['pi5_ab432','--grabacion',str(ruta),'--cada','1','--ligero',
                    '--inicio','reposo','--salida',str(out)]
            with (ruta/'entrada.ab43').open('rb') as raw:
                logs.mkdir()
                with (logs/'zupt.csv').open('x',newline='') as f:
                    w = csv.writer(f)
                    w.writerow(registros[0].keys())
                    clase = variante(app.PipelineV4,w,modo)
                    with patch.object(app,'PipelineV4',clase), patch.object(
                            app,'eventos_grabacion',lambda *_: leer(raw)), patch.object(sys,'argv',args):
                        app.main()
        resumen(ruta,modo)
    if not a.resumen:
        destino = ruta/'diagnostico432.zip'
        if not destino.exists():
            with zipfile.ZipFile(destino,'x',zipfile.ZIP_DEFLATED) as z:
                for m in modos:
                    for p in [ruta/(m+'_logs')/'zupt.csv',*(ruta/m).rglob('*')]:
                        if p.is_file() and p.name in ('zupt.csv','estado.csv','resumen.json',
                                'ejecucion.json','huecos.csv','vio_trayectoria.csv'):
                            z.write(p,p.relative_to(ruta))
        print(destino)


if __name__ == '__main__':
    main()
