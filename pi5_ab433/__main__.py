"""Validación P08. Doble en vivo y V4 original sobre la misma captura."""
import argparse
import csv
import json
import sys
import zipfile
from pathlib import Path
from unittest.mock import patch
from pi5_ab43 import __main__ as ab
import numpy as np

# Guardamos la función original antes de intervenir solo en este proceso.
instrumentar_v4 = ab.instrumentar


def doble(base, tabla, modo):
    """La misma regla de 43.2, sin marcas ni ventanas específicas de P07."""
    class Confirmado(instrumentar_v4(base, tabla, modo)):
        anterior = None

        def nueva_imagen(self, t, gris):
            self.actual = int(t)
            return super().nueva_imagen(t, gris)

        def esta_quieto(self):
            candidato = super().esta_quieto()
            previo = self.anterior
            self.anterior = self.actual if candidato else None
            # El padre mantiene reposo_detectado para impedir la sustitución
            # de un candidato pendiente por una restricción de giro puro.
            return candidato and previo is not None and 0 < self.actual-previo <= 150_000_000

    return Confirmado


def lanzar(ruta, modo):
    # Reutiliza el lector, el visor y los registros de 43.1. Solo la captura
    # utiliza la nueva regla. El replay 'base' conserva el criterio anterior.
    fabrica = doble if modo == 'capturar' else instrumentar_v4
    with patch.object(ab, 'instrumentar', fabrica), patch.object(
            sys, 'argv', ['pi5_ab43', modo, str(ruta)]):
        ab.main()


def resultado(ruta, modo):
    d = ruta / modo
    j = json.loads((d/'resumen.json').read_text())
    with (ruta/(modo+'_logs')/'zupt.csv').open() as f:
        filas = list(csv.DictReader(f))
    print(modo, j['estados'], 'ZUPT reposo', sum(int(r['aplica_reposo']) for r in filas))
    if len(j['arranques']) != 1 or j['estados'].get('reinicios'):
        print('Reinicio o arranque incompleto. Se omite el cierre.')
        return None
    with (d/'tramo_000/vio_trayectoria.csv').open() as f:
        datos = [r for r in csv.reader(f) if r and not r[0].startswith('#')]
    if len(datos)<2:
        print('Sin poses suficientes')
        return None
    t = np.array([int(r[0]) for r in datos],dtype=np.int64)
    s = (t-t[0])*1e-9
    p = np.array([r[1:4] for r in datos],float)
    if s[-1] >= 6:
        delta = np.median(p[s>=s[-1]-3],0)-np.median(p[s<=3],0)
        print('Cierre 3D global (mm)',round(float(np.linalg.norm(delta)*1000),2))
    return t


def comparar(ruta):
    marca = ruta/'capturar_logs'/'p08.json'
    if not marca.exists():
        raise SystemExit('Se requiere una captura nueva de pi5_ab433. Conserva P07.')
    if not (ruta/'base'/'resumen.json').exists():
        if (ruta/'base_logs').exists() or (ruta/'base').exists():
            raise SystemExit('Reproducción parcial. Conserva las carpetas base y base_logs con otros nombres.')
        lanzar(ruta,'base')
    a = resultado(ruta,'capturar')
    b = resultado(ruta,'base')
    if a is not None and b is not None:
        print('Marcas de poses idénticas:',np.array_equal(a,b))
    # No incluir imagen, mapa ni entrada.ab43 en el diagnóstico.
    out = ruta/'diagnostico433.zip'
    if not out.exists():
        with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED) as z:
            for d in ('capturar','base','capturar_logs','base_logs'):
                for p in (ruta/d).rglob('*'):
                    if p.is_file() and p.name in {'p08.json','estado.csv','huecos.csv',
                            'resumen.json','ejecucion.json','vio_trayectoria.csv','zupt.csv'}:
                        z.write(p,p.relative_to(ruta))
    print(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('modo',choices=['capturar','comparar'])
    parser.add_argument('ruta',type=Path)
    a = parser.parse_args()
    if a.modo == 'comparar':
        return comparar(a.ruta)
    if a.ruta.exists():
        parser.error('Usa un directorio nuevo')
    try:
        lanzar(a.ruta,'capturar')
    finally:
        # La aplicación puede terminar con aviso de I2C aun guardando el resumen.
        if (a.ruta/'capturar'/'resumen.json').exists():
            (a.ruta/'capturar_logs'/'p08.json').write_text(json.dumps(
                dict(capturar='doble',base='original',max_intervalo_ms=150)))


if __name__ == '__main__':
    main()
