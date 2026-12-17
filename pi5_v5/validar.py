"""Comprueba la equivalencia de trayectorias sin activar servicios."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import argparse
import sys
import subprocess


def comprobar(a,b):
    # Cada segmento conserva su referencia local. Revisar todos los CSV completos.
    def trayectorias(d):
        return {p.parent.name:hashlib.sha256(p.read_bytes()).digest()
                for p in d.glob('tramo_*/vio_trayectoria.csv') if p.stat().st_size>0}
    original=trayectorias(a)
    if not original or original!=trayectorias(b):
        raise ValueError(f'Trayectorias ausentes o distintas en {a}. Mantén V4.')
    return len(original)


def validar(ruta):
    huella=hashlib.sha256(Path(__file__).with_name('imu_piloto.yaml').read_bytes().replace(b'\r\n',b'\n')).hexdigest()[:10]
    # También se puede reproducir una captura de la propia V5.
    referencia=ruta/('cero437_'+huella)
    if not referencia.is_dir() and (ruta/'ejecucion.json').is_file():
        referencia=ruta
    entrada=ruta/'entrada.ab43'
    if not referencia.is_dir() or not entrada.is_file():
        raise SystemExit(f'Falta la grabación o su referencia en {ruta}')
    with TemporaryDirectory() as d:
        salida=Path(d)/'control'
        subprocess.run([sys.executable,'-m','pi5_v5','--ab43',str(entrada),
                        '--inicio','reposo','--ligero','--salida',str(salida)],check=True)
        print(ruta,comprobar(referencia,salida),'tramos con trayectoria idéntica',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('rutas',nargs='+',type=Path)
    for ruta in p.parse_args().rutas:
        validar(ruta)
