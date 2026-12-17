"""Empaquetar solo diagnósticos de una ejecución en vivo."""
import argparse
from pathlib import Path
import zipfile


def exportar(ruta):
    salida=ruta/'diagnostico_v5.zip'
    archivos=[ruta/n for n in ('estado.csv','ejecucion.json','resumen.json','huecos.csv')]
    archivos.extend(sorted(ruta.glob('tramo_*/vio_trayectoria.csv')))
    if not all(p.is_file() for p in archivos):
        raise ValueError('Faltan registros. Comprueba que la captura ha terminado.')
    with zipfile.ZipFile(salida,'x',zipfile.ZIP_DEFLATED) as z:
        for p in archivos:
            z.write(p,p.relative_to(ruta))
    return salida


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('ruta',type=Path)
    print(exportar(p.parse_args().ruta))
