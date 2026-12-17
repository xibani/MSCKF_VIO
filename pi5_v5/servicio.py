"""Activación opcional sobre V4. Solo administra un archivo propio de systemd."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile
from pi5_v4 import servicio as v4
from pi5_v3 import servicio as sv

DESTINO = v4.DESTINO.with_name('99-vins-v5.conf')
MARCA = '# pi5_v5 etapa 44\n'


def contenido():
    return MARCA+'[Service]\nExecStart=\nExecStart='+str(sv.PY)+' -m pi5_v5 --vivo --inicio reposo --ligero\n'


def comando():
    return sv.consultar('show',sv.MOTOR,'-p','ExecStart','--value')


def cambiar(activar):
    if DESTINO.is_symlink() or (DESTINO.exists() and DESTINO.read_text()!=contenido()):
        raise SystemExit('Hay otro ajuste en '+str(DESTINO))
    if not v4.DESTINO.is_file() or not v4.DESTINO.read_text().startswith(v4.MARCA):
        raise SystemExit('Se requiere el ajuste gestionado de V4 para poder restaurarlo.')
    if not activar:
        if DESTINO.exists():
            sv.admin('rm','--',DESTINO)
        return v4.recargar('pi5_v4')
    if DESTINO.exists():
        if '-m pi5_v5 ' not in comando():
            raise SystemExit('Revisa systemctl cat vio-pi antes de continuar')
        return sv.comprobar()
    if '-m pi5_v4 ' not in comando() or sv.consultar(
            'show',sv.MOTOR,'-p','WorkingDirectory','--value')!=str(sv.RAIZ):
        raise SystemExit('Se requiere V4 como motor actual en este proyecto')
    subprocess.run([sv.PY,'-m','pi5_v5','--help'],check=True,stdout=subprocess.DEVNULL)
    subprocess.run([sv.PY,'-m','pi5_v4.nativo'],check=True)
    with tempfile.TemporaryDirectory() as d:
        src=Path(d)/DESTINO.name
        src.write_text(contenido())
        sv.admin('install','-m','0644',src,DESTINO)
    try:
        # Verifica ExecStart y recibe vídeo y poses recientes del visor.
        v4.recargar('pi5_v5')
    except (Exception,SystemExit,KeyboardInterrupt):
        print('V5 sin confirmar. Restaurando V4.')
        sv.admin('rm','--',DESTINO)
        v4.recargar('pi5_v4')
        raise


if __name__=='__main__':
    os.chdir(sv.RAIZ)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('accion',choices=['activar','estado','v4'])
    accion=p.parse_args().accion
    if accion=='estado':
        print(comando())
        sv.comprobar()
    elif os.geteuid()==0:
        raise SystemExit('Ejecuta como usuario habitual, sin sudo inicial')
    else:
        cambiar(accion=='activar')
