"""Supervisor independiente para P09 en Linux. No modifica la V4 ni el estimador."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess as sp
import sys
import time

# A 640x480 el primer fotograma gris ocupa 307200 bytes.
UMBRAL = 640*480
LIMITE = 1200


def tamano(ruta):
    try:
        return (ruta/'entrada.ab43').stat().st_size
    except FileNotFoundError:
        return 0


def enviar(grupo, sig):
    try:
        os.killpg(grupo,sig)
    except ProcessLookupError:
        return False
    return True


def cerrar(p, gracia=8):
    # El hijo está en una sesión propia. Primero se pide el cierre normal
    # solo al proceso principal para que pueda finalizar los CSV y parar la IMU.
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=gracia)
        except sp.TimeoutExpired:
            pass
    if enviar(p.pid,0):
        print('Cerrando procesos restantes del ensayo',flush=True)
        enviar(p.pid,signal.SIGTERM)
        time.sleep(min(1,gracia))
        p.poll()
        if enviar(p.pid,0):
            enviar(p.pid,signal.SIGKILL)
    p.wait(timeout=4)


def vigilar(cmd,ruta,cancelado,inicio=25,pausa=15,gracia=8):
    # La cámara puede bloquearse en una llamada nativa. El supervisor nunca
    # importa Picamera2 y sigue respondiendo aunque se bloquee el hilo productor.
    p=sp.Popen(cmd,start_new_session=True)
    ultimo=time.monotonic()
    previo=0
    try:
        while p.poll() is None:
            if cancelado():
                return 'cancelado'
            n=tamano(ruta)
            if n>previo and n>=UMBRAL:
                ultimo=time.monotonic()
                previo=n
            if time.monotonic()-ultimo > (pausa if previo else inicio):
                return 'interrumpida' if previo else 'sin_inicio'
            time.sleep(.2)
        return 'cancelado' if cancelado() else 'fin'
    finally:
        cerrar(p,gracia)


def completa(ruta):
    try:
        j=json.loads((ruta/'resumen.json').read_text())
        return (j['imagenes_sincronizadas']==LIMITE and j['poses']>0
                and tamano(ruta)>=UMBRAL*LIMITE and (ruta/'ejecucion.json').is_file())
    except (OSError,ValueError,KeyError,TypeError):
        return False


def capturar(destino,cancelado):
    for i in range(2):
        if cancelado():
            return 130
        if destino.exists():
            raise SystemExit('La salida ya existe. Usa una carpeta nueva.')
        print('Intento',i+1,'de 2. Espera al primer estado ok.',flush=True)
        cmd=[sys.executable,'-u','-m','pi5_v5','--vivo','--inicio','reposo',
             '--ligero','--guardar','--limite',str(LIMITE),'--salida',str(destino)]
        estado=vigilar(cmd,destino,cancelado)
        if cancelado() or estado=='cancelado':
            print('Cancelado. No se repite el ensayo.')
            return 130
        if estado=='fin' and completa(destino):
            cuentas=json.loads((destino/'ejecucion.json').read_text())['contadores']
            print('Captura completa en',destino,'Contadores:',cuentas)
            return 1 if any(cuentas.values()) else 0
        # Solo se repite una espera inicial bloqueada. Un fallo de configuración,
        # una interrupción o una captura con datos requieren revisión.
        if estado!='sin_inicio' or i or tamano(destino)>=UMBRAL or not destino.is_dir():
            print('Captura pendiente de revisión:',estado,destino)
            return 1
        copia=destino.with_name(destino.name+'_sin_inicio')
        if copia.exists():
            raise SystemExit('Ya existe '+str(copia))
        destino.rename(copia)
        print('Sin primer fotograma en 25 s. Se conserva',copia,'y se reintenta en 5 s.',flush=True)
        time.sleep(5)


def sesion(destino,cancelado):
    estado=sp.check_output(['systemctl','show','vio-pi','-p','ActiveState','--value'],text=True).strip()
    if estado not in ('active','inactive'):
        raise SystemExit('Revisa vio-pi antes de iniciar: '+estado)
    restaurar=estado=='active'
    if restaurar:
        sp.run(['sudo','-v'],check=True)
    try:
        if restaurar:
            sp.run(['sudo','systemctl','stop','vio-pi'],check=True)
        # Pausa de cortesía tras liberar la cámara. No presupone la causa del fallo.
        time.sleep(3)
        return capturar(destino,cancelado)
    finally:
        if restaurar:
            print('Restaurando vio-pi...',flush=True)
            sp.run(['sudo','systemctl','start','vio-pi'],check=True)
            sp.run(['systemctl','is-active','vio-pi','vio-visor-web'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destino',type=Path)
    ruta=parser.parse_args().destino
    if ruta.exists():
        parser.error('Usa un destino nuevo')
    ruta.parent.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(ruta.parent).free<1500000000:
        parser.error('Reserva al menos 1,5 GB de espacio')
    sp.run([sys.executable,'-m','pi5_v5','--help'],check=True,stdout=sp.DEVNULL)
    parar=False
    def cancelar(*_):
        nonlocal parar
        parar=True
    # No interrumpir el finally durante una cancelación repetida.
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,cancelar)
    return sesion(ruta,lambda:parar)


if __name__=='__main__':
    sys.exit(main())
