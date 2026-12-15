"""Activación reversible para una Raspberry con V3 ya habilitada."""

import argparse
from pathlib import Path
import tempfile
import subprocess
import os
from pi5_v3 import servicio as sv

DESTINO = sv.AJUSTE.with_name("99-vins-v4.conf")
MARCA = "# pi5_v4 etapa 41\n"


def contenido():
    return (
        MARCA
        + "[Service]\nExecStart=\nExecStart="
        + str(sv.PY)
        + " -m pi5_v4 "
        + sv.OPCIONES
        + "\n"
    )


def recargar(modulo):
    sv.admin("systemctl", "daemon-reload")
    if f"-m {modulo} " not in sv.consultar(
        "show", sv.MOTOR, "-p", "ExecStart", "--value"
    ):
        raise RuntimeError("Comprueba los ajustes de vio-pi con systemctl cat vio-pi")
    sv.admin("systemctl", "start", sv.WEB)
    sv.admin("systemctl", "restart", sv.MOTOR)
    sv.comprobar()


def cambiar(v4):
    if not sv.AJUSTE.is_file() or "-m pi5_v3 " not in sv.AJUSTE.read_text():
        raise SystemExit(
            "Falta la configuración de V3. Actívala primero con python -m pi5_v3.servicio activar"
        )
    if DESTINO.exists() and not DESTINO.read_text().startswith(MARCA):
        raise SystemExit("Existe otro ajuste en " + str(DESTINO))
    if not v4:
        if DESTINO.exists():
            sv.admin("rm", "--", DESTINO)
        return recargar("pi5_v3")
    if sv.consultar("show", sv.MOTOR, "-p", "WorkingDirectory", "--value") != str(
        sv.RAIZ
    ):
        raise SystemExit("Comprueba el directorio de vio-pi")
    # Compilar como usuario y comprobar las importaciones antes de tocar systemd.
    subprocess.run([sv.PY, "-m", "pi5_v4.nativo"], check=True)
    subprocess.run(
        [sv.PY, "-m", "pi5_v4", "--help"], check=True, stdout=subprocess.DEVNULL
    )
    with tempfile.TemporaryDirectory() as d:
        ruta = Path(d) / DESTINO.name
        ruta.write_text(contenido())
        sv.admin("install", "-m", "0644", ruta, DESTINO)
    try:
        recargar("pi5_v4")
    except (Exception, SystemExit, KeyboardInterrupt):
        print("No se pudo confirmar V4. Se recupera el arranque V3.")
        sv.admin("rm", "--", DESTINO)
        recargar("pi5_v3")
        raise


if __name__ == "__main__":
    os.chdir(sv.RAIZ)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("accion", choices=["activar", "v3", "estado"])
    accion = p.parse_args().accion
    if accion == "estado":
        print(sv.consultar("show", sv.MOTOR, "-p", "ExecStart", "--value"))
        sv.comprobar()
    elif os.geteuid() == 0:
        raise SystemExit("Ejecuta con el usuario del servicio y sin sudo")
    else:
        cambiar(accion == "activar")
