"""Activar o restaurar el arranque en systemd, sin cambiar Git ni las unidades existentes."""

import argparse
import pwd
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from urllib.request import urlopen

RAIZ = Path(__file__).resolve().parents[1]
PY = RAIZ / ".venv-rpi/bin/python"
BASE = Path("/etc/systemd/system")
MOTOR = "vio-pi.service"
WEB = "vio-visor-web.service"
UNIDADES = (WEB, MOTOR)
AJUSTE = BASE / MOTOR.replace(".service", ".service.d") / "99-pi5-v3.conf"
USUARIO = pwd.getpwuid(os.getuid()).pw_name
MARCA = "# pi5_v3 gestionado "
OPCIONES = "--vivo --inicio reposo --ligero --cada 2"


def consultar(*args):
    return subprocess.check_output(["systemctl", *args], text=True).strip()


def admin(*args):
    subprocess.run(["sudo", *map(str, args)], check=True)


def estado():
    return {
        u: consultar("show", u, "-p", "UnitFileState", "--value") or "ausente"
        for u in UNIDADES
    }


def generar(previo, modulo):
    """Si falta una unidad, instalar solo la que falta. Si existe, usar un drop-in."""
    if modulo not in ("pi5_v3", "pi5_visor"):
        raise ValueError(modulo)
    marca = MARCA + json.dumps(previo, sort_keys=True) + "\n"
    ajustes = f"""[Unit]
Wants={WEB}
After={WEB}

[Service]
ExecStart=
ExecStart={PY} -m {modulo} {OPCIONES}
Environment=OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
Restart=on-failure
RestartSec=5
KillMode=mixed
TimeoutStopSec=20
"""
    archivos = {AJUSTE: marca + ajustes}
    for u in UNIDADES:
        if previo[u] != "ausente":
            continue
        comando = "apps.visor_web" if u == WEB else modulo + " " + OPCIONES
        archivos[BASE / u] = marca + f"""[Unit]
Description=VINS Raspberry Pi {u}

[Service]
User={USUARIO}
WorkingDirectory={RAIZ}
ExecStart={PY} -m {comando}
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
"""
    return archivos


def leer_previo():
    first = AJUSTE.read_text().splitlines()[0]
    if not first.startswith(MARCA):
        raise SystemExit("Existe un ajuste ajeno en " + str(AJUSTE))
    previo = json.loads(first[len(MARCA) :])
    if set(previo) != set(UNIDADES) or not set(previo.values()) <= {
        "ausente",
        "enabled",
        "disabled",
    }:
        raise SystemExit("Estado anterior desconocido")
    return previo


def instalar(modulo):
    if not re.fullmatch(r"[a-zA-Z0-9_./-]+", str(RAIZ)) or not re.fullmatch(
        r"[a-zA-Z0-9_-]+", USUARIO
    ):
        raise SystemExit("Ruta o usuario incompatible")
    if not PY.is_file():
        raise SystemExit("Falta " + str(PY))
    subprocess.run([PY, "-c", "import picamera2, smbus2, apps.visor_web"], check=True)
    subprocess.run([PY, "-m", modulo, "--help"], stdout=subprocess.DEVNULL, check=True)
    actual = estado()
    if not set(actual.values()) <= {"ausente", "enabled", "disabled"}:
        raise SystemExit(f"Revisa el estado de las unidades {actual}")
    previo = leer_previo() if AJUSTE.exists() else actual
    for u in UNIDADES:
        if actual[u] != "ausente":
            for k, esperado in (("WorkingDirectory", str(RAIZ)), ("User", USUARIO)):
                if consultar("show", u, "-p", k, "--value") != esperado:
                    raise SystemExit(f"Revisa {k} en {u}. Se esperaba {esperado}")
    archivos = generar(previo, modulo)
    for ruta in archivos:
        if ruta != AJUSTE and ruta.exists() and not ruta.read_text().startswith(MARCA):
            raise SystemExit(f"No se reemplaza {ruta}")
    with tempfile.TemporaryDirectory() as d:
        for ruta, contenido in archivos.items():
            if ruta != AJUSTE and ruta.exists():
                continue
            origen = Path(d) / ruta.name
            origen.write_text(contenido)
            admin("install", "-D", "-m", "0644", origen, ruta)
    admin("systemctl", "daemon-reload")
    admin("systemctl", "enable", *UNIDADES)
    admin("systemctl", "start", WEB)
    admin("systemctl", "restart", MOTOR)
    if f"-m {modulo} " not in consultar("show", MOTOR, "-p", "ExecStart", "--value"):
        raise SystemExit("Otro ajuste tiene prioridad. Revisa systemctl cat vio-pi")
    comprobar()


def comprobar():
    """Verificar datos nuevos, no solo el estado active o una foto antigua."""
    print(estado(), flush=True)
    print(
        "Deja la Pi quieta. Comprobando vídeo y poses durante un máximo de 40 s.",
        flush=True,
    )
    fin = time.monotonic() + 40
    anterior = None
    while time.monotonic() < fin:
        try:
            with urlopen("http://127.0.0.1:8000/eventos", timeout=2) as f:
                dato = json.loads(f.readline().decode().split("data: ", 1)[1])
            if anterior and flujo(anterior, dato):
                print(
                    "Vídeo y posición activos. Abre el visor habitual en el puerto 8000."
                )
                return
            anterior = dato
        except (OSError, ValueError, IndexError):
            pass
        time.sleep(1)
    raise SystemExit(
        "No se confirmó el flujo. El arranque sigue configurado. Revisa journalctl -u vio-pi -u vio-visor-web -n 50"
    )


def flujo(a, b):
    return (
        b["p"] is not None
        and b["sin_datos_s"] is not None
        and b["sin_datos_s"] < 1
        and b["recibidos"] > a["recibidos"]
        and b["imagenes"] > a["imagenes"]
    )


def restaurar():
    previo = leer_previo()
    admin("systemctl", "stop", MOTOR)
    for u, modo in previo.items():
        if modo != "enabled":
            admin("systemctl", "disable", u)
        if modo == "ausente":
            admin("systemctl", "stop", u)
            ruta = BASE / u
            if ruta.exists() and ruta.read_text().startswith(MARCA):
                admin("rm", "--", ruta)
    admin("rm", "--", AJUSTE)
    admin("systemctl", "daemon-reload")
    print("Configuración anterior restaurada. Captura detenida.")


if __name__ == "__main__":
    os.chdir(RAIZ)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("accion", choices=["activar", "v2", "estado", "restaurar"])
    accion = p.parse_args().accion
    if accion == "estado":
        comprobar()
    elif os.geteuid() == 0:
        raise SystemExit(
            "Ejecuta con tu usuario habitual. El programa solicita sudo cuando corresponde."
        )
    elif accion == "restaurar":
        restaurar()
    else:
        instalar("pi5_v3" if accion == "activar" else "pi5_visor")
