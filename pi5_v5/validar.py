"""Compara trayectorias offline. Nunca inicia sensores ni servicios."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def comprobar(a, b):
    def trayectorias(d):
        huellas = {}
        for p in d.glob("tramo_*/vio_trayectoria.csv"):
            datos = p.read_bytes()
            if not datos.strip():
                raise ValueError(f"Trayectoria vacía en {p}")
            huellas[p.parent.name] = hashlib.sha256(datos).digest()
        return huellas

    original = trayectorias(a)
    if not original or original != trayectorias(b):
        raise ValueError(f"Trayectorias ausentes o distintas en {a}. Mantén V4.")
    return len(original)


def validar(ruta, exigir_cero=False):
    yaml = Path(__file__).with_name("imu_piloto.yaml")
    huella = hashlib.sha256(yaml.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:10]
    referencia = ruta / ("cero437_" + huella)
    entrada = ruta / "entrada.ab43"
    if not entrada.is_file():
        raise SystemExit(f"Falta {entrada}. No se acepta una captura parcial.")
    if not referencia.is_dir():
        if exigir_cero or not (ruta / "ejecucion.json").is_file():
            raise SystemExit(f"Falta la referencia {referencia}")
        referencia = ruta
        datos = json.loads((ruta / "ejecucion.json").read_text())
        opciones = datos["opciones"]
        limite = opciones.get("limite")
        n = json.loads((ruta / "resumen.json").read_text())["imagenes_sincronizadas"]
        if (
            not limite
            or n != limite
            or datos.get("error")
            or datos.get("archivo_parcial")
            or not opciones.get("guardar")
            or not opciones.get("ligero")
            or opciones.get("inicio") != "reposo"
            or not datos["calibracion_sha256"].startswith(huella)
        ):
            raise ValueError(
                "Captura incompleta o distinta del perfil ligero de V5 en reposo"
            )
    print("Referencia", referencia, flush=True)
    with TemporaryDirectory() as d:
        salida = Path(d) / "control"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pi5_v5",
                "--ab43",
                str(entrada),
                "--inicio",
                "reposo",
                "--ligero",
                "--sin-mapa",
                "--salida",
                str(salida),
            ],
            check=True,
        )
        original = json.loads((referencia / "resumen.json").read_text())
        control = json.loads((salida / "resumen.json").read_text())
        if exigir_cero and original["imagenes_sincronizadas"] != 1200:
            raise ValueError(f"Se esperaban 1200 imágenes en {referencia}")
        if not original["poses"] or any(
            original[k] != control[k]
            for k in ("imagenes_sincronizadas", "poses", "estados", "td_ns")
        ):
            raise ValueError(f"Recuentos, estados o desfase distintos en {ruta}")
        print(
            ruta,
            comprobar(referencia, salida),
            "tramos con trayectoria idéntica",
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cero437",
        action="store_true",
        help="Exigir la referencia de 1200 imágenes de P07/P08",
    )
    p.add_argument("rutas", nargs="+", type=Path)
    args = p.parse_args()
    for ruta in args.rutas:
        validar(ruta, args.cero437)
