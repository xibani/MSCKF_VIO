"""44.3.8 · Verificar la candidata contra las huellas de 44.3.7 sin cámara."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from pi5_ab4431.__main__ import HUELLA
from pi5_ab4434.ensayo import leer_referencia

from . import VERSION
from .comun import archivo, comprobar_destino, diagnostico, exigir, reproducir


def verificar(ruta, destino):
    comprobar_destino(destino)
    c = leer_referencia(ruta)
    banco = json.loads(Path(__file__).with_name("controles.json").read_text())
    control = banco.get(str(c["inicio"]))
    if (
        not control
        or control["referencia_sha256"] != c["sha"]
        or control["calibracion_sha256"] != HUELLA
    ):
        raise ValueError("La referencia no coincide con P07, P08 o P09 de 44.3.7")
    print("Referencia de 44.3.7", control["prueba"], flush=True)
    with TemporaryDirectory() as tmp:
        out = Path(tmp) / "candidata"
        res, filas = reproducir(ruta, out)
        actual = diagnostico(out, res, filas)
        ref = control["esperado"]
        igual = actual == ref
        datos = {
            "version": VERSION,
            "etapa": "44.3.8",
            "prueba": control["prueba"],
            "coincide": igual,
            "esperado": ref,
            "observado": actual,
            "tiempos_offline": res,
        }
        archivo(
            destino,
            datos,
            {
                "decisiones.csv": out / "decisiones.csv",
                "estado.csv": out / "estado.csv",
            },
        )
        exigir(actual, ref)
    print("APTA · trayectoria y decisiones idénticas a 44.3.7")
    return datos


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sesion", type=Path)
    p.add_argument("--salida", required=True, type=Path)
    a = p.parse_args()
    try:
        verificar(a.sesion, a.salida)
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        p.exit(1, f"Sin equivalencia verificada. {exc}\n")
