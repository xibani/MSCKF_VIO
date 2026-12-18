"""44.3.9 · Una reproducción de P10. Por defecto validar RC3, con --rc2 medir el control."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from pi5_ab4431.__main__ import HUELLA
from pi5_ab4432.comun import TRAY, filas_csv

from . import VERSION
from .comun import (
    archivo,
    comprobar_destino,
    diagnostico,
    exigir,
    firma,
    huella,
    reproducir,
)
from .motor import Candidata


def registro(ruta):
    j = json.loads((ruta / "ejecucion.json").read_text())
    res = json.loads((ruta / "resumen.json").read_text())
    o = j["opciones"]
    if (
        j["algoritmo"] != VERSION
        or j["calibracion_sha256"] != HUELLA
        or j["error"]
        or j["fin"] != "normal"
        or j["archivo_parcial"]
        or j["contadores"].get("perdidas", 0)
        or not o["guardar"]
        or not o["vivo"]
        or o["inicio"] != "reposo"
        or not o["ligero"]
        or not o["sin_mapa"]
        or o["limite"] != res["imagenes_sincronizadas"]
        or not res["poses"]
        or len(res["arranques"]) != 1
        or res["estados"].get("reinicios")
        or len(list(ruta.glob("tramo_*/vio_trayectoria.csv"))) != 1
    ):
        raise ValueError("Se necesita una grabación RC3 completa de un solo tramo")
    return j, res


def validar(ruta, destino, rc2=False):
    comprobar_destino(destino)
    j, res = registro(ruta)
    clase = Candidata
    if rc2:
        from pi5_ab4432.motor import Diagnostico

        clase = Diagnostico
    with TemporaryDirectory() as tmp:
        out = Path(tmp) / "reproduccion"
        control, filas = reproducir(ruta, out, clase)
        vivo = filas_csv((ruta / "estado.csv").read_bytes())
        nuevo = filas_csv((out / "estado.csv").read_bytes())

        def reloj(estados):
            return [(e["sensor_ns"], e["imu_ns"]) for e in estados]

        if reloj(vivo) != reloj(nuevo):
            raise ValueError("Secuencias de imagen o IMU distintas")
        datos = {
            "etapa": "44.3.9",
            "version_vivo": VERSION,
            "reproduccion": "RC2" if rc2 else "RC3",
            "vivo": res,
            "offline": control,
            "contadores": j["contadores"],
            "trayectoria_vivo_sha256": huella(ruta / TRAY),
            "trayectoria_offline_sha256": huella(out / TRAY),
            "calibracion_sha256": j["calibracion_sha256"],
        }
        archivos = {
            "offline/" + p: out / p
            for p in (TRAY, "estado.csv", "decisiones.csv", "huecos.csv")
        }
        if not rc2:
            observados = diagnostico(out, control, filas)
            referencia = {k: res[k] for k in ("estados", "poses", "td_ns")}
            referencia.update(
                imagenes=res["imagenes_sincronizadas"],
                trayectoria_sha256=datos["trayectoria_vivo_sha256"],
                decisiones_sha256=firma(
                    filas_csv((ruta / "decisiones.csv").read_bytes())
                ),
            )
            iguales = [e["estado"] for e in vivo] == [e["estado"] for e in nuevo]
            datos.update(
                observado=observados,
                esperado=referencia,
                estados_identicos=iguales,
                coincide=iguales
                and all(observados[k] == v for k, v in referencia.items()),
            )
            archivos.update(
                {
                    "vivo/" + p: ruta / p
                    for p in (TRAY, "estado.csv", "decisiones.csv", "huecos.csv")
                }
            )
        archivo(destino, datos, archivos)
        if not rc2:
            exigir(observados, referencia)
            if not iguales:
                raise ValueError("Diferencias en estados por imagen")
            print("RC3 · trayectoria y decisiones idénticas a la captura")
        else:
            print("RC2 · control sobre la misma secuencia de cámara e IMU")
        if j["contadores"].get("errores_i2c", 0):
            print(
                "Aviso I2C en el original. Revisar huecos y calidad antes de aceptar."
            )
        return datos


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sesion", type=Path)
    p.add_argument("--salida", required=True, type=Path)
    p.add_argument(
        "--rc2",
        action="store_true",
        help="Reproducir solo RC2 para comparar con la captura RC3",
    )
    a = p.parse_args()
    try:
        validar(a.sesion, a.salida, a.rc2)
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        p.exit(1, f"Sin validación. {exc}\n")
