"""44.3.3. Desplazamientos lentos, geometría, escala y cierres por ciclo."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from pi5_ab4432.comun import HUELLA, filas_csv, leer_control, publicar, reproducir_rama

from .escala import comparar


def leer_variante(archivo, control):
    with ZipFile(archivo) as z:
        j = json.loads(z.read("resumen.json"))
        if (
            j.get("etapa") != "44.3.2"
            or j.get("variante") != "ZARU"
            or j.get("referencia_sha256") != control["sha"]
            or j.get("calibracion_sha256") != HUELLA
            or j.get("inicio_ns") != control["inicio"]
            or j.get("td_ns") != control["res"]["td_ns"]
            or j.get("imagenes") != control["res"]["imagenes_sincronizadas"]
        ):
            raise ValueError("El ZIP ZARU no pertenece a esta referencia")
        filas = filas_csv(z.read("serie.csv"))
    for fila in filas:
        for k, v in list(fila.items()):
            if v == "":
                del fila[k]
            elif k.endswith("_ns"):
                fila[k] = int(v)
            elif k not in ("estado", "filtro_zaru", "marginalizacion"):
                fila[k] = float(v)
        if abs(fila["t_s"] - (fila["sensor_ns"] - control["inicio"]) * 1e-9) > 1e-7:
            raise ValueError("Tiempo de la variante incoherente")
        if fila["imu_ns"] - fila["sensor_ns"] != control["res"]["td_ns"]:
            raise ValueError("Desfase de la variante incoherente")
    if len([r for r in filas if r["estado"] == "ok"]) != j["poses"]:
        raise ValueError("Faltan poses en el ZIP de la variante")
    return filas, j


def analizar(ruta, destino, zaru=None, solo_csv=False):
    if destino.exists():
        raise FileExistsError(f"Ya existe {destino}. Usa otro nombre.")
    if zaru is not None and not zaru.is_file():
        raise ValueError(f"No se encuentra {zaru}. Omite --zaru para medir solo RC2.")
    if solo_csv:
        with ZipFile(ruta) as z:
            control = leer_control(z.read)
            conf = json.loads(z.read("ejecucion.json"))
            if (
                conf.get("archivo_parcial")
                or conf.get("calibracion_sha256") != HUELLA
                or conf.get("fin") != "normal"
            ):
                raise ValueError("Se necesita el diagnóstico completo de RC2")
        filas = control["serie"]
        meta = {
            "referencia_sha256": control["sha"],
            "modo": "solo_csv",
            "trayectoria_verificada": False,
        }
    else:
        with TemporaryDirectory() as tmp:
            control, filas, meta = reproducir_rama(ruta, Path(tmp) / "control", False)
        meta.update(modo="reproduccion", trayectoria_verificada=True)
        print("Trayectoria RC2 idéntica y estados verificados.", flush=True)
    if not solo_csv:
        meta.update(
            zupt=sum(f["zupt"] for f in filas),
            giro_puro=sum(f["giro_puro"] for f in filas),
        )
    ramas = {"RC2": filas}
    if zaru is not None:
        ramas["ZARU"], var = leer_variante(zaru, control)
        meta.update(
            factores_zaru_usados=var["factores_usados"],
            rumbo_pareado=var["rumbo_pareado"],
        )
    evaluacion, ciclos, pasos = comparar(control, ramas)
    meta.update(etapa="44.3.3", **evaluacion)
    for c in ciclos:
        print(
            f"{c['rama']:5}  ciclo {c['ciclo']}  ida {c['ida_cm']:.2f} cm  vuelta {c['vuelta_cm']:.2f} cm  cierre {c['cierre_mm']:.2f} mm"
        )
    publicar(
        destino,
        meta,
        {
            "ciclos.csv": ciclos,
            "recorridos.csv": pasos,
            "serie.csv": filas,
            "reposos.csv": meta.get("reposos", []),
            "huecos.csv": control["huecos"],
        },
    )
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sesion", type=Path)
    p.add_argument(
        "--zaru", type=Path, help="ZIP opcional de 44.3.2 de la misma sesión"
    )
    p.add_argument(
        "--solo-csv",
        action="store_true",
        help="Usar diagnóstico V5 ZIP sin reproducir AB43",
    )
    p.add_argument("--salida", type=Path, required=True)
    a = p.parse_args()
    try:
        analizar(a.sesion, a.salida, a.zaru, a.solo_csv)
    except (OSError, ValueError, KeyError, BadZipFile) as exc:
        p.exit(1, f"Sin comparación válida. {exc}\n")


if __name__ == "__main__":
    main()
