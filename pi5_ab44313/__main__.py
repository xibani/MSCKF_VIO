"""44.3.13 · Separar propagación, ajuste y sensibilidad local al giro en P10."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pi5_ab4431.__main__ import tabla
from pi5_ab4432.comun import TRAY, filas_csv
from pi5_ab44310.__main__ import P10
from pi5_ab44311.__main__ import APOYOS
from pi5_rc3.comun import (
    archivo,
    comprobar_destino,
    diagnostico,
    exigir,
    firma,
    huella,
    reproducir,
)
from pi5_rc3.validar import registro

from .sonda import Sonda

REFERENCIA = {
    "trayectoria_sha256": "9a306adbd502a37938d2ebbae62a3eabdbbbc0f5523b546ac8d60dfaad4f3de6",
    "decisiones_sha256": "74b33ce9cbb53f4b77e9fba85120b35f64900f5dfec0b030066f8d90c95a6153",
    "imagenes": 600,
    "poses": 599,
    "estados": {"degradado": 1, "ok": 599},
    "td_ns": 11372641,
    "giros": 73,
    "atenuados": 11,
    "bloques_verticales": 10,
}


def matriz(filas, campo):
    return np.array([[f[campo + "_" + k] for k in "xyz"] for f in filas], float)


def verificar(filas):
    dt = np.diff(np.asarray([f["imu_ns"] for f in filas], dtype=np.int64)) * 1e-9
    if not (dt > 0).all() or not np.allclose(
        dt, [f["dt_s"] for f in filas[1:]], rtol=0, atol=1e-8
    ):
        raise ValueError("Intervalo temporal incorrecto")
    for k, p, a in [
        ("p_m", "dp_pred_m", "dp_ajuste_m"),
        ("v_m_s", "dv_pred_m_s", "dv_ajuste_m_s"),
    ]:
        cambio = np.diff(matriz(filas, k), axis=0)
        if not np.isfinite(cambio).all() or not np.allclose(
            cambio, matriz(filas[1:], p) + matriz(filas[1:], a), rtol=0, atol=1e-9
        ):
            raise ValueError("No se reconstruye " + k)
    for i, f in enumerate(filas[1:], 1):
        if f["n_giro_activos"] + f["n_reposo_activos"] != f["factores_v0"]:
            raise ValueError("Recuento incompleto de factores")
        if f["n_giro_activos"] and not f.get("copia_verificada"):
            raise ValueError("Falta copia de control")
        if filas[i - 1]["giro_puro"] and str(i) not in f["imagenes_giro"].split():
            raise ValueError("Falta la restricción de giro anterior")


def trayectos(filas, apoyos):
    pos = matriz(filas, "p_m") * 1000
    centros = np.array([np.median(pos[a:b], axis=0) for a, b in apoyos])
    salida = []
    for n, k in enumerate([1, 2, 4, 5]):
        i, j = [(a + b - 1) // 2 for a, b in apoyos[k : k + 2]]
        if not (0 <= i < j < len(filas)) or any(
            x["estado"] != "ok" for x in filas[i : j + 1]
        ):
            raise ValueError("Tramo sin cobertura de poses")
        delta = centros[k + 1, :2] - centros[k, :2]
        longitud = float(np.linalg.norm(delta))
        if not np.isfinite(longitud) or longitud < 1e-6:
            raise ValueError("Dirección de avance indefinida")
        u = delta / longitud
        pasos = filas[i + 1 : j + 1]
        pred, aj = [
            float(matriz(pasos, p)[:, :2].sum(axis=0) @ u * 1000)
            for p in ("dp_pred_m", "dp_ajuste_m")
        ]
        borde = longitud - float((pos[j, :2] - pos[i, :2]) @ u)
        if abs(pred + aj + borde - longitud) > 1e-5:
            raise ValueError("Descomposición de longitud incorrecta")
        locales = [x for x in pasos if x.get("copia_verificada")]
        pico = max(locales, key=lambda f: f["efecto_local_mm"], default=None)
        salida.append(
            {
                "ciclo": 1 + n // 2,
                "sentido": "vuelta" if n % 2 else "ida",
                "desde_imagen": i + 1,
                "hasta_imagen": j + 1,
                "distancia_mm": longitud,
                "pred_mm": pred,
                "ajuste_mm": aj,
                "borde_mediana_mm": borde,
                "ventanas_con_giro": len(locales),
                "pico_local_mm": pico["efecto_local_mm"] if pico else None,
                "imagen_pico": pico["imagen"] if pico else None,
            }
        )
    return salida


def analizar(ruta, destino):
    comprobar_destino(destino)
    _, vivo = registro(ruta)
    ref = filas_csv((ruta / "decisiones.csv").read_bytes())
    exigir(
        {
            "trayectoria_sha256": huella(ruta / TRAY),
            "decisiones_sha256": firma(ref),
            "imagenes": vivo["imagenes_sincronizadas"],
            "poses": vivo["poses"],
            "estados": vivo["estados"],
            "td_ns": vivo["td_ns"],
        },
        P10,
    )
    with TemporaryDirectory() as tmp:
        out = Path(tmp) / "control"
        res, filas = reproducir(ruta, out, Sonda)
        real = diagnostico(out, res, filas)
        exigir(real, REFERENCIA)
        if [(int(f["sensor_ns"]), int(f["imu_ns"])) for f in ref] != [
            (f["sensor_ns"], f["imu_ns"]) for f in filas
        ]:
            raise ValueError("Relojes distintos")
        verificar(filas)
        tramos = trayectos(filas, APOYOS)
        tabla(out / "tramos.csv", tramos)
        meta = {
            "etapa": "44.3.13",
            "control_44311": real,
            "copias_verificadas": sum(f.get("copia_verificada", 0) for f in filas),
            "trayectos": tramos,
        }
        archivo(
            destino,
            meta,
            {
                k: out / k
                for k in (
                    "tramos.csv",
                    "decisiones.csv",
                    "estado.csv",
                    "huecos.csv",
                    TRAY,
                )
            },
        )
        print(
            "P10 · trayectoria y decisiones idénticas a 44.3.11 · copias verificadas",
            meta["copias_verificadas"],
        )
        for x in tramos:
            print(
                x["ciclo"],
                x["sentido"],
                "· predicción, ajuste y borde en mm",
                *(round(x[k], 3) for k in ("pred_mm", "ajuste_mm", "borde_mediana_mm")),
            )
        return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sesion", type=Path)
    p.add_argument("--salida", required=True, type=Path)
    a = p.parse_args()
    try:
        analizar(a.sesion, a.salida)
    except (ValueError, RuntimeError, KeyError, OSError) as exc:
        p.exit(1, f"Sin diagnóstico validado. {exc}\n")
