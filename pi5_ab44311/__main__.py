"""44.3.11 · Una reproducción de P10 con admisión previa de puntos aislados."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pi5_ab4431.__main__ import tabla
from pi5_ab4432.comun import TRAY, filas_csv
from pi5_ab44310.__main__ import OBJETIVO, P10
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

from .admision import Ensayo

# Índices desde 0 y extremo derecho excluido. Apoyos del informe de P10.
APOYOS = [
    (39, 59),
    (153, 173),
    (233, 253),
    (302, 322),
    (384, 388),
    (436, 457),
    (559, 579),
]


def posiciones(filas):
    p = np.asarray([[float(f["p_m_" + k]) for k in "xyz"] for f in filas]) * 1000
    if not np.isfinite(p).all():
        raise ValueError("Posición no finita")
    return p


def medir(p, filas):
    a, b, c, d, e, f, g = np.array([np.median(p[i:j], axis=0) for i, j in APOYOS])
    dist = lambda x: float(np.linalg.norm(x))
    tramos = [dist(x[:2]) for x in (c - b, d - c, f - e, g - f)]
    return {
        "giros_mm": [dist(b - a), dist(e - d)],
        "cierres_mm": [dist(d - b), dist(g - e)],
        "tramos_xy_mm": tramos,
        "mae_600_mm": float(np.mean(np.abs(np.array(tramos) - 600))),
        "zupt_por_apoyo": [sum(int(r["zupt"]) for r in filas[i:j]) for i, j in APOYOS],
    }


def comparar(ref, filas):
    if len(ref) != len(filas) or any(
        int(a[k]) != int(b[k])
        for a, b in zip(ref, filas)
        for k in ("imu_ns", "sensor_ns")
    ):
        raise ValueError("Secuencias temporales distintas")
    p, q = posiciones(ref), posiciones(filas)
    cambios = [i for i, f in enumerate(filas) if f.get("aplazada")]
    inicio = cambios[0] if cambios else len(ref)
    if firma(ref[:inicio]) != firma(filas[:inicio]) or not np.allclose(
        p[:inicio], q[:inicio], atol=1e-7, rtol=0
    ):
        raise ValueError("Diferencia previa a la primera intervención")
    i = next(i for i, f in enumerate(filas) if f["imu_ns"] == OBJETIVO)
    paso = q[i] - q[i - 1]
    # Contraste externo al algoritmo. No se usa para escoger pistas.
    esperado = np.array([0.04662924985196103, 1.6448432732452094, 0.20843038954538917])
    return {
        "primera_imagen_aplazada": inicio + 1 if cambios else None,
        "aplazamientos": len(cambios),
        "objetivo_imagen": i + 1,
        "objetivo_paso_mm": float(np.linalg.norm(paso)),
        "objetivo_xyz_mm": paso.tolist(),
        "coincide_44310": bool(
            inicio == i and np.allclose(paso, esperado, atol=1e-6, rtol=0)
        ),
        "referencia": medir(p, ref),
        "ensayo": medir(q, filas),
    }


def analizar(ruta, destino):
    comprobar_destino(destino)
    _, vivo = registro(ruta)
    ref = filas_csv((ruta / "decisiones.csv").read_bytes())
    original = {
        "trayectoria_sha256": huella(ruta / TRAY),
        "decisiones_sha256": firma(ref),
        "imagenes": vivo["imagenes_sincronizadas"],
        "poses": vivo["poses"],
        "estados": vivo["estados"],
        "td_ns": vivo["td_ns"],
    }
    exigir(original, P10)
    with TemporaryDirectory() as tmp:
        out = Path(tmp) / "ensayo"
        res, filas = reproducir(ruta, out, Ensayo)
        control = diagnostico(out, res, filas)
        exigir(control, {k: original[k] for k in ("imagenes", "td_ns")})
        datos = comparar(ref, filas)
        eventos = [dict(imagen=i + 1, **f) for i, f in enumerate(filas) if "pista" in f]
        tabla(
            out / "admisiones.csv",
            eventos or [{"imagen": "", "pista": "", "aplazada": ""}],
        )
        meta = {
            "etapa": "44.3.11",
            "control_rc3": original,
            "resultado": control,
            "comparacion": datos,
            "estados_identicos": [f["estado"] for f in filas]
            == [x["estado"] for x in filas_csv((ruta / "estado.csv").read_bytes())],
            "intervalos_base_cero_fin_excluido": APOYOS,
        }
        archivo(
            destino,
            meta,
            {
                k: out / k
                for k in (
                    TRAY,
                    "estado.csv",
                    "decisiones.csv",
                    "admisiones.csv",
                    "huecos.csv",
                )
            },
        )
        print(
            "Aplazamientos",
            datos["aplazamientos"],
            "· primera imagen",
            datos["primera_imagen_aplazada"],
        )
        print("Coincide con el ajuste local de 44.3.10", datos["coincide_44310"])
        print("RC3 original", datos["referencia"])
        print("Ensayo", datos["ensayo"])
        return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sesion", type=Path)
    p.add_argument("--salida", required=True, type=Path)
    args = p.parse_args()
    try:
        analizar(args.sesion, args.salida)
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        p.exit(1, f"Sin comparación verificada. {exc}\n")
