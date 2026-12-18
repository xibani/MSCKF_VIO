"""44.3.10 · Medir la contribución local del punto 3D en la grabación P10 original."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from pi5_ab4431.__main__ import tabla
from pi5_ab4432.comun import TRAY, filas_csv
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

from .punto import Sonda

P10 = {
    "trayectoria_sha256": "6e8da625d782dcf33dc937d3bee304d0f431abadc5960acac2ad4c5042adf9ad",
    "decisiones_sha256": "74153738187c66ddf9662d96569f85865a0fddc113eb5f450ec1957a14e43a84",
    "imagenes": 600,
    "poses": 599,
    "td_ns": 11372641,
    "estados": {"degradado": 1, "ok": 599},
}
OBJETIVO = 8906141459641


def analizar(ruta, destino):
    comprobar_destino(destino)
    _, vivo = registro(ruta)
    esperado = {
        "trayectoria_sha256": huella(ruta / TRAY),
        "decisiones_sha256": firma(filas_csv((ruta / "decisiones.csv").read_bytes())),
        "imagenes": vivo["imagenes_sincronizadas"],
        "poses": vivo["poses"],
        "td_ns": vivo["td_ns"],
        "estados": vivo["estados"],
    }
    exigir(esperado, P10)
    with TemporaryDirectory() as tmp:
        out = Path(tmp) / "control"
        res, filas = reproducir(ruta, out, Sonda)
        real = diagnostico(out, res, filas)
        exigir(real, esperado)
        ref = filas_csv((ruta / "estado.csv").read_bytes())
        replay = filas_csv((out / "estado.csv").read_bytes())
        for k in ("sensor_ns", "imu_ns", "estado", "puntos_ventana"):
            if [f[k] for f in ref] != [f[k] for f in replay]:
                raise ValueError(f"El control difiere de P10 en {k}")
        casos = []
        for i, f in enumerate(filas):
            if f["puntos_3d"] == 1:
                if not f.get("copia_verificada"):
                    raise ValueError("Falta un contraste de punto aislado")
                casos.append(
                    {
                        "imagen": i + 1,
                        "t_s": (f["imu_ns"] - filas[0]["imu_ns"]) * 1e-9,
                        **f,
                    }
                )
        principal = next((f for f in casos if f["imu_ns"] == OBJETIVO), None)
        if principal is None:
            raise ValueError("No se encontró el ajuste de referencia de P10")
        tabla(out / "puntos.csv", casos)
        meta = {
            "etapa": "44.3.10",
            "control": real,
            "casos": len(casos),
            "objetivo": principal,
            "metodo": "Comparación local con y sin las observaciones del único punto. Sin propagación del cambio.",
        }
        archivo(
            destino,
            meta,
            {k: out / k for k in ("puntos.csv", "decisiones.csv", "estado.csv")},
        )
        print("Control idéntico a P10. Imágenes con un punto", len(casos))
        print(
            f"Imagen {principal['imagen']} · paso con punto {principal['paso_con_mm']:.3f} mm · sin punto {principal['paso_sin_mm']:.3f} mm · diferencia vectorial {principal['efecto_local_mm']:.3f} mm"
        )
        return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sesion", type=Path)
    p.add_argument("--salida", required=True, type=Path)
    a = p.parse_args()
    try:
        analizar(a.sesion, a.salida)
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        p.exit(1, f"Sin comparación verificada. {exc}\n")
