"""Ensayo controlado sobre V4. Solo la reproducción permite cambiar ZUPT."""
import argparse
import csv
import os
import shutil
import struct
import sys
import zipfile
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

# Conservamos el orden de entrega a V4, incluso cuando llegan ráfagas IMU.
CAB = struct.Struct("<cq")
IMU = struct.Struct("<6d")
FORMA = (480, 640)
MAGIA = b"AB43-1\n"


def grabar(eventos, f):
    f.write(MAGIA)
    for evento in eventos:
        tipo, t, *datos = evento
        if tipo == "imu":
            f.write(CAB.pack(b"I", t) + IMU.pack(*datos[0], *datos[1]))
        elif tipo == "imagen":
            gris = datos[0]
            if gris.shape != FORMA or gris.dtype != np.uint8:
                raise ValueError("Se requiere gris uint8 de 640 x 480")
            f.write(CAB.pack(b"C", t) + gris.tobytes())
        else:
            raise ValueError(tipo)
        yield evento


def leer(f):
    def bloque(n):
        b = f.read(n)
        if len(b) != n:
            raise ValueError("Captura incompleta")
        return b

    if bloque(len(MAGIA)) != MAGIA:
        raise ValueError("Formato incorrecto")
    while (b := f.read(CAB.size)):
        if len(b) != CAB.size:
            raise ValueError("Cabecera incompleta")
        tipo, t = CAB.unpack(b)
        if tipo == b"I":
            a = np.array(IMU.unpack(bloque(IMU.size)))
            yield "imu", t, a[:3], a[3:]
        elif tipo == b"C":
            yield "imagen", t, np.frombuffer(bloque(480*640), np.uint8).reshape(FORMA).copy()
        else:
            raise ValueError("Tipo desconocido")


def instrumentar(base, tabla, modo):
    class Observado(base):
        def esta_quieto(self):
            # La decisión de referencia sigue en V4. Guardamos el flujo que la explica.
            ds = [np.linalg.norm(uv-self.uv_anterior[i])
                  for i, uv in zip(self.frontend.ids, self.frontend.puntos)
                  if i in self.uv_anterior]
            self.flujo = float(np.median(ds)) if ds else None
            self.reposo_detectado = super().esta_quieto()
            return self.reposo_detectado and modo != "sin_reposo"

        def solo_gira(self, R):
            # Evita que la rama de giro sustituya al reposo deshabilitado.
            if self.reposo_detectado:
                return False, {}
            self.gira, info = super().solo_gira(R)
            return self.gira and modo != "sin_giro", info

        def nueva_imagen(self, t, gris):
            self.gira = self.reposo_detectado = False
            self.flujo = None
            r = super().nueva_imagen(t, gris)
            if r:
                est = r["msckf"]
                info = r.get("giro_puro") or {}
                tabla.writerow([t, r["t_ns"], self.flujo, int(self.reposo_detectado),
                                int(self.gira), int(est.get("quieto", False)),
                                int(est.get("giro_puro", False)), info.get("giro_px"),
                                info.get("resto_px"), info.get("diferencia_grados"),
                                np.linalg.norm(r["v_w"])])
            return r
    return Observado


def empaquetar(ruta):
    # Lista permitida. Vídeo, datos binarios y mapa se quedan en la Raspberry.
    out = ruta / "diagnostico43.zip"
    with zipfile.ZipFile(out, "x", zipfile.ZIP_DEFLATED) as z:
        for p in ruta.rglob("*"):
            if p.is_file() and p.name in {"estado.csv", "huecos.csv", "resumen.json",
                                           "ejecucion.json", "vio_trayectoria.csv", "zupt.csv"}:
                z.write(p, p.relative_to(ruta))
    print("Diagnóstico", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modo", choices=["capturar", "base", "sin_reposo", "sin_giro", "zip"])
    parser.add_argument("ruta", type=Path)
    a = parser.parse_args()
    if a.modo == "zip":
        if not (a.ruta/"capturar"/"estado.csv").exists():
            parser.error("No se encuentra la sesión")
        return empaquetar(a.ruta)
    import pi5_v4.__main__ as app
    vivo = a.modo == "capturar"
    if vivo:
        a.ruta.mkdir(parents=True, exist_ok=False)
        if shutil.disk_usage(a.ruta).free < 1_500_000_000:
            parser.error("Reserva 1,5 GB para el ensayo")
    out = a.ruta/a.modo
    raw = a.ruta/"entrada.ab43"
    with ExitStack() as stack:
        f = stack.enter_context(raw.open("xb" if vivo else "rb"))
        logs = a.ruta/(a.modo+"_logs")
        logs.mkdir()
        tabla = csv.writer(stack.enter_context((logs/"zupt.csv").open("x", newline="")))
        tabla.writerow("sensor_ns imu_ns flujo_px detecta_reposo detecta_giro aplica_reposo aplica_giro giro_px resto_px diferencia_grados rapidez_m_s".split())
        stack.enter_context(patch.object(app, "PipelineV4", instrumentar(app.PipelineV4, tabla, a.modo)))
        if vivo:
            seleccionar = app.seleccionar
            stack.enter_context(patch.object(app, "seleccionar", lambda src, k: grabar(seleccionar(src,k), f)))
            fuente = ["--vivo", "--cada", "2", "--limite", "1200"]
        else:
            # La grabación ya está a 10 Hz. Se conserva toda la IMU.
            stack.enter_context(patch.object(app, "eventos_grabacion", lambda *_: leer(f)))
            fuente = ["--grabacion", str(a.ruta), "--cada", "1"]
        args = ["pi5_ab43", *fuente, "--inicio", "reposo", "--ligero", "--salida", str(out)]
        stack.enter_context(patch.object(sys, "argv", args))
        app.main()


if __name__ == "__main__":
    main()
