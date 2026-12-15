"""Etapa 42. Reproducción a cadencia real con vídeo síncrono y asíncrono."""

import os

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"

from collections import Counter
import csv
from contextlib import redirect_stdout
from datetime import datetime
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic_ns, sleep, perf_counter_ns
import cv2
import numpy as np
from apps.pi_vio import eventos_grabacion
from herramientas.grabar_simulacion import guardar_grabacion_sintetica
from pi5_v3.sesion import procesar
from pi5_v3.__main__ import seleccionar
from vio.config import cargar_config
from vio.modelo_camara import cargar_intrinsecos
from vio.pipeline import leer_poses
from .enlace import Enlace, Video
from .motor import PipelineV4
from .nativo import cargar


class Local(Enlace):
    """Ejecuta dibujo y compresión sin abrir puertos ni enviar a la tablet."""

    def __init__(self, cfg, asincrono):
        self.cfg = cfg["vista"]
        self.vivo = self.video = True
        self.pose = self.imagen = self.ultimo = self.tramo_actual = None
        self.contadores = {}
        self.emitidos = self.fotos = self.fallos = 0
        self.worker = Video(self.codificar) if asincrono else None

    def nueva_prueba(self):
        return False

    def enviar(self, *args):
        return True

    def close(self):
        if self.worker:
            self.worker.close()


def eventos_reloj(datos, td, base):
    # La IMU futura se precarga para interpolar. La imagen se entrega a
    # su hora de sensor corregida o inmediatamente si ya vamos retrasados.
    for tipo, t, *resto in datos:
        if tipo == "imagen":
            espera = (base + t + td - monotonic_ns()) * 1e-9
            if espera > 0:
                sleep(espera)
        yield tipo, base + t, *resto


def cronometrar(obj, nombre, tiempos):
    funcion = getattr(obj, nombre)

    def medido(*a, **kw):
        t = perf_counter_ns()
        try:
            return funcion(*a, **kw)
        finally:
            tiempos[nombre] += (perf_counter_ns() - t) * 1e-6

    setattr(obj, nombre, medido)


class Perfil(PipelineV4):
    def preparar(self):
        super().preparar()
        if self.filtro is None or not self.filtro.inicializado:
            return
        v = self.filtro.ventana
        if getattr(v, "perfil_instalado", False):
            return
        v.perfil_instalado = True
        # Solo estas instancias de prueba. Los tres primeros tiempos
        # incluyen también llamadas hechas durante la marginalización.
        for nombre in ("linealizar", "evaluar_coste", "resolver_schur", "optimizar"):
            cronometrar(v.opt, nombre, self.tiempos)
        for nombre in (
            "_marginalizar_antiguo",
            "_descartar_segundo",
            "_triangular_pendientes",
            "_rechazar_atipicos",
        ):
            cronometrar(v, nombre, self.tiempos)

    def nueva_imagen(self, t, gris):
        self.tiempos.clear()
        r = super().nueva_imagen(t, gris)
        self.detalle[t + self.t_d_ns] = dict(self.tiempos)
        return r


def estadisticas(filas, periodo):
    if not filas:
        raise ValueError("Sin muestras en movimiento")
    ms = np.array([float(r["ms"]) for r in filas])
    edad = np.array([float(r["edad_ms"]) for r in filas])
    espera = np.maximum(0, edad - ms)
    n = min(len(edad), max(1, round(1000 / periodo)))
    return dict(
        n=len(ms),
        media_ms=ms.mean(),
        p50_ms=np.median(ms),
        p95_ms=np.percentile(ms, 95),
        fuera_pct=100 * np.mean(ms > periodo),
        edad_p95_ms=np.percentile(edad, 95),
        espera_max_ms=espera.max(),
        espera_final_ms=espera[-1],
        cambio_espera_ms=np.median(espera[-n:]) - np.median(espera[:n]),
    )


def ejecutar(datos, out, cada, asincrono):
    K, dist, tamano = cargar_intrinsecos()
    ext = cargar_config("camara_imu")
    td = int(ext["t_d_ns"])
    R = np.array(ext["R_i_c"]).T
    cfg = {
        n: cargar_config(n)
        for n in ("vio", "frontend", "msckf", "triangulacion", "vins")
    }
    cfg["vio"]["estimador"] = dict(tipo="vins", inicializacion_vins="reposo")
    cfg["frontend"]["deteccion"]["max_puntos"] = 80
    cfg["vins"]["ventana"]["iteraciones_max"] = 2
    detalle = {}

    def crear():
        p = Perfil(K, dist, R, -R @ ext["p_i_c_m"], td, cfg)
        p.detalle = detalle
        p.tiempos = Counter()
        return p

    visor = Local(cfg["vio"], asincrono)
    cv2.setRNGSeed(42)
    base = monotonic_ns()
    try:
        eventos = seleccionar(eventos_reloj(datos, td, base), cada)
        with out.with_suffix(".log").open("x") as log, redirect_stdout(log):
            res = procesar(eventos, crear, tamano, out, enlace=visor, vivo=True)
    finally:
        visor.close()
    if res["estados"].get("reinicios") or visor.fallos or not visor.fotos:
        raise RuntimeError(f"Revisa la sesión {out}")
    with (out / "estado.csv").open() as f:
        filas = [
            r
            for r in csv.DictReader(f)
            if r["estado"] == "ok" and int(r["imu_ns"]) - base >= 3_000_000_000
        ]
    periodo = 1000 * cada / cargar_config("camara")["fps"]
    esperados = [t + td for tipo, t, *_ in seleccionar(datos, cada) if tipo == "imagen"]
    # Un perfil compara los tiempos de la secuencia, sin suponer el FPS configurado.
    if len(esperados) > 1:
        periodo = float(np.median(np.diff(esperados)) * 1e-6)
    resumen = estadisticas(filas, periodo)
    etapas = ("imu_ms", "klt_ms", "estimador_mapa_ms", "visor_ms")
    metodos = sorted({k for d in detalle.values() for k in d})
    tiempos = []
    for r in filas:
        valores = detalle[int(r["imu_ns"])]
        tiempos.append(
            {
                **{k: float(r[k]) for k in etapas},
                **{k: valores.get(k, 0) for k in metodos},
            }
        )
    resumen.update(
        periodo_ms=periodo,
        imagenes=visor.fotos,
        sustituidas=visor.worker.omitidos if visor.worker else 0,
        medias_ms={
            k: float(np.mean([d[k] for d in tiempos])) for k in (*etapas, *metodos)
        },
    )
    with (out / "detalle.csv").open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "ms", "edad_ms", *etapas, *metodos])
        for r, d in zip(filas, tiempos):
            w.writerow(
                [(int(r["imu_ns"]) - base) * 1e-9, r["ms"], r["edad_ms"], *d.values()]
            )
    t, p, rot = leer_poses(out / "tramo_000/vio_trayectoria.csv")
    return resumen, (t - base, p, rot)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cada", type=int, choices=(1, 2), default=1)
    parser.add_argument("--repeticiones", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--salida", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cargar()
    cfg = cargar_config("simulador")["vio"]
    cfg["trayectoria"]["duracion_s"] = 10.0
    K, dist, tamano = cargar_intrinsecos()
    ext = cargar_config("camara_imu")
    with TemporaryDirectory() as d:
        guardar_grabacion_sintetica(
            Path(d),
            cfg,
            K,
            tamano,
            ext,
            np.random.default_rng(cfg["semilla"]),
            dist=dist,
        )
        datos = list(
            eventos_grabacion(Path(d), max(0, int(ext["t_d_ns"])) + 50_000_000)
        )
    raiz = args.salida or Path("datos") / datetime.now().strftime(
        "perfil_42_%Y%m%d_%H%M%S"
    )
    raiz.mkdir(parents=True, exist_ok=False)
    print("Salida", raiz, flush=True)
    ref = None
    resultados = {}
    for i in range(args.repeticiones):
        for modo in (["serie", "hilo"] if i % 2 == 0 else ["hilo", "serie"]):
            nombre = f"{modo}_{i+1}"
            r, poses = ejecutar(datos, raiz / nombre, args.cada, modo == "hilo")
            if ref is None:
                ref = poses
            if not np.array_equal(ref[0], poses[0]):
                raise ValueError("Marcas distintas")
            r["delta_pos_mm"] = float(
                np.linalg.norm(poses[1] - ref[1], axis=1).max() * 1000
            )
            r["delta_R"] = float(np.max(np.abs(poses[2] - ref[2])))
            resultados[nombre] = r
            (raiz / "perfil.json").write_text(
                json.dumps(resultados, indent=2, default=float)
            )
            print(nombre, json.dumps(r, indent=2, default=float), flush=True)
            if r["delta_pos_mm"] > 1 or r["delta_R"] > 1e-3:
                raise ValueError("Trayectorias distintas")


if __name__ == "__main__":
    main()
