"""Diagnóstico en reposo. Captura una vez y compara dos inicios sobre los mismos datos."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import csv
import json
from contextlib import closing
from pathlib import Path
import cv2
import numpy as np
from apps.pi_vio import eventos_en_vivo
from captura import proceso_imu, reloj
from pi5_vins.sesion import sincronizar
from vio.config import cargar_config
from vio.constantes import G
from vio.calibracion_imu import cargar_calibracion_imu, corregir_acelerometro
from vio.modelo_camara import cargar_intrinsecos
from vio.pipeline import PipelineVio


def recortar(muestras, segundos):
    """Usar los últimos 2 s de reposo antes de la foto, más una muestra.

    La penúltima muestra debe permitir inicializar el filtro. La última está
    en el instante de la imagen y debe quedar por delante del filtro.
    Si falta historia se devuelve todo y el arranque normal continúa.
    """
    if len(muestras) < 3:
        return muestras
    limite = muestras[-2][0] - round(segundos * 1e9)
    i = int(np.searchsorted([m[0] for m in muestras], limite, side="right"))
    return muestras[max(0, i-1):]


def comparar(pares, crear):
    salida = {}
    for modo in ("original", "alineado"):
        pipe = crear()
        dur = pipe.cfgs["vio"]["inicializacion"]["t_reposo_s"]
        filas = []
        inicio = None
        for t, (muestras, gris) in pares:
            if modo == "alineado" and inicio is None and not pipe.reposo:
                muestras = recortar(muestras, dur)
            for m in muestras:
                pipe.nueva_imu(*m)
                if inicio is None and pipe.filtro is not None:
                    inicio = int(pipe.filtro.t_ns)
            r = pipe.nueva_imagen(t, gris.copy())
            if r is not None:
                filas.append((int(r["t_ns"]), float(r["p_w"][2]), float(r["v_w"][2])))
        if len(filas) < 2:
            raise RuntimeError("Sin dos estados. Repite con la placa inmóvil.")
        salida[modo] = dict(t_inicio_ns=inicio,
            espera_ms=(filas[0][0]-inicio)/1e6,
            z_primera_mm=1000*filas[0][1], z_segunda_mm=1000*filas[1][1],
            z_final_mm=1000*filas[-1][1], serie=filas)
    return salida


def analizar(eventos, tamano, td, crear, calib, carpeta, n=60):
    # Registrar las marcas REALES antes de interpolar. Los contadores del
    # proceso son acumulados y no fechan cada excepción de lectura.
    muestras = []
    fotos = []
    for tipo,t,*datos in eventos:
        if tipo == "imu":
            muestras.append((int(t), *datos))
        else:
            fotos.append((int(t), datos[0]))
            if len(fotos) >= n:
                break
    if len(muestras)<2 or len(fotos)<2:
        raise RuntimeError("Faltan muestras o imágenes")
    ts = np.array([m[0] for m in muestras], dtype=np.int64)
    dt = np.diff(ts)/1e6
    acc = corregir_acelerometro(np.stack([m[2] for m in muestras]), *calib)
    with (carpeta/"imu.csv").open("x",newline="") as f:
        out = csv.writer(f)
        out.writerow(["t_ns","dt_ms","wx","wy","wz","ax_raw","ay_raw","az_raw","ax","ay","az"])
        for (t,w,a),d,c in zip(muestras, np.r_[0,dt],acc):
            out.writerow([t,d,*w,*a,*c])
    # La captura ya terminó. Mezclar por tiempo, con la IMU antes en empates.
    datos = [("imu", *m) for m in muestras]+[("imagen", *p) for p in fotos[::2]]
    pares = []
    for tipo,t,x in sincronizar(sorted(datos,key=lambda e:e[1]),td,tamano):
        if tipo=="corte":
            raise RuntimeError("Hueco IMU >30 ms. Comprueba imu.csv antes de repetir.")
        if tipo=="par":
            pares.append((t,x))
    res = comparar(pares, crear)
    # Estimación simple en reposo con orientación fija. Se compara con
    # la predicción completa del filtro, sin restar una constante a Z.
    g = float(np.linalg.norm(acc.mean(axis=0)))
    for r in res.values():
        r["z_modelo_mm"] = 500*(g-G)*(r["espera_ms"]/1000)**2
    with (carpeta/"z.csv").open("x",newline="") as f:
        out = csv.writer(f)
        out.writerow(["modo","t_ns","z_m","vz_m_s"])
        for nombre,r in res.items():
            for fila in r.pop("serie"):
                out.writerow([nombre,*fila])
    res.update(g_media=g,hueco_max_ms=float(dt.max()),intervalos_mayores_7_5ms=int((dt>7.5).sum()),
               primera_imu_ns=int(ts[0]),ultima_imu_ns=int(ts[-1]))
    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("salida",type=Path)
    carpeta = parser.parse_args().salida
    cv2.setNumThreads(1)
    cfg = {n:cargar_config(n) for n in ("vio","frontend","msckf","triangulacion","vins")}
    cfg["vio"]["estimador"] = dict(tipo="vins",inicializacion_vins="reposo")
    cfg["frontend"]["deteccion"]["max_puntos"] = 80
    cfg["vins"]["ventana"]["iteraciones_max"] = 2
    imu,cam,ext = map(cargar_config,("imu","camara","camara_imu"))
    if proceso_imu.avisar_si_hay_otro_lector(imu["lectores"]+["pi5_vins","pi5_arranque"]):
        raise SystemExit(2)
    if abs(reloj.desfase_boottime_ns()) > 2_000_000:
        raise SystemExit("Revisa el desfase entre relojes")
    K,dist,tamano = cargar_intrinsecos()
    if tamano!=(cam["ancho"],cam["alto"]):
        raise SystemExit("Resolución incompatible")
    R = np.asarray(ext["R_i_c"]).T
    p = -R@np.asarray(ext["p_i_c_m"])
    td = int(ext["t_d_ns"])
    calib = cargar_calibracion_imu()
    def crear():
        return PipelineVio(K,dist,R,p,td,cfg,calib)
    carpeta.mkdir(parents=True,exist_ok=False)
    bus = Path("/sys/class/i2c-adapter") / ("i2c-"+str(imu["bus_i2c"]))
    print("Adaptador",bus.resolve())
    print("Deja el conjunto quieto hasta el final")
    contadores = {}
    try:
        # Cerrar los sensores antes de procesar para no acumular lecturas.
        with closing(eventos_en_vivo(imu,cam,cfg["vio"],contadores)) as fuente:
            eventos = []
            n = 0
            for e in fuente:
                eventos.append(e)
                n += e[0]=="imagen"
                if n==60:
                    break
        res = analizar(eventos,tamano,td,crear,calib,carpeta)
    finally:
        cont = {k:v.value for k,v in contadores.items()}
        (carpeta/"bus.json").write_text(json.dumps(dict(adaptador=str(bus.resolve()),**cont),indent=2))
    res.update(cont)
    informe = json.dumps(res,indent=2)
    print(informe)
    (carpeta/"comparacion.json").write_text(informe)


if __name__=="__main__":
    main()
