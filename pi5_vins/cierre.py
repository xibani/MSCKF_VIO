"""Cierre local offline. Usa los puntos métricos dispersos de mapa.paquetes."""

import argparse
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from vio import bucles as bu, grafo, modelo_camara as mc, protocolo
from vio.pipeline import leer_poses, linea_pose, CABECERA_POSES
from vio.config import cargar_config


def leer(ruta):
    """No necesitamos profundidad densa ni una red neuronal."""
    vistas = []
    for b in protocolo.leer_archivo_paquetes(ruta):
        if b[0] != protocolo.VERSION_KEYFRAME:
            continue
        k = protocolo.leer_keyframe(b)
        g = cv2.imdecode(np.frombuffer(k.pop("jpeg"), np.uint8), cv2.IMREAD_GRAYSCALE)
        if g is None:
            raise ValueError("JPEG inválido")
        vistas.append(dict(kf=k, gris=g))
    return vistas


def medir(a, b, cfg):
    """Calcula T_b_a. La predicción guía LK, el PnP se estima sin prior de pose."""
    ka, kb = a["kf"], b["kf"]
    z = ka["z"]
    usar = (z >= cfg["profundidad_min_m"]) & (z <= cfg["profundidad_max_m"])
    X = np.column_stack((ka["xy"][usar], np.ones(usar.sum()))) * z[usar, None]
    R, p = bu.pose_relativa(kb["R_w_c"], kb["p_w_c"], ka["R_w_c"], ka["p_w_c"])
    Y = X @ R.T + p
    ok = Y[:, 2] > 0.1
    if ok.sum() < 12:
        return None
    X = X[ok]
    uv = mc.proyectar(X, ka["K"], ka["dist"]).astype(np.float32)
    pred = mc.proyectar(Y[ok], kb["K"], kb["dist"]).astype(np.float32)
    g, h = a["gris"], b["gris"]
    v, s, e = cv2.calcOpticalFlowPyrLK(
        g, h, uv, pred, flags=cv2.OPTFLOW_USE_INITIAL_FLOW
    )
    u, d, _ = cv2.calcOpticalFlowPyrLK(h, g, v, None)
    # Doble comprobación fotométrica y geométrica antes de ajustar.
    ok = (
        (s.ravel() > 0)
        & (d.ravel() > 0)
        & (np.linalg.norm(uv - u, axis=1) < 1)
        & (e.ravel() < 20)
    )
    if ok.sum() < 12:
        return None
    sol = bu.pose_por_pnp(X[ok], v[ok], kb["K"], kb["dist"], cfg)
    if sol is None:
        return None
    inl = sol["encajan"]
    # El umbral del proyecto para mapas densos es 50. En mapas dispersos
    # exigimos 12 y mayoría de inliers repartidos por la imagen.
    if inl.sum() < 12 or inl.mean() < 0.65:
        return None
    pix = v[ok][inl]
    if cv2.contourArea(cv2.convexHull(pix)) < 0.05 * h.size:
        return None
    Z = X[ok][inl] @ sol["R"].T + sol["p"]
    if not np.isfinite(Z).all() or np.any(Z[:, 2] <= 0):
        return None
    errores = np.linalg.norm(mc.proyectar(Z, kb["K"], kb["dist"]) - pix, axis=1)
    if np.median(errores) > cfg["umbral_px"]:
        return None
    return sol


def verificar(a, b, cfg):
    """Convención de grafo.aristas_de_bucles: pose de j expresada en i."""
    ji = medir(b, a, cfg["pnp"])
    if ji is None:
        return None
    ij = medir(a, b, cfg["pnp"])
    if ij is None:
        return None
    R, p = ji["R"], ji["p"]
    dm, da = bu.diferencia_de_poses(R, p, *bu.invertir_pose(ij["R"], ij["p"]))
    if (
        dm > cfg["acuerdo"]["distancia_max_m"]
        or da > cfg["acuerdo"]["angulo_max_grados"]
    ):
        return None
    return dict(
        R=R,
        p=p,
        encajan=int(ji["encajan"].sum()),
        desacuerdo_m=dm,
        desacuerdo_grados=da,
    )


def corregir(t, p, R, tk, antes, despues):
    """Interpolar la corrección del mundo, no las poses de la cámara.

    T'_wc = D T_wc implica T'_wi = D T_wi con extrínseca fija.
    Así mantenemos el brazo de palanca IMU-cámara. Fuera de los nodos
    se mantiene la corrección del extremo más cercano.
    """
    Q = np.array([B @ A.T for (A, _), (B, _) in zip(antes, despues)])

    if len(tk) < 2 or np.any(np.diff(tk) <= 0):
        raise ValueError("Se necesitan nodos ordenados")
    x = (np.array(tk) - tk[0]) / 1e9
    u = np.clip((t - tk[0]) / 1e9, 0, x[-1])
    q = Slerp(x, Rotation.from_matrix(Q))(u).as_matrix()

    # Girar alrededor de un centro local interpolado hace que el resultado
    # no dependa de la distancia de la sesión al origen del mundo.
    def centro(nodos):
        xyz = np.stack([pos for _, pos in nodos])
        return np.column_stack([np.interp(u, x, v) for v in xyz.T])

    return (q @ (p - centro(antes))[:, :, None])[:, :, 0] + centro(despues), q @ R


def cerrar(carpeta):
    cfg = cargar_config("bucles")
    cg = cargar_config("grafo")
    vistas = leer(carpeta / "mapa.paquetes")
    if len(vistas) > 600:
        raise ValueError(
            "Grafo denso demasiado grande para este perfil de Pi (600 nodos)"
        )
    candidatos = bu.candidatos(vistas, cfg["candidatos"])
    bucles = []
    for i, j in candidatos:
        b = verificar(vistas[i], vistas[j], cfg)
        if b:
            bucles.append(dict(i=i, j=j, **b))
    print(
        len(vistas), "keyframes,", len(candidatos), "candidatos,", len(bucles), "bucles"
    )
    if not bucles:
        print("Sin cierre verificable. Se conserva la trayectoria original.")
        return 0
    antes = [(v["kf"]["R_w_c"], v["kf"]["p_w_c"]) for v in vistas]
    aristas = grafo.aristas_de_odometria(antes, cg) + grafo.aristas_de_bucles(
        bucles, cg
    )
    despues, hist = grafo.optimizar(antes, aristas, cg)
    print("Coste inicial y final", hist[0], hist[-1])
    t, p, R = leer_poses(carpeta / "vio_trayectoria.csv")
    tk = [v["kf"]["t_ns"] for v in vistas]
    pc, Rc = corregir(t, p, R, tk, antes, despues)
    if not np.isfinite(pc).all() or not np.isfinite(Rc).all():
        raise ValueError("Corrección no finita")
    with (carpeta / "vio_corregida.csv").open("x") as out:
        out.write(CABECERA_POSES)
        for k, r, x in zip(t, Rc, pc):
            out.write(linea_pose(k, r, x))
    for b in bucles:
        print(
            "Nodos",
            b["i"],
            b["j"],
            "inliers",
            b["encajan"],
            "desacuerdo [m]",
            round(b["desacuerdo_m"], 4),
        )
    return len(bucles)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tramo", type=Path)
    cerrar(parser.parse_args().tramo)
