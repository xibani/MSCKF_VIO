"""Reemplazos locales de los dos bucles geométricos de VentanaDeslizante."""

from collections import defaultdict
from types import MethodType
import numpy as np
from .lote import aplicar


def instalar(v):
    # Solo cambia la instancia de esta sesión. El MSCKF y V2 siguen intactos.
    v._triangular_pendientes = MethodType(triangular, v)
    v._rechazar_atipicos = MethodType(rechazar, v)


def triangular(v):
    """Agrupar pistas de igual longitud para resolver un lote de SVD pequeñas."""
    cfg = v.cfg["visual"]
    c = dict(triangulados=0, cortas=0, sin_paralaje=0, detras=0)
    grupos = defaultdict(list)
    for p in v.puntos.values():
        if p.theta is not None:
            continue
        if len(p.obs) < 2:
            c["cortas"] += 1
        else:
            grupos[len(p.obs)].append(p)
    if not grupos:
        return c
    # Una sola transformación mundo-cámara por frame y no una por observación.
    indice = {f.id: i for i, f in enumerate(v.frames)}
    poses = [v.pose_camara(f.estado) for f in v.frames]
    R = np.stack([r for r, t in poses])
    P = np.concatenate((R, np.stack([t for r, t in poses])[:, :, None]), axis=2)
    for n, grupo in grupos.items():
        ids = np.array([[indice[i] for i in p.obs] for p in grupo])
        xy = np.array([list(p.obs.values()) for p in grupo])
        rayos = np.ones((len(grupo), n, 3))
        rayos[:, :, :2] = xy
        rayos = np.einsum("...ji,...j->...i", R[ids], rayos)
        rayos /= np.linalg.norm(rayos, axis=2, keepdims=True)
        # Máximo ángulo equivale a mínimo coseno en [0,pi].
        ang = np.radians(v.cfg_v["paralaje_min_triangular_grados"])
        usar = (rayos @ rayos.transpose(0, 2, 1)).min(axis=(1, 2)) <= np.cos(ang)
        c["sin_paralaje"] += int((~usar).sum())
        if not usar.any():
            continue
        M = P[ids[usar]]
        A = xy[usar, :, :, None] * M[:, :, 2:3, :] - M[:, :, :2, :]
        X = np.linalg.svd(A.reshape(-1, 2 * n, 4), full_matrices=False)[2][:, -1]
        valido = np.abs(X[:, 3]) >= 1e-12 * np.linalg.norm(X[:, :3], axis=1)
        c["sin_paralaje"] += int((~valido).sum())
        mundo = X[valido] / X[valido, 3, None]
        z = np.einsum("bnk,bk->bn", M[valido, :, 2, :], mundo)
        for k, prof in zip(np.flatnonzero(usar)[valido], z):
            p = grupo[k]
            za = prof[list(p.obs).index(p.ancla)]
            if prof.min() < cfg["profundidad_min_m"] or za > cfg["profundidad_max_m"]:
                c["detras"] += 1
            else:
                p.theta = np.array([*p.xy_ancla, 1 / za])
                c["triangulados"] += 1
    return c


def rechazar(v):
    """Reproyectar una vez cada punto en el mundo y reunir las vistas destino."""
    activos = [
        (i, p) for i, p in v.puntos.items() if p.theta is not None and len(p.obs) >= 2
    ]
    if not activos:
        return 0, []
    idx = {f.id: k for k, f in enumerate(v.frames)}
    R = np.stack([f.estado.R_w_i for f in v.frames])
    t = np.stack([f.estado.p_w for f in v.frames])
    theta = np.stack([p.theta for i, p in activos])
    anclas = np.array([p.xy_ancla for i, p in activos])
    mal = (
        v.focal * np.linalg.norm(theta[:, :2] - anclas, axis=1) > v.cfg_v["rechazo_px"]
    )
    h = np.array([idx[p.ancla] for i, p in activos])
    ch = np.column_stack((theta[:, :2], np.ones(len(h)))) / theta[:, 2, None]
    mundo = aplicar(R[h], ch @ v.R_i_c.T + v.p_i_c) + t[h]
    # Mantener el orden de las eliminaciones y de los errores del código base.
    filas = [
        (k, i, xy)
        for k, (_, p) in enumerate(activos)
        if not mal[k]
        for i, xy in p.obs.items()
        if i != p.ancla
    ]
    borrar = defaultdict(list)
    if filas:
        l = np.array([k for k, i, xy in filas])
        j = np.array([idx[i] for k, i, xy in filas])
        ij = aplicar(R[j].transpose(0, 2, 1), mundo[l] - t[j])
        cj = (ij - v.p_i_c) @ v.R_i_c
        ok = cj[:, 2] > v.cfg["visual"]["profundidad_min_m"]
        err = np.full(len(j), np.inf)
        uv = np.array([xy for k, i, xy in filas])
        err[ok] = v.focal * np.linalg.norm(
            cj[ok, :2] / cj[ok, 2, None] - uv[ok], axis=1
        )
        for q in np.flatnonzero(err > v.cfg_v["rechazo_px"]):
            k, i, _ = filas[q]
            borrar[k].append((i, float(err[q]) if np.isfinite(err[q]) else -1.0))
    errores = []
    for k, (i, p) in enumerate(activos):
        if mal[k]:
            errores.append(float(v.focal * np.linalg.norm(theta[k, :2] - anclas[k])))
            del v.puntos[i]
        else:
            for j, e in borrar.get(k, ()):
                del p.obs[j]
                errores.append(e)
    return len(errores), errores
