"""Conectar las mejoras a una instancia del pipeline. No se parchean módulos globales."""

from copy import copy
import numpy as np
from vio.pipeline import PipelineVio
from vins.optimizador import OptimizadorLote
from vins.marginalizacion import FactorPriorMarginal
from pi5_v3.lote import LotePi, sin_vision
from pi5_v3.geometria import instalar
from .nativo import PreRapida, acumular


class LoteV4(LotePi):
    def linealizar(self, prob):
        # El prior marginal ya está blanqueado. Agrupar sus columnas evita
        # multiplicar por una identidad y recorrer pares de frames en Python.
        base = sin_vision(prob)
        base.priores = [
            p for p in prob.priores if not isinstance(p, FactorPriorMarginal)
        ]
        out = OptimizadorLote.linealizar(self, base)
        for pr in prob.priores:
            if not isinstance(pr, FactorPriorMarginal) or not pr.indices:
                continue
            r, bloques = pr.evaluar_bloques([prob.estados[i] for i in pr.indices])
            J = np.hstack(bloques)
            idx = (15 * np.array(pr.indices)[:, None] + np.arange(15)).ravel()
            out["H_xx"][np.ix_(idx, idx)] += J.T @ J
            out["b_x"][idx] += J.T @ r
        v = self.proyectar(prob, prob.estados, prob.thetas, True)
        if v is not None:
            h, j, l, r, Jh, Jj, Jl, u, ra = v
            acumular(
                out,
                h,
                j,
                l,
                np.concatenate((Jh, Jj, Jl), axis=2),
                r,
                self.robusta(r)[2],
            )
            wa = self.robusta(ra)[2]
            out["H_ll"][u, :2, :2] += wa[:, None, None] * np.eye(2)
            out["b_l"].reshape(-1, 3)[u, :2] += wa[:, None] * ra
        return out

    def optimizar(self, prob, iteraciones_max=None):
        # Cada preintegración puede cambiar si se reevalúan los sesgos.
        # Reutilizar la inversa solo si no han cambiado los elementos
        # de la covarianza, incluso cuando el núcleo actualiza in situ.
        vista = copy(prob)
        vista.factores_imu = [con_cache(f) for f in prob.factores_imu]
        informe = super().optimizar(vista, iteraciones_max)
        prob.estados, prob.thetas = vista.estados, vista.thetas
        return informe


def con_cache(f):
    otro = copy(f)
    anterior = W = None

    def informacion():
        nonlocal anterior, W
        if anterior is None or not np.array_equal(anterior, f.pre.cov):
            W = f.informacion()
            anterior = f.pre.cov.copy()
        return W

    otro.informacion = informacion
    return otro


class PipelineV4(PipelineVio):
    def preparar(self):
        if self.filtro is None or not self.filtro.inicializado:
            return
        v = self.filtro.ventana
        if not isinstance(v.opt, LoteV4):
            instalar(v)
            v.opt = LoteV4(self.cfgs["vins"], self.K[0, 0])
            v.pres = [PreRapida.desde(p) for p in v.pres]
        # La ventana original abre una preintegración nueva tras cada foto.
        if not isinstance(v.pre, PreRapida):
            v.pre = PreRapida.desde(v.pre)

    def nueva_imagen(self, t_camara_ns, gris):
        self.preparar()
        r = super().nueva_imagen(t_camara_ns, gris)
        self.preparar()
        return r
