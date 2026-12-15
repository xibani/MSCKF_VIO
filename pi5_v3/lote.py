"""Ecuaciones de vins/factores.py en lotes. Conservamos IMU, priores y LM originales."""

from copy import copy
from vio import so3
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from vins.optimizador import OptimizadorLote
from vins.preintegracion import DIM, TH, P

# Las observaciones sólo tocan orientación y posición. Evitamos multiplicar
# las nueve columnas nulas de velocidad y sesgos por cada pose.
POSE = np.r_[TH, P]


def aplicar(R, x):
    return (R @ x[..., None])[..., 0]


def hat(x):
    """Matrices antisimétricas en paralelo, [x]y = x × y."""
    a, b, c = x.T
    z = np.zeros_like(a)
    return np.stack((z, -c, b, c, z, -a, -b, a, z), axis=1).reshape(-1, 3, 3)


def sin_vision(prob):
    # Vista superficial sin mutar el problema. El padre suma IMU y priores
    # y reserva los bloques con el tamaño original, incluso si M=0.
    p = copy(prob)
    p.factores_visuales = p.factores_ancla = ()
    return p


class LotePi(OptimizadorLote):
    def proyectar(self, prob, estados, theta, jac):
        """Proyecta del ancla h al observador j pasando por el mundo."""
        fv = prob.factores_visuales
        if not len(fv):
            return None
        # Son fijos durante LM. Las poses, los sesgos, las profundidades y
        # la máscara de validez se vuelven a evaluar con cada candidato.
        if getattr(self, "_problema", None) is prob and self._indices is not None:
            l, h, j, uv_j, uv_h = self._indices
        else:
            l = np.array([f.punto for f in fv])
            h = np.array([prob.puntos[k].ancla for k in l])
            j = np.array([f.j for f in fv])
            uv_j = np.array([f.xy_j for f in fv])
            uv_h = np.array([p.xy_ancla for p in prob.puntos])
            if getattr(self, "_problema", None) is prob:
                self._indices = (l, h, j, uv_j, uv_h)
        R = np.stack([e.R_w_i for e in estados])
        p = np.stack([e.p_w for e in estados])
        C, t = prob.R_i_c, prob.p_i_c
        a, b, rho = theta[l].T
        ch = np.column_stack((a, b, np.ones_like(a))) / rho[:, None]
        ih = ch @ C.T + t
        w = aplicar(R[h], ih) + p[h]
        Rt = R[j].transpose(0, 2, 1)
        ij = aplicar(Rt, w - p[j])
        cj = (ij - t) @ C
        # Filtrar ANTES de dividir para evitar NaN si el punto está en z=0.
        ok = cj[:, 2] > self.z_min
        if not ok.any():
            return None
        h, j, l = h[ok], j[ok], l[ok]
        z = cj[ok, 2]
        uv = cj[ok, :2] / z[:, None]
        r = uv - uv_j[ok]
        usados = np.unique(l)
        ra = theta[usados, :2] - uv_h[usados]
        if not jac:
            return r, ra
        # Regla de la cadena. A opera en la IMU j, B en el mundo.
        D = np.broadcast_to(np.eye(2, 3), (len(z), 2, 3)).copy()
        D[:, :, 2] = -uv
        A = (D / z[:, None, None]) @ C.T
        B = A @ Rt[ok]
        Bh = B @ R[h]
        Jh = np.concatenate((-Bh @ hat(ih[ok]), B), axis=2)
        Jj = np.concatenate((A @ hat(ij[ok]), -B), axis=2)
        d = np.broadcast_to(np.eye(3), (len(z), 3, 3)).copy()
        d[:, :, 2] = -ch[ok]
        Jl = Bh @ C @ (d / rho[ok, None, None])
        return h, j, l, r, Jh, Jj, Jl, usados, ra

    def robusta(self, r):
        """Devuelve error cuadrático, pérdida y peso IRLS incluido 1/sigma²."""
        w = self.W_visual[0, 0]
        s = w * np.sum(r * r, axis=1)
        c = self.umbral_perdida
        if self.perdida == "huber":
            d = np.sqrt(s)
            return s, np.where(d > c, 2 * c * d - c * c, s), w * c / np.maximum(d, c)
        if self.perdida == "cauchy":
            return s, c * c * np.log1p(s / (c * c)), w / (1 + s / (c * c))
        if self.perdida != "ninguna":
            raise ValueError(self.perdida)
        return s, s, np.full_like(s, w)

    def evaluar_coste(self, prob, estados=None, thetas=None):
        # Los pasos candidatos de LM solo requieren residuos. Evitamos
        # construir dos jacobianos de 15×15 por factor sin usar sus entradas.
        estados = prob.estados if estados is None else estados
        base = sin_vision(prob)
        base.factores_imu = ()
        out = super().evaluar_coste(base, estados, thetas)
        for f in prob.factores_imu:
            i, j = estados[f.i], estados[f.j]
            pre = f.pre
            T = pre.dt_total
            dR, dv, dp = pre.corregida(i.b_g, i.b_a)
            r = np.empty(DIM)
            r[0:3] = so3.log_so3(dR.T @ i.R_w_i.T @ j.R_w_i)
            r[3:6] = i.R_w_i.T @ (j.v_w - i.v_w - f.g_w * T) - dv
            r[6:9] = i.R_w_i.T @ (j.p_w - i.p_w - i.v_w * T - 0.5 * f.g_w * T**2) - dp
            r[9:12] = j.b_g - i.b_g
            r[12:15] = j.b_a - i.b_a
            q = r @ f.informacion() @ r
            out["coste"] += 0.5 * q
            out["chi2"] += q
            out["n_residuos"] += DIM
        v = self.proyectar(
            prob,
            prob.estados if estados is None else estados,
            prob.thetas if thetas is None else thetas,
            False,
        )
        if v is not None:
            r, ra = v
            s, c, _ = self.robusta(np.vstack((r, ra)))
            out["coste"] += 0.5 * c.sum()
            out["chi2"] += s.sum()
            out["n_residuos"] += 2 * len(s)
            out["n_visuales_validos"] = len(r)
            out["n_puntos_usados"] = len(ra)
        return out

    def linealizar(self, prob):
        out = super().linealizar(sin_vision(prob))
        v = self.proyectar(prob, prob.estados, prob.thetas, True)
        if v is None:
            return out
        h, j, l, r, Jh, Jj, Jl, u, ra = v
        # Cada factor afecta a 6+6+3 variables. add.at suma también cuando
        # varios factores comparten índices, a diferencia de A[indices] += ...
        J = np.concatenate((Jh, Jj, Jl), axis=2)
        WJt = J.transpose(0, 2, 1) * self.robusta(r)[2][:, None, None]
        H = WJt @ J
        b = aplicar(WJt, r)
        x = np.hstack([DIM * k[:, None] + POSE for k in (h, j)])
        y = 3 * l[:, None] + np.arange(3)
        np.add.at(out["H_xx"], (x[:, :, None], x[:, None, :]), H[:, :12, :12])
        np.add.at(out["H_xl"], (x[:, :, None], y[:, None, :]), H[:, :12, 12:])
        np.add.at(out["H_ll"], l, H[:, 12:, 12:])
        np.add.at(out["b_x"], x, b[:, :12])
        bl = out["b_l"].reshape(-1, 3)
        np.add.at(bl, l, b[:, 12:])
        # Ancla: J=[I₂,0]. Cada punto aparece una única vez en u.
        wa = self.robusta(ra)[2]
        out["H_ll"][u, :2, :2] += wa[:, None, None] * np.eye(2)
        bl[u, :2] += wa[:, None] * ra
        return out

    def optimizar(self, prob, iteraciones_max=None):
        self._problema = prob
        self._indices = None
        try:
            return super().optimizar(prob, iteraciones_max)
        finally:
            self._problema = self._indices = None

    @staticmethod
    def amortiguar(lin, mu):
        # Solo se modifica la diagonal de las copias, nunca la linealización.
        H, L = lin["H_xx"].copy(), lin["H_ll"].copy()
        i = np.arange(len(H))
        H[i, i] += mu * H[i, i]
        k = np.arange(3)
        L[:, k, k] += mu * L[:, k, k]
        return H, L

    def resolver_schur(self, lin, mu):
        """Elimina los bloques independientes 3×3 con una sola llamada a BLAS."""
        H, L = self.amortiguar(lin, mu)
        U, b = lin["H_xl"], lin["b_l"]
        inv = np.zeros_like(L)
        ok = L[:, 2, 2] > 0
        inv[ok] = np.linalg.inv(L[ok])
        V = (
            (U.reshape(len(H), len(L), 3).transpose(1, 0, 2) @ inv)
            .transpose(1, 0, 2)
            .reshape(U.shape)
        )
        S = H - V @ U.T
        dx = cho_solve(cho_factor((S + S.T) * 0.5), V @ b - lin["b_x"])
        return dx, aplicar(inv, (-b - U.T @ dx).reshape(-1, 3))
