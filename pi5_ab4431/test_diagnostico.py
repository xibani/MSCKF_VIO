"""Pruebas locales. Las grabaciones y las referencias se generan en directorios temporales."""

import csv
import io
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from pi5_v5.archivo import grabar
from scipy.spatial.transform import Rotation
from vio.constantes import G

from . import __main__ as diag
from .observador import Contraste, angulos, diferencia, giro_visual, media_giro
from .resumen import resumir


def test_angulos_y_cruce_de_180():
    R = Rotation.from_euler("ZYX", [179, 11, -7], degrees=True).as_matrix()
    np.testing.assert_allclose(angulos(R), [-7, 11, 179])
    assert diferencia(-179, 179) == pytest.approx(2)
    assert diferencia(179, -179) == pytest.approx(-2)


def test_peso_temporal_imu():
    dt, w = media_giro([(0.002, [1, 0, 1], None), (0.008, [0, 1, -1], None)])
    assert dt == pytest.approx(0.01)
    np.testing.assert_allclose(w, [0.2, 0.8, -0.6])


@pytest.mark.parametrize(
    "m",
    [
        [],
        [(0, [1, 1, 1], None)],
        [(-1, [2, 3, 4], None)],
        [(0.01, [1, np.nan, 3], None)],
    ],
)
def test_intervalo_invalido(m):
    with pytest.raises(ValueError):
        media_giro(m)


@pytest.mark.parametrize("giro", [-0.97, 0.0, 0.62])
def test_giro_optico_con_extrinseca(giro):
    # Proyectar una escena fija antes y después de un giro conocido del cuerpo.
    K = np.array([[620.0, 0, 320], [0, 620.0, 240], [0, 0, 1.0]])
    Rci = Rotation.from_euler("xyz", [84, -6, 32], degrees=True).as_matrix()
    R0 = Rotation.from_euler("xyz", [5, -12, 30], degrees=True).as_matrix()
    R1 = Rotation.from_euler("z", giro, degrees=True).as_matrix() @ R0
    rayos = np.array(
        [
            [x, y, 1.0]
            for x in np.linspace(-0.3, 0.3, 9)
            for y in np.linspace(-0.2, 0.2, 6)
        ]
    )
    mundo = R0 @ Rci.T @ rayos.T

    def proyectar(R):
        h = K @ Rci @ R.T @ mundo
        return np.ascontiguousarray((h[:2] / h[2]).T)

    r = giro_visual(proyectar(R0), proyectar(R1), K, np.zeros(5), Rci, R0)
    assert r["yaw_optico_deg"] == pytest.approx(giro, abs=1e-6)
    assert r["error_optico_px"] < 1e-6


def test_sin_textura_no_inventar_giro():
    c = Contraste()
    img = np.zeros((480, 640), np.uint8)
    c.comparar(img, 1, np.eye(3), None, True)
    assert "yaw_optico_deg" not in c.comparar(img, 2, np.eye(3), None, True)
    c.comparar(img, 3, np.eye(3), None, False)
    assert c.comparar(img, 4, np.eye(3), None, True)["ancla_ns"] == 4


def test_klt_rotacion_y_ancla_fija():
    K = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1.0]])
    pipe = SimpleNamespace(K=K, dist=np.zeros(5), R_c_i=np.eye(3))
    c = Contraste()
    img = cv2.GaussianBlur(
        np.random.default_rng(16).integers(0, 256, (480, 640), np.uint8), (5, 5), 1.0
    )
    c.comparar(img, 1, np.eye(3), pipe, True)
    for i, angulo in enumerate([0.1, 0.5, -0.35], 2):
        rot = cv2.getRotationMatrix2D((320, 240), angulo, 1.0)
        s = c.comparar(cv2.warpAffine(img, rot, (640, 480)), i, np.eye(3), pipe, True)
        assert s["ancla_ns"] == 1 and s["pistas_opticas"] >= 15
        assert s["yaw_optico_deg"] == pytest.approx(angulo, abs=0.03)


def sinteticas(n):
    for i in range(n):
        yield dict(
            t_s=0.1 * i,
            dt_s=0.1,
            yaw_deg=(179.9 + 0.005 * i + 180) % 360 - 180,
            zupt=1,
            ancla_ns=0,
            dyaw_pred_deg=0.007,
            dyaw_ajuste_deg=-0.002,
            wc_vertical_dps=0.07,
            puntos_3d=0,
            factores_visuales=0,
            **{
                f"{prefijo}_{k}": 0.0
                for prefijo in ["bg_rad_s", "ba_m_s2"]
                for k in "xyz"
            },
        )


def test_descomponer_yaw_y_ultimos_30_s():
    s = list(sinteticas(401))
    r, fin = resumir(s)
    assert r["pendiente_vins_dps"] == pytest.approx(0.05)
    assert r["pendiente_pred_dps"] == pytest.approx(0.07)
    assert r["pendiente_ajuste_dps"] == pytest.approx(-0.02)
    assert r["suma_pred_deg"] == pytest.approx(2.8)
    assert r["suma_ajuste_deg"] == pytest.approx(-0.8)
    assert fin["cambio_yaw_deg"] == pytest.approx(1.5)
    assert fin["modo"] == "final_30s"
    assert "pendiente_optica_dps" not in fin


def test_cobertura_no_confundir_con_cero():
    s = list(sinteticas(50))
    for f in s:
        f.update(pistas_opticas=41, error_optico_px=0.1, yaw_optico_deg=0.0)
    assert resumir(s)[0]["pendiente_optica_dps"] == pytest.approx(0.0)
    for f in s[:15]:
        f["error_optico_px"] = 2.0
    assert "pendiente_optica_dps" not in resumir(s)[0]


def test_no_mezclar_reposos():
    s = list(sinteticas(68))
    s[30]["zupt"] = 0
    for f in s[31:]:
        f["ancla_ns"] = 31
    assert [b["n"] for b in resumir(s)] == [30, 37]


def test_rechazar_incoherencia_angular():
    s = list(sinteticas(50))
    s[13]["dyaw_ajuste_deg"] = 12
    with pytest.raises(ValueError, match="reconstruyen"):
        resumir(s)


def test_no_sobrescribir(tmp_path):
    z = tmp_path / "previo.zip"
    z.write_bytes(b"previo")
    with pytest.raises(FileExistsError):
        diag.analizar(tmp_path, z)
    assert z.read_bytes() == b"previo"


def test_rechazar_parcial(tmp_path):
    (tmp_path / "entrada.ab43.parcial").touch()
    with pytest.raises(ValueError, match="completa"):
        diag.referencia(tmp_path)


def test_controles_de_referencia(tmp_path):
    (tmp_path / "entrada.ab43").touch()
    (tmp_path / "ejecucion.json").write_text("{}")
    (tmp_path / "base_logs").mkdir()
    with pytest.raises(ValueError, match="cero437"):
        diag.referencia(tmp_path)
    ref = tmp_path / ("cero437_" + diag.HUELLA[:10])
    ref.mkdir()
    (ref / "resumen.json").write_text('{"estados":{"reinicios":1}}')
    with pytest.raises(ValueError, match="trayectoria"):
        diag.referencia(tmp_path)


def test_discrepancia_de_estados(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    for r in (a, b):
        (r / "tramo_000").mkdir(parents=True)
        (r / "tramo_000/vio_trayectoria.csv").write_text("1,2,3\n")
        (r / "estado.csv").write_text(
            "sensor_ns,imu_ns,segmento,estado,seguidos,puntos_ventana,iteraciones,quieto\n1,2,0,ok,20,5,2,"
            + str(int(r == b))
            + "\n"
        )
    res = {"imagenes_sincronizadas": 1, "poses": 1, "estados": {"ok": 1}, "td_ns": 1}
    with pytest.raises(ValueError, match="ZUPT"):
        diag.comprobar_sesion(a, res, b, res, [])


def test_reproduccion_completa_con_sesgo_inyectado(tmp_path, monkeypatch):
    # Tras inicializar, introducir un error de giro de 0,023 °/s con la cámara fija.
    # La referencia sale de V5 sin instrumentar. No se toca ningún servicio.
    entrada = tmp_path / "entrada.ab43"
    yaml = Path(diag.app.__file__).with_name("imu_piloto.yaml")
    b, s = diag.app.cargar_calibracion_imu(ruta=yaml)
    imagen = np.random.default_rng(25).integers(0, 256, (480, 640), np.uint8)

    def eventos():
        for i in range(1101):
            w = np.array([0.0, 0.0, np.radians(0.023) if i >= 501 else 0.0])
            yield "imu", i * 5_000_000, w, b + s * np.array([0.0, 0.0, G])
            if i >= 500 and i % 20 == 0:
                yield "imagen", i * 5_000_000 - 20_000_000, imagen

    with entrada.open("xb") as f:
        for _ in grabar(eventos(), f):
            pass
    ref = tmp_path / ("cero437_" + diag.HUELLA[:10])
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pi5_v5",
            "--ab43",
            str(entrada),
            "--ligero",
            "--sin-mapa",
            "--salida",
            str(ref),
        ],
    )
    diag.app.main()
    z = tmp_path / "resultado.zip"
    resultado = diag.analizar(tmp_path, z)
    assert resultado["trayectoria_identica"] and resultado["imagenes"] == 31
    with zipfile.ZipFile(z) as f:
        assert set(f.namelist()) == {
            "resumen.json",
            "serie.csv",
            "reposos.csv",
            "huecos.csv",
        }
        serie = list(csv.DictReader(io.StringIO(f.read("serie.csv").decode())))
        assert len(serie) == 31
        assert serie[0]["estado"] == "degradado" and serie[0]["dt_s"] == ""
        assert int(serie[2]["zupt"]) == 1 and int(serie[2]["factores_v0"]) == 0
        assert int(serie[3]["factores_v0"]) == 1
        assert float(serie[-1]["wc_rad_s_z"]) == pytest.approx(
            np.radians(0.023), abs=1e-6
        )
        final = json.loads(f.read("resumen.json"))["reposos"][-1]
        assert final["pendiente_vins_dps"] == pytest.approx(0.023, abs=0.0005)
        assert abs(final["pendiente_optica_dps"]) < 0.0001
    # Verificar también el esquema de una captura directa como P09.
    for p in list(ref.iterdir()):
        p.rename(tmp_path / p.name)
    ref.rmdir()
    registro = tmp_path / "ejecucion.json"
    cfg = json.loads(registro.read_text())
    cfg["opciones"].update(guardar=True, limite=31, vivo=True)
    cfg["contadores"] = {"perdidas": 0}
    registro.write_text(json.dumps(cfg))
    assert diag.referencia(tmp_path)[0] == tmp_path
    # Una referencia diferente impide la publicación del ZIP.
    tr = tmp_path / "tramo_000/vio_trayectoria.csv"
    tr.write_bytes(tr.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="distintas"):
        diag.analizar(tmp_path, tmp_path / "invalido.zip")
    assert not (tmp_path / "invalido.zip").exists()
