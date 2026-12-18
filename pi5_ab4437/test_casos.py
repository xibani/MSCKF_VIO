from copy import deepcopy
from zipfile import ZipFile

import pytest

from pi5_ab4432.comun import publicar
from pi5_ab4432.motor import Diagnostico
from pi5_ab4434.motor import ejecutar
from pi5_ab4434.test_comparacion import caso
from pi5_ab4434.vertical import Vertical
from pi5_ab4436.adaptativo import Adaptativo
from pi5_ab4436.ensayo import diagnosticar, ensayo, evaluar, leer_vertical, retencion
from pi5_ab4436.escena import secuencia
from pi5_v5.archivo import grabar

from .combinada import Combinada


@pytest.mark.parametrize(
    "base,clase", [(Diagnostico, Adaptativo), (Vertical, Combinada)]
)
@pytest.mark.parametrize("mover", [False, True])
def test_giro_y_salida_lateral(tmp_path, base, clase, mover):
    ruta = tmp_path / "entrada.ab43"
    with ruta.open("xb") as f:
        for _ in grabar(secuencia(mover), f):
            pass
    ref, b = [], []
    for tipo, filas in [(base, ref), (clase, b)]:
        res = ejecutar(ruta, tmp_path / tipo.__name__, filas, tipo)
        assert len(res["arranques"]) == 1 and len(filas) == 86
        retencion(filas)
    assert [f["imu_ns"] for f in ref] == [f["imu_ns"] for f in b]
    assert any(f["giro_puro"] for f in b)
    assert any(f["zupt"] for f in b)
    assert all(f["sigma_v_nueva"] == 0.01 for f in b if f["zupt"])
    assert all(f["sigma_v_nueva"] == f["sigma_giro_m_s"] for f in b if f["giro_puro"])
    assert any(f.get("zaru_activas", 0) > 0 for f in b) == (clase is Combinada)
    if mover:
        indices = [i for i, f in enumerate(b) if f["giro_atenuado"]]
        assert indices
        assert all(
            b[i]["imu_ns"] >= 6150000000 and b[i]["sigma_v_nueva"] > 0.15
            for i in indices
        )
        assert all(
            b[i + 1]["keyframe"] == 1 and b[i + 1]["factores_v0"] > 0 for i in indices
        )
        for i in range(indices[0] + 1):
            for k in ["p_m_x", "p_m_y", "p_m_z", "yaw_deg"]:
                assert b[i][k] == pytest.approx(ref[i][k], abs=1e-10)
    else:
        assert not any(f["giro_atenuado"] for f in b)
        p = "tramo_000/vio_trayectoria.csv"
        assert (tmp_path / base.__name__ / p).read_bytes() == (
            tmp_path / clase.__name__ / p
        ).read_bytes()


def test_vigilar_imagen_siguiente():
    with pytest.raises(ValueError):
        retencion([{"giro_puro": 1}, {"keyframe": 0, "marginalizacion": "segundo"}])
    retencion([{"giro_puro": 1}])


def test_medida_con_y_sin_previos(tmp_path):
    c = caso()
    for f in c["serie"]:
        f.update(giro_atenuado=0, keyframe=1, marginalizacion="antiguo")
    for previo in [False, True]:
        ramas = {"RC2": deepcopy(c["serie"])}
        if not previo:
            for f in ramas["RC2"]:
                del f["giro_puro"]
        else:
            ramas["VERTICAL"] = deepcopy(c["serie"])
        nueva = ramas["COMBINADA"] = deepcopy(c["serie"])
        nueva[120].update(
            giro_puro=1, giro_atenuado=1, peso_giro=0.4, motivo_peso="atenuado"
        )
        m, t = evaluar(c, ramas, "COMBINADA")
        diagnosticar(ramas, "COMBINADA", m, t)
        assert m["comparacion_con"] == ("VERTICAL" if previo else "RC2")
        assert m["giros_retenidos"] == 1 and m["giros_atenuados"] == 1
        assert t["giros.csv"][0]["retenida"] == 1
        assert all(
            r["delta_cierre_control_mm"] == 0
            for r in t["ciclos.csv"]
            if r["rama"] == "COMBINADA"
        )
        z = tmp_path / f"{previo}.zip"
        publicar(z, m, t)
        with ZipFile(z) as doc:
            assert doc.testzip() is None and "giros.csv" in doc.namelist()


def test_vertical_ajena(tmp_path):
    z = tmp_path / "P09_4434.zip"
    publicar(
        z, {"etapa": "44.3.4", "variante": "VERTICAL", "referencia_sha256": "otra"}, {}
    )
    with pytest.raises(ValueError):
        leer_vertical(z, caso())


@pytest.mark.parametrize("comb", [True, False])
def test_proteger_salidas_y_parciales(tmp_path, comb):
    z = tmp_path / "archivo.zip"
    z.write_bytes(b"previo")
    with pytest.raises(FileExistsError):
        ensayo(tmp_path, z, comb)
    assert z.read_bytes() == b"previo"
    (tmp_path / "entrada.ab43").touch()
    (tmp_path / "entrada.ab43.parcial").touch()
    with pytest.raises(ValueError):
        ensayo(tmp_path, tmp_path / "resultado.zip", comb)
    assert not (tmp_path / "resultado.zip").exists()
