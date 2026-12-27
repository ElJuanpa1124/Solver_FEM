import math

import numpy as np
import pytest

from estructural import ErrorModelo, Mecanismo, ModeloSolido
from estructural.malla import Bloque, Malla
from estructural.solidos import MaterialSolido, Restricciones, resolver
from estructural.validacion_solidos import CASOS


@pytest.fixture
def m():
    m = ModeloSolido()
    m.material("m", 200e9, 0.3)
    yield m
    m.cerrar()


@pytest.mark.parametrize("titulo, f", CASOS, ids=[t for t, _ in CASOS])
def test_validacion(titulo, f):
    for nombre, calculado, referencia, tol in f():
        assert calculado == pytest.approx(referencia, abs=tol * (1 + 1e-6)), nombre


# ---- geometría ----------------------------------------------------------------
def test_booleanas_y_referencias(m):
    a, b = m.caja((0, 0, 0), (2, 1, 1)), m.caja((1, 0, 0), (2, 1, 1))
    c = m.copiar(a, (0, 5, 0))
    m.restar(a, b, conservar=True)
    assert a.volumen == pytest.approx(1) and b.volumen == pytest.approx(2)
    m.unir(a, b)
    assert a.volumen == pytest.approx(3) and not b.ids
    with pytest.raises(ErrorModelo, match="ya no existe"):
        m.mover(b, vector=(1, 0, 0))
    d = m.caja((0, 5, 0), (0.5, 1, 1))
    m.intersecar(c, d)
    assert c.volumen == pytest.approx(0.5)
    m.girar(c, punto=(0, 5, 0), eje="z", angulo=90)
    assert np.allclose(c.centro, (-0.5, 5.25, 0.5))


def test_restar_que_deja_dos_pedazos(m):
    a, b = m.caja((0, 0, 0), (3, 1, 1)), m.caja((0, 3, 0), (1, 1, 1))
    m.restar(a, m.caja((1, -1, -1), (1, 9, 9)))
    assert len(a.ids) == 2 and a.volumen == pytest.approx(2) and b.volumen == pytest.approx(1)


def test_extremos_con_caras_curvas(m):
    a = m.caja((0, 0, 0), (1, 1, 1))
    m.redondear(a, m.aristas(x="max", z="max"), 0.3)
    assert m.caras(x="max").medida == pytest.approx(0.7) and m.caras(z="max").medida == pytest.approx(0.7)


def test_partir_ordena_y_conserva_volumen(m):
    a = m.caja((0, 0, 0), (1, 1, 1))
    n = np.array([1.0, 1.0, 0.5])
    p, q = m.partir(a, (0.4, 0.4, 0.4), n)
    assert p.volumen + q.volumen == pytest.approx(1) and a.volumen == pytest.approx(1)
    assert p.centro @ n < q.centro @ n
    assert len(m.caras(interiores=True) - m.caras()) == 1
    r, s = m.partir(q, (0, 0, 0.5), "z")
    assert a.ids == p.ids | r.ids | s.ids and q.ids == r.ids | s.ids
    with pytest.raises(ErrorModelo, match="no corta"):
        m.partir(p, (9, 0, 0), "x")


def test_partir_sin_unir_deja_cuerpos_sueltos(m):
    a = m.caja((0, 0, 0), (1, 1, 1))
    p, q = m.partir(a, (0.5, 0, 0), "x", unidos=False)
    m.mallado(0.5), m.apoyo(m.caras(x="min")), m.fuerza(m.caras(x="max"), (1, 0, 0))
    with pytest.raises(Mecanismo):
        m.resolver()
    m.unir_caras(p, q)
    assert m.resolver().reaccion(m.caras(x="min"))[0] == pytest.approx(-1)


def test_unir_caras_rechaza_traslapes_y_huecos(m):
    with pytest.raises(ErrorModelo, match="traslapan"):
        m.unir_caras(m.caja((0, 0, 0), (1, 1, 1)), m.caja((0.5, 0, 0), (1, 1, 1)))
    with pytest.raises(ErrorModelo, match="no comparten"):
        m.unir_caras(m.caja((5, 0, 0), (1, 1, 1)), m.caja((6.1, 0, 0), (1, 1, 1)))


def test_unir_caras_de_distinto_tamano(m):
    a, b = m.caja((0, 0, 0), (1, 1, 0.2)), m.caja((0.4, 0.4, 0.2), (0.2, 0.2, 0.5))
    union = m.unir_caras(a, b)
    assert union.medida == pytest.approx(0.04)
    assert m.caras(a, z=0.2).medida == pytest.approx(0.96)


def test_redondeo_y_chaflan(m):
    a = m.caja((0, 0, 0), (1, 1, 1))
    m.redondear(a, m.aristas(x=0, y=0), 0.2)
    v = 1 - (1 - math.pi / 4) * 0.04
    assert a.volumen == pytest.approx(v) and len(m.caras(radio=0.2)) == 1
    m.achaflanar(a, m.aristas(x=1, y=1), 0.1)
    assert a.volumen == pytest.approx(v - 0.005)


def test_extruir_y_revolucionar(m):
    a = m.extruir([(0, 0), (2, 0), (2, 1), (0, 1)], (0, 0, 3), agujeros=[[(0.5, 0.2), (1, 0.2), (1, 0.7), (0.5, 0.7)]])
    assert a.volumen == pytest.approx((2 - 0.25) * 3)
    perfil = [(1, 0, 0), (2, 0, 0), (2, 0, 1), (1, 0, 1)]
    for angulo in (90, 270, 360):
        b = m.revolucionar(perfil, (0, 0, 0), "z", angulo)
        assert b.volumen == pytest.approx(3 * math.pi * angulo / 360, rel=1e-6)


def test_importar_step_con_unidades(m, tmp_path):
    m.caja((0, 0, 0), (10, 20, 30))
    m.exportar(tmp_path / "a.step")
    k = ModeloSolido()
    assert k.importar(tmp_path / "a.step")[0].volumen == pytest.approx(6000)
    assert k.importar(tmp_path / "a.step", "M")[0].volumen == pytest.approx(6e-6)
    with pytest.raises(ErrorModelo, match="no existe"):
        k.importar(tmp_path / "b.step")
    k.cerrar()


def test_selecciones(m):
    a = m.caja((0, 0, 0), (1, 2, 3))
    m.restar(a, m.cilindro((0.5, 1, -1), "z", 0.25, 9))
    assert len(m.caras()) == 7
    assert m.caras(normal="z").medida == pytest.approx(2 * (2 - math.pi / 16))
    assert m.caras(x="max").medida == pytest.approx(6)
    assert len(m.caras(radio=0.25)) == 1 and len(m.aristas(radio=0.25)) == 2
    assert len(m.aristas(direccion="z", x=0)) == 2
    assert len(m.puntos(x=0, y=0)) == 2
    assert len(m.caras() - m.caras(normal="x") - m.caras(normal="y")) == 3
    assert len(m.caras(cerca=((1, 1, 1.5), 0.01))) == 1
    with pytest.raises(ErrorModelo, match="vacía"):
        m.presion(m.caras(x=7), 1)
    with pytest.raises(ErrorModelo, match="filtro"):
        m.caras(w=1)


def test_las_selecciones_siguen_a_la_geometria(m):
    a = m.caja((0, 0, 0), (1, 1, 1))
    m.mallado(0.5)
    m.apoyo(m.caras(x="min")), m.presion(m.caras(x="max"), -3.0)
    m.partir(a, (0, 0.5, 0), "y")
    assert m.resolver().reaccion(m.caras(x="min"))[0] == pytest.approx(-3)


# ---- malla ----------------------------------------------------------------------
def _tamanos(malla, dentro):
    x = np.concatenate([malla.nodos[b.con[:, :4]] for b in malla.bloques])
    x = x[dentro(x.mean(1))]
    return np.linalg.norm(x[:, 1] - x[:, 0], axis=1).mean()


@pytest.mark.parametrize("zona", ["cara", "caja", "esfera", "cuerpo", "punto"])
def test_refinar(m, zona):
    a = m.caja((0, 0, 0), (1, 1, 1))
    p, _ = m.partir(a, (0.2, 0, 0), "x")
    z = {
        "cara": lambda: m.caras(x=0), "caja": lambda: ((0, 0, 0), (0.2, 1, 1)),
        "esfera": lambda: ((0, 0, 0), 0.25), "cuerpo": lambda: p, "punto": lambda: m.puntos(x=0, y=0, z=0),
    }[zona]()  # fmt: skip
    m.mallado(0.3), m.refinar(z, 0.05, alcance=0.3)
    malla = m.mallar()
    cerca = _tamanos(malla, lambda c: np.linalg.norm(c, axis=1) < 0.15)
    lejos = _tamanos(malla, lambda c: c[:, 0] > 0.7)
    assert cerca < 0.09 and lejos > 2.5 * cerca


def test_estructurar_con_progresion(m):
    a = m.caja((0, 0, 0), (1, 1, 1))
    m.mallado(orden=1), m.estructurar(a, 4, 2, 3, progresion=(2, 1, 1))
    malla = m.mallar()
    assert malla.elementos == 24 and malla.bloques[0].tipo == "hex8"
    x = np.unique(malla.nodos[:, 0].round(9))
    assert np.allclose(np.diff(x), np.array([1, 2, 4, 8]) / 15)


def test_dividir_aristas(m):
    m.caja((0, 0, 0), (1, 1, 1))
    m.mallado(0.5, orden=1), m.dividir_aristas(m.aristas(x=0, y=0), 7)
    malla = m.mallar()
    n = malla.nodos
    assert ((abs(n[:, 0]) < 1e-9) & (abs(n[:, 1]) < 1e-9)).sum() == 8


def test_hexaedros_junto_a_tetraedros_se_avisa(m):
    a, b = m.caja((0, 0, 0), (1, 1, 1)), m.caja((1, 0, 0), (1, 1, 1))
    m.unir_caras(a, b), m.mallado(0.4), m.estructurar(a, 2, 2, 2)
    with pytest.raises(ErrorModelo):
        m.mallar()


def test_estructurar_rechaza_formas_no_aptas(m):
    c = m.cilindro((0, 0, 0), "z", 1, 1)
    m.estructurar(c, 2, 2, 2)
    with pytest.raises(ErrorModelo, match="seis caras"):
        m.mallar()


# ---- análisis --------------------------------------------------------------------
def test_directo_e_iterativo_coinciden(m):
    m.caja((0, 0, 0), (1, 0.3, 0.2)), m.mallado(0.08)
    m.apoyo(m.caras(x="min")), m.apoyo(m.caras(y="min"), "normal"), m.fuerza(m.caras(x="max"), (1e3, 0, 2e3))
    a, b = m.resolver(metodo="directo"), m.resolver(metodo="iterativo")
    assert np.allclose(a.u, b.u, atol=1e-7 * np.abs(a.u).max())
    assert np.abs(a.equilibrio()).max() < 1e-4 and np.abs(b.equilibrio()).max() < 1e-4


def test_desplazamiento_impuesto(m):
    a = m.caja((0, 0, 0), (1, 1, 1))
    m.mallado(orden=1), m.estructurar(a, 2, 2, 2)
    for e in "xyz":
        m.apoyo(m.caras(**{e: "min"}), "normal")
    m.apoyo(m.caras(x="max"), ux=1e-3)
    r = m.resolver()
    assert r.campo("sx") == pytest.approx(200e6) and r.reaccion(m.caras(x="max"))[0] == pytest.approx(200e6)


def test_bisagra_entre_cuerpos_se_detecta():
    # Dos cubos que solo comparten una arista giran entre sí.
    c = np.array([(x, y, z) for z in (0, 1) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))], float)
    x = np.vstack([c, c + (1, 1, 0)])
    con = np.array([range(8), range(8, 16)])
    con[1][[0, 4]] = [2, 6]
    usados, con = np.unique(con, return_inverse=True)
    malla = Malla(x[usados], [Bloque("hex8", con.reshape(2, 8))])
    a = Restricciones(len(usados))
    for d in np.eye(3):
        a.agregar(range(8), d)
    f = np.zeros_like(malla.nodos)
    f[-1] = 1
    with pytest.raises(Mecanismo, match="1 movimiento"):
        resolver(malla, {1: MaterialSolido(1e9, 0.3)}, a, f)


def test_apoyos_insuficientes_y_contradictorios(m):
    m.caja((0, 0, 0), (1, 1, 1)), m.mallado(0.5)
    m.apoyo(m.caras(x="min"), "ux")
    with pytest.raises(Mecanismo, match="3 movimiento"):
        m.resolver()
    m.apoyo(m.caras(x="min")), m.apoyo(m.aristas(x=0, y=0), ux=0.1)
    with pytest.raises(ErrorModelo, match="distintos"):
        m.resolver()


def test_errores_de_datos(m):
    a = m.caja((0, 0, 0), (1, 1, 1))
    m.apoyo(m.caras(x=0)), m.gravedad("z")
    with pytest.raises(ErrorModelo, match="densidad"):
        m.resolver()
    m.material("otro", 1e9)
    with pytest.raises(ErrorModelo, match="sin material"):
        m.resolver()
    for f in (
        lambda: m.material("x", 1e9, 0.5),
        lambda: m.caja((0, 0, 0), (1, 0, 1)),
        lambda: m.apoyo(m.caras(x=0), "uw"),
        lambda: m.presion(m.aristas(x=0), 1),
        lambda: m.presion(m.caras(x=0), float("nan")),
        lambda: m.mallado(orden=3),
        lambda: m.refinar(a, -1),
        lambda: m.estructurar(a, 0, 1, 1),
        lambda: m.asignar("nada", a),
    ):
        with pytest.raises(ErrorModelo):
            f()


def test_dos_modelos_a_la_vez(m):
    k = ModeloSolido()
    k.material("m", 1e9)
    for q, lado in ((m, 1.0), (k, 2.0)):
        q.caja((0, 0, 0), (lado,) * 3)
        q.mallado(lado / 2), q.apoyo(q.caras(x="min")), q.presion(q.caras(x="max"), 1.0)
    rm, rk = m.resolver(), k.resolver()
    assert rm.reaccion(m.caras(x="min"))[0] == pytest.approx(1)
    assert rk.reaccion(k.caras(x="min"))[0] == pytest.approx(4)
    k.cerrar()
    assert rk.volumen() == pytest.approx(8)


@pytest.mark.parametrize("hexaedros", [True, False])
def test_vtk_respeta_el_orden_de_los_nodos(m, tmp_path, hexaedros):
    a = m.caja((0, 0, 0), (1, 1, 1))
    m.mallado(0.6)
    if hexaedros:
        m.estructurar(a, 2, 1, 1)
    m.apoyo(m.caras(x=0)), m.presion(m.caras(x=1), 1.0)
    m.resolver().guardar_vtk(tmp_path / "a.vtk")
    lineas = (tmp_path / "a.vtk").read_text().splitlines()
    i = next(k for k, t in enumerate(lineas) if t.startswith("POINTS"))
    n = int(lineas[i].split()[1])
    x = np.array([list(map(float, t.split())) for t in lineas[i + 1 : i + 1 + n]])
    aristas = (
        [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
        if hexaedros
        else [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]
    )
    for t in lineas[i + 2 + n : i + 4 + n]:
        c = list(map(int, t.split()))[1:]
        e = 8 if hexaedros else 4
        for k, (p, q) in enumerate(aristas):
            assert np.allclose(x[c[e + k]], (x[c[p]] + x[c[q]]) / 2)
