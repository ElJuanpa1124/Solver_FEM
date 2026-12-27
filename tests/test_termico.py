import numpy as np
import pytest

from estructural.errores import ErrorModelo
from estructural.geometria import ModeloSolido
from estructural.propiedades import tabla
from estructural.validacion_termica import CASOS


@pytest.mark.parametrize("titulo, f", CASOS, ids=[t for t, _ in CASOS])
def test_validacion(titulo, f):
    for nombre, obtenido, referencia, tolerancia in f():
        assert abs(obtenido - referencia) <= tolerancia, nombre


@pytest.fixture
def m():
    modelo = ModeloSolido()
    yield modelo
    modelo.cerrar()


def cubo(m, tam=0.3, orden=2, hexa=False, **mat):
    c = m.caja((0, 0, 0), (1, 1, 1))
    m.material("m", **{"E": 1000.0, "nu": 0.3, "conductividad": 2.0, "dilatacion": 1e-3, **mat})
    m.mallado(tam, orden=orden)
    if hexa:
        m.estructurar(c, 4, 4, 4)
    return c


def isostatico(m):
    m.apoyo(m.puntos(x="min", y="min", z="min"), "fijo")
    m.apoyo(m.puntos(x="max", y="min", z="min"), "uy uz")
    m.apoyo(m.puntos(x="min", y="max", z="min"), "uz")


def test_tabla():
    t = tabla("k", [(0, 1), (10, 3)])
    assert t(np.array([-5.0, 5.0, 20.0])).tolist() == [1, 2, 3]
    # La integral sigue con el valor del extremo fuera de la tabla.
    assert t.integral(np.array([20.0])) - t.integral(np.array([0.0])) == pytest.approx(50)


@pytest.mark.parametrize("orden", [1, 2])
def test_gradiente_lineal_no_da_esfuerzos(m, orden):
    # Un campo lineal de temperatura en un cuerpo libre no produce esfuerzos.
    # El hexaedro lineal lo logra por los modos internos de la formulación mejorada.
    cubo(m, orden=orden, hexa=True)
    isostatico(m)
    m.aplicar_temperatura(lambda x, y, z: 20 + 100 * x)
    assert m.resolver().campo("vm").max() <= 1e-8 * 1000 * 1e-3 * 100


@pytest.mark.parametrize("formulacion", ["bbar", "completa"])
def test_gradiente_lineal_converge_sin_modos_internos(m, formulacion):
    # Sin ellos el hexaedro lineal no puede curvarse: el error baja al menos como el tamaño.
    c = cubo(m, orden=1)
    isostatico(m)
    m.aplicar_temperatura(lambda x, y, z: 20 + 100 * x)
    error = []
    for n in (3, 6):
        m.estructurar(c, n, n, n)
        error.append(m.resolver(formulacion=formulacion).campo("vm").max())
    assert error[1] <= 0.55 * error[0]


def test_desplazamiento_con_gradiente(m):
    # Solución exacta: ux = a (g x² / 2 - g (y² + z²) / 2), uy = a g x y.
    cubo(m, hexa=True)
    for e in "xyz":
        m.apoyo(m.puntos(x="min", y="min", z="min"), "u" + e)
    m.apoyo(m.puntos(x="max", y="min", z="min"), "uy uz")
    m.apoyo(m.puntos(x="min", y="max", z="min"), "uz")
    m.aplicar_temperatura(lambda x, y, z: 20 + 100 * x)
    u, x = m.resolver().u, m.malla.nodos
    a = 1e-3 * 100
    assert np.allclose(u[:, 0], a * (x[:, 0] ** 2 - x[:, 1] ** 2 - x[:, 2] ** 2) / 2, atol=1e-9)
    assert np.allclose(u[:, 1], a * x[:, 0] * x[:, 1], atol=1e-9)


def test_campo_lineal_exacto_al_cambiar_de_malla(m):
    cubo(m, 0.25)
    m.temperatura(m.caras(x="min"), 0.0), m.temperatura(m.caras(x="max"), 100.0)
    r = m.resolver_termico()
    m.reiniciar_malla(), m.mallado(0.4, orden=1)
    isostatico(m)
    m.aplicar_temperatura(r)
    e = m.resolver()
    assert e.malla is not r.malla
    assert np.allclose(e.campo("T"), 100 * e.malla.nodos[:, 0], atol=1e-6)


def test_cuerpos_sueltos_que_se_tocan_conservan_su_temperatura(m):
    a, b = m.caja((0, 0, 0), (1, 1, 1)), m.caja((1, 0, 0), (1, 1, 1))
    m.material("m", 1000.0, conductividad=1.0, dilatacion=1e-3), m.mallado(0.5)
    m.temperatura(m.caras(a), 50.0), m.temperatura(m.caras(b), 90.0)
    r = m.resolver_termico()
    m.mallado(0.35)
    m.apoyo(m.caras(x="min") + m.caras(x="max"), "fijo")
    m.aplicar_temperatura(r)
    T, malla = m.resolver().campo("T"), m.malla
    for bl in malla.bloques:
        esperado = 50 if malla.nodos[bl.con].mean(axis=(0, 1))[0] < 1 else 90
        assert np.allclose(T[bl.con], esperado)


def test_transitorio_llega_al_permanente(m):
    cubo(m, 0.5, densidad=1.0, calor_especifico=1.0, conductividad=[(0, 1), (100, 3)])
    m.temperatura(m.caras(x="min"), 0.0), m.conveccion(m.caras(x="max"), 5.0, 100.0)
    p = m.resolver_termico()
    t = m.resolver_transitorio(20, 20, inicial=0.0)
    assert np.allclose(p.temperatura(), t.temperatura(), atol=1e-5)
    # Balance: lo que entra por convección sale por la cara fija.
    assert p.calor_nodal.sum() == pytest.approx(t.calor_nodal[-1].sum(), rel=1e-5)


def test_temperatura_del_instante_pedido(m):
    cubo(m, 0.5, densidad=1.0, calor_especifico=1.0)
    m.temperatura(m.caras(), [(0, 0), (10, 100)])
    r = m.resolver_transitorio(10, 10, inicial=0.0)
    assert r.temperatura(5.0).max() == pytest.approx(50)
    assert r.temperatura(2.5).max() == pytest.approx(25)
    isostatico(m)
    m.aplicar_temperatura(r, tiempo=5.0)
    assert m.resolver().campo("T").max() == pytest.approx(50)


def test_dilatacion_referida_a_otra_temperatura(m):
    # Tabla medida desde 0 °C y sólido montado a 100 °C.
    cubo(m, 0.5, dilatacion=[(0, 10e-6), (200, 20e-6)], T_dilatacion=0.0)
    isostatico(m)
    m.aplicar_temperatura(200.0, sin_esfuerzos=100.0)
    libre = m.resolver().u[:, 0].max()
    assert libre == pytest.approx((20e-6 * 200 - 15e-6 * 100) / (1 + 15e-6 * 100), rel=2e-3)


def test_errores(m):
    c = cubo(m, 0.5)
    with pytest.raises(ErrorModelo, match="indeterminada"):
        m.generacion(c, 1.0), m.resolver_termico()
    with pytest.raises(ErrorModelo, match="densidad"):
        m.resolver_transitorio(1, 2)
    m.temperatura(m.caras(x="min"), [(0, 0), (1, 5)])
    with pytest.raises(ErrorModelo, match="transitorio"):
        m.resolver_termico()


def test_h_negativo_en_el_tiempo(m):
    cubo(m, 0.5, densidad=1.0, calor_especifico=1.0)
    m.conveccion(m.caras(x="min"), lambda t: 1 - t, 0.0)
    with pytest.raises(ErrorModelo, match="negativo"):
        m.resolver_transitorio(2, 4)


def test_material_solo_mecanico_no_resuelve_calor(m):
    cubo(m, 0.5, conductividad=None)
    m.temperatura(m.caras(x="min"), 0.0)
    with pytest.raises(ErrorModelo, match="conductividad"):
        m.resolver_termico()
