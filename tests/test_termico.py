import numpy as np
import pytest

from estructural.errores import ErrorModelo
from estructural.geometria import ModeloSolido
from estructural.propiedades import tabla
from estructural.termico import _Red, interpolar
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


@pytest.mark.parametrize("nx, nz, p, H", [(10, 30, 0.5, 0.01), (6, 40, 2, 0.02)])
def test_interpola_en_elementos_alargados(m, nx, nz, p, H):
    c = m.caja((0, 0, 0), (1, 0.2, H))
    m.material("m", conductividad=1.0), m.estructurar(c, nx, 2, nz, progresion=(p, 1, 1))
    m.temperatura(m.caras(x="min"), 0.0), m.temperatura(m.caras(x="max"), 100.0)
    r = m.resolver_termico()
    x = np.random.default_rng(1).random((400, 3)) * (1, 0.2, H)
    assert np.allclose(interpolar(r.malla, r.temperatura(), x), 100 * x[:, 0], atol=1e-6)


def dos_cubos(m, tam):
    a, b = m.caja((0, 0, 0), (1, 1, 1)), m.caja((1, 0, 0), (1, 1, 1))
    m.material("m", 1000.0, conductividad=1.0, dilatacion=1e-3), m.mallado(tam)
    return a, b


@pytest.mark.parametrize("caso", ["otro modelo", "partido", "unidos"])
def test_cuerpos_sueltos_con_resultado_de_otra_geometria(m, caso):
    a, b = dos_cubos(m, 0.5)
    m.temperatura(m.caras(a), 50.0), m.temperatura(m.caras(b), 90.0)
    r = m.resolver_termico()
    e = ModeloSolido() if caso == "otro modelo" else m
    if caso == "otro modelo":
        a, b = dos_cubos(e, 0.35)
    elif caso == "partido":
        m.partir(b, (0, 0.5, 0), "y")
    else:
        m.mallado(0.35), m.unir_caras(a, b)
    e.apoyo(e.caras(x="min") + e.caras(x="max"), "fijo")
    e.aplicar_temperatura(r)
    T, malla = e.resolver().campo("T"), e.malla
    for bl in malla.bloques:
        lado = malla.nodos[bl.con].mean(axis=(0, 1))[0] < 1
        interior = np.abs(malla.nodos[bl.con][..., 0] - 1) > 1e-9
        revisar = interior if caso == "unidos" else np.ones_like(interior)
        assert np.allclose(T[bl.con][revisar], 50 if lado else 90)
    if e is not m:
        e.cerrar()


def test_bbar_sin_presion_falsa_con_gradiente(m):
    c = cubo(m, orden=1, nu=0.4999)
    m.estructurar(c, 6, 6, 6)
    isostatico(m)
    m.aplicar_temperatura(lambda x, y, z: 20 + 100 * x)
    r = m.resolver(formulacion="bbar")
    assert max(np.abs(r.campo(s)).max() for s in ("sx", "sy", "sz")) <= 5  # E a dT = 100


@pytest.mark.parametrize("metodo", ["euler", "crank-nicolson"])
def test_no_se_pierde_un_pulso_entre_pasos(m, metodo):
    cubo(m, 0.5, densidad=1.0, calor_especifico=1.0, conductividad=100.0)
    m.calor(m.caras(x="min"), [(0, 0), (4, 0), (4.5, 10), (5, 0)])
    r = m.resolver_transitorio(10, 3, inicial=0.0, metodo=metodo)
    T = r.temperatura()
    assert _Red(r.malla, r.materiales).almacenado(0 * T, T).sum() == pytest.approx(5, rel=1e-9)
    m.quitar_cargas_termicas()
    m.calor(m.caras(), lambda t: t**2)
    r = m.resolver_transitorio(3, 3, inicial=0.0, metodo="euler")
    assert r.en((0.5, 0.5, 0.5)) == pytest.approx(9, abs=0.05)


def test_avisa_si_la_temperatura_sale_del_rango(m):
    m.estructurar(m.caja((0, 0, 0), (0.05, 0.01, 0.01)), 10, 1, 1)
    m.material("m", conductividad=15.0, densidad=7800, calor_especifico=500)
    m.temperatura(m.caras(x="min"), 500.0)
    with pytest.warns(UserWarning, match="rango posible"):
        r = m.resolver_transitorio(0.1, 10)
    assert "Aviso" in r.resumen()
    assert not m.resolver_transitorio(200, 20).avisos


def test_maximo_de_todo_el_proceso_aunque_no_se_guarde(m):
    cubo(m, 0.5, densidad=1.0, calor_especifico=1.0)
    m.temperatura(m.caras(x="min"), lambda t: 100 * np.sin(np.pi * t / 10))
    r = m.resolver_transitorio(10, 10, inicial=0.0, guardar=10)
    assert r.pico == (pytest.approx(100), pytest.approx(5))


def test_cargas_repetidas_y_entradas_invalidas(m):
    cubo(m, 0.5)
    m.conveccion(m.caras(x="min"), 5.0, 0.0), m.conveccion(m.caras(x="min"), 5.0, 0.0)
    with pytest.raises(ErrorModelo, match="dos veces"):
        m.resolver_termico()
    m.quitar_cargas_termicas()
    m.temperatura(m.caras(x="min"), 7.0)
    r = m.resolver_termico()
    for p in [(np.nan, 0, 0), (1, 0), (1.3, 0.5, 0.5)]:
        with pytest.raises(ErrorModelo):
            r.en(p)
    for malo in (True, "30", float("nan")):
        with pytest.raises(ErrorModelo):
            m.temperatura(m.caras(x="max"), malo)
        with pytest.raises(ErrorModelo):
            m.material("otro", 1.0, conductividad=malo)
        with pytest.raises(ErrorModelo):
            m.material("otro", 1.0, T_dilatacion=malo)


# ---- convección según la temperatura ----------------------------------------------------
@pytest.mark.parametrize("segun", ["superficie", "pelicula", "diferencia"])
@pytest.mark.parametrize("tipo", ["tabla", "función de un número"])
def test_conveccion_segun_la_temperatura(m, segun, tipo):
    """Barra con flujo q: la temperatura de la superficie cumple q = h(x) (T - Ta)."""
    cubo(m, hexa=True)
    q, Ta = 400.0, 30.0
    pares = [(0.0, 4.0), (40.0, 6.0), (200.0, 14.0)]

    def h(x):
        return 4 + x / 20 if x < 40 else 6 + (x - 40) / 20  # la misma tabla; no acepta arreglos

    m.flujo_calor(m.caras(z="min"), q)
    m.conveccion(m.caras(z="max"), pares if tipo == "tabla" else h, Ta, segun=segun)
    r = m.resolver_termico()
    T = r.en((0.5, 0.5, 1))
    x = {"superficie": T, "pelicula": (T + Ta) / 2, "diferencia": T - Ta}[segun]
    assert h(x) * (T - Ta) == pytest.approx(q, rel=1e-6)
    assert r.en((0.5, 0.5, 0)) == pytest.approx(T + q / 2, rel=1e-6)


@pytest.mark.parametrize("metodo", ["euler", "crank-nicolson"])
def test_h_constante_da_lo_mismo_por_los_dos_caminos(m, metodo):
    cubo(m, hexa=True, densidad=1.0, calor_especifico=5.0)
    casos = []
    for h, segun in ((3.0, "tiempo"), (3.0, "superficie"), (lambda x: 3.0, "diferencia")):
        m.quitar_cargas_termicas()
        m.temperatura(m.caras(x="min"), 100.0)
        m.conveccion(m.caras(x="max"), h, [(0, 20), (2, 60)], segun=segun)
        casos.append(m.resolver_transitorio(2.0, 8, 20.0, metodo=metodo))
    for r in casos[1:]:
        np.testing.assert_allclose(r.T, casos[0].T, rtol=1e-5)
        np.testing.assert_allclose(r.calor_nodal, casos[0].calor_nodal, atol=1e-4 * abs(casos[0].calor_nodal).max())


def test_conveccion_natural_puede_calentar(m):
    """Con el fluido más caliente, el calor entra; sin otra carga, el cuerpo llega a su temperatura."""
    cubo(m, densidad=1.0, calor_especifico=5.0)
    m.conveccion(m.caras(), [(0, 0), (100, 10)], 120.0, segun="diferencia")
    T = m.resolver_transitorio(5.0, 20, 20.0).T
    assert (np.diff(T.mean(1)) > 0).all() and T.max() <= 120.001
    np.testing.assert_allclose(m.resolver_termico().temperatura(), 120.0, atol=1e-3)


def test_errores_de_h_segun_la_temperatura(m):
    cubo(m)
    cara = m.caras(z="max")
    with pytest.raises(ErrorModelo, match="segun"):
        m.conveccion(cara, 5.0, 20.0, segun="espacio")
    with pytest.raises(ErrorModelo, match="negativo"):
        m.conveccion(cara, [(0, 5), (10, -1)], 20.0, segun="superficie")
    m.conveccion(cara, lambda x: -1.0, 20.0, segun="superficie")
    with pytest.raises(ErrorModelo, match="negativo"):
        m.resolver_termico()
    m.quitar_cargas_termicas()
    m.conveccion(cara, 0.0, 20.0, segun="diferencia")
    with pytest.raises(ErrorModelo, match="indeterminada"):
        m.resolver_termico()


@pytest.mark.parametrize("segun", ["superficie", "diferencia"])
@pytest.mark.parametrize(
    "pares, q",
    [([(0, 0), (10, 0), (50, 50)], 30.0), ([(0, 0), (50, 0), (60, 50)], 300.0), ([(0, 0), (150, 0), (1150, 100)], 40.0)],
)
def test_conveccion_que_empieza_a_cierta_temperatura(m, pares, q, segun):
    """Con h = 0 en un tramo solo hay sujeción más allá de él."""
    cubo(m, hexa=True)
    m.flujo_calor(m.caras(z="min"), q)
    m.conveccion(m.caras(z="max"), pares, 20.0, segun=segun)
    T = m.resolver_termico().en((0.5, 0.5, 1))
    x = T if segun == "superficie" else T - 20
    assert np.interp(x, *zip(*pares)) * (T - 20) == pytest.approx(q, rel=1e-5)


def test_funciones_de_h_poco_comunes(m):
    cubo(m, hexa=True)

    def cambia_su_argumento(T):
        T[T < 50] = 50
        return 0.1 * T

    casos = [
        (cambia_su_argumento, lambda T: 0.1 * np.maximum(T, 50), 100.0),
        (lambda T: 20 - 0.2 * T, lambda T: 20 - 0.2 * T, 100.0),  # negativa lejos de la solución
        (lambda T: np.where(T < 150, 0, 0.1 * (T - 150)), lambda T: 0.1 * (T - 150), 400.0),
    ]
    for h, real, q in casos:
        m.quitar_cargas_termicas()
        m.flujo_calor(m.caras(z="min"), q)
        m.conveccion(m.caras(z="max"), h, 20.0, segun="superficie")
        T = m.resolver_termico().en((0.5, 0.5, 1))
        assert real(T) * (T - 20) == pytest.approx(q, rel=1e-5)
    m.quitar_cargas_termicas()
    m.conveccion(m.caras(z="max"), lambda T: "mucho", 20.0, segun="superficie")
    with pytest.raises(ErrorModelo, match="función de h"):
        m.resolver_termico()
    m.quitar_cargas_termicas()
    m.conveccion(m.caras(z="max"), [(0, 5), (50, 12)], 20.0)
    with pytest.raises(ErrorModelo, match="indica segun"):
        m.resolver_termico()
