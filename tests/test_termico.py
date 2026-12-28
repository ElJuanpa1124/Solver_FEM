import numpy as np
import pytest

from myonx.errores import ModelError
from myonx.geometria import SolidModel
from myonx.propiedades import tabla
from myonx.termico import _Red, interpolar
from myonx.validacion_termica import CASOS


@pytest.mark.parametrize("titulo, f", CASOS, ids=[t for t, _ in CASOS])
def test_validacion(titulo, f):
    for name, obtenido, referencia, tolerancia in f():
        assert abs(obtenido - referencia) <= tolerancia, name


@pytest.fixture
def m():
    model = SolidModel()
    yield model
    model.close()


def cubo(m, tam=0.3, order=2, hexa=False, **mat):
    c = m.box((0, 0, 0), (1, 1, 1))
    m.material("m", **{"E": 1000.0, "nu": 0.3, "conductivity": 2.0, "expansion": 1e-3, **mat})
    m.mesh_settings(tam, order=order)
    if hexa:
        m.mapped_mesh(c, 4, 4, 4)
    return c


def isostatico(m):
    m.support(m.points(x="min", y="min", z="min"), "fixed")
    m.support(m.points(x="max", y="min", z="min"), "uy uz")
    m.support(m.points(x="min", y="max", z="min"), "uz")


def test_tabla():
    t = tabla("k", [(0, 1), (10, 3)])
    assert t(np.array([-5.0, 5.0, 20.0])).tolist() == [1, 2, 3]
    # La integral sigue con el valor del extremo fuera de la tabla.
    assert t.integral(np.array([20.0])) - t.integral(np.array([0.0])) == pytest.approx(50)


@pytest.mark.parametrize("order", [1, 2])
def test_gradiente_lineal_no_da_esfuerzos(m, order):
    # Un campo lineal de temperatura en un cuerpo libre no produce esfuerzos.
    # El hexaedro lineal lo logra por los modos internos de la formulación mejorada.
    cubo(m, order=order, hexa=True)
    isostatico(m)
    m.apply_temperature(lambda x, y, z: 20 + 100 * x)
    assert m.solve().field("vm").max() <= 1e-8 * 1000 * 1e-3 * 100


@pytest.mark.parametrize("formulation", ["bbar", "full"])
def test_gradiente_lineal_converge_sin_modos_internos(m, formulation):
    # Sin ellos el hexaedro lineal no puede curvarse: el error baja al menos como el tamaño.
    c = cubo(m, order=1)
    isostatico(m)
    m.apply_temperature(lambda x, y, z: 20 + 100 * x)
    error = []
    for n in (3, 6):
        m.mapped_mesh(c, n, n, n)
        error.append(m.solve(formulation=formulation).field("vm").max())
    assert error[1] <= 0.55 * error[0]


def test_desplazamiento_con_gradiente(m):
    # Solución exacta: ux = a (g x² / 2 - g (y² + z²) / 2), uy = a g x y.
    cubo(m, hexa=True)
    for e in "xyz":
        m.support(m.points(x="min", y="min", z="min"), "u" + e)
    m.support(m.points(x="max", y="min", z="min"), "uy uz")
    m.support(m.points(x="min", y="max", z="min"), "uz")
    m.apply_temperature(lambda x, y, z: 20 + 100 * x)
    u, x = m.solve().u, m.mesh.nodes
    a = 1e-3 * 100
    assert np.allclose(u[:, 0], a * (x[:, 0] ** 2 - x[:, 1] ** 2 - x[:, 2] ** 2) / 2, atol=1e-9)
    assert np.allclose(u[:, 1], a * x[:, 0] * x[:, 1], atol=1e-9)


def test_campo_lineal_exacto_al_cambiar_de_malla(m):
    cubo(m, 0.25)
    m.temperature(m.faces(x="min"), 0.0), m.temperature(m.faces(x="max"), 100.0)
    r = m.solve_thermal()
    m.reset_mesh(), m.mesh_settings(0.4, order=1)
    isostatico(m)
    m.apply_temperature(r)
    e = m.solve()
    assert e.mesh is not r.mesh
    assert np.allclose(e.field("T"), 100 * e.mesh.nodes[:, 0], atol=1e-6)


def test_cuerpos_sueltos_que_se_tocan_conservan_su_temperatura(m):
    a, b = m.box((0, 0, 0), (1, 1, 1)), m.box((1, 0, 0), (1, 1, 1))
    m.material("m", 1000.0, conductivity=1.0, expansion=1e-3), m.mesh_settings(0.5)
    m.temperature(m.faces(a), 50.0), m.temperature(m.faces(b), 90.0)
    r = m.solve_thermal()
    m.mesh_settings(0.35)
    m.support(m.faces(x="min") + m.faces(x="max"), "fixed")
    m.apply_temperature(r)
    T, mesh = m.solve().field("T"), m.mesh
    for bl in mesh.bloques:
        esperado = 50 if mesh.nodes[bl.con].mean(axis=(0, 1))[0] < 1 else 90
        assert np.allclose(T[bl.con], esperado)


def test_transitorio_llega_al_permanente(m):
    cubo(m, 0.5, density=1.0, specific_heat=1.0, conductivity=[(0, 1), (100, 3)])
    m.temperature(m.faces(x="min"), 0.0), m.convection(m.faces(x="max"), 5.0, 100.0)
    p = m.solve_thermal()
    t = m.solve_transient(20, 20, initial=0.0)
    assert np.allclose(p.temperature(), t.temperature(), atol=1e-5)
    # Balance: lo que entra por convección sale por la cara fija.
    assert p.nodal_heat.sum() == pytest.approx(t.nodal_heat[-1].sum(), rel=1e-5)


def test_temperatura_del_instante_pedido(m):
    cubo(m, 0.5, density=1.0, specific_heat=1.0)
    m.temperature(m.faces(), [(0, 0), (10, 100)])
    r = m.solve_transient(10, 10, initial=0.0)
    assert r.temperature(5.0).max() == pytest.approx(50)
    assert r.temperature(2.5).max() == pytest.approx(25)
    isostatico(m)
    m.apply_temperature(r, time=5.0)
    assert m.solve().field("T").max() == pytest.approx(50)


def test_dilatacion_referida_a_otra_temperatura(m):
    # Tabla medida desde 0 °C y sólido montado a 100 °C.
    cubo(m, 0.5, expansion=[(0, 10e-6), (200, 20e-6)], T_expansion=0.0)
    isostatico(m)
    m.apply_temperature(200.0, stress_free=100.0)
    libre = m.solve().u[:, 0].max()
    assert libre == pytest.approx((20e-6 * 200 - 15e-6 * 100) / (1 + 15e-6 * 100), rel=2e-3)


def test_errores(m):
    c = cubo(m, 0.5)
    with pytest.raises(ModelError, match="undetermined"):
        m.heat_generation(c, 1.0), m.solve_thermal()
    with pytest.raises(ModelError, match="density"):
        m.solve_transient(1, 2)
    m.temperature(m.faces(x="min"), [(0, 0), (1, 5)])
    with pytest.raises(ModelError, match="solve_transient"):
        m.solve_thermal()


def test_h_negativo_en_el_tiempo(m):
    cubo(m, 0.5, density=1.0, specific_heat=1.0)
    m.convection(m.faces(x="min"), lambda t: 1 - t, 0.0)
    with pytest.raises(ModelError, match="negative"):
        m.solve_transient(2, 4)


def test_material_solo_mecanico_no_resuelve_calor(m):
    cubo(m, 0.5, conductivity=None)
    m.temperature(m.faces(x="min"), 0.0)
    with pytest.raises(ModelError, match="conductivity"):
        m.solve_thermal()


@pytest.mark.parametrize("nx, nz, p, H", [(10, 30, 0.5, 0.01), (6, 40, 2, 0.02)])
def test_interpola_en_elementos_alargados(m, nx, nz, p, H):
    c = m.box((0, 0, 0), (1, 0.2, H))
    m.material("m", conductivity=1.0), m.mapped_mesh(c, nx, 2, nz, ratio=(p, 1, 1))
    m.temperature(m.faces(x="min"), 0.0), m.temperature(m.faces(x="max"), 100.0)
    r = m.solve_thermal()
    x = np.random.default_rng(1).random((400, 3)) * (1, 0.2, H)
    assert np.allclose(interpolar(r.mesh, r.temperature(), x), 100 * x[:, 0], atol=1e-6)


def dos_cubos(m, tam):
    a, b = m.box((0, 0, 0), (1, 1, 1)), m.box((1, 0, 0), (1, 1, 1))
    m.material("m", 1000.0, conductivity=1.0, expansion=1e-3), m.mesh_settings(tam)
    return a, b


@pytest.mark.parametrize("caso", ["otro modelo", "partido", "bonded"])
def test_cuerpos_sueltos_con_resultado_de_otra_geometria(m, caso):
    a, b = dos_cubos(m, 0.5)
    m.temperature(m.faces(a), 50.0), m.temperature(m.faces(b), 90.0)
    r = m.solve_thermal()
    e = SolidModel() if caso == "otro modelo" else m
    if caso == "otro modelo":
        a, b = dos_cubos(e, 0.35)
    elif caso == "partido":
        m.split(b, (0, 0.5, 0), "y")
    else:
        m.mesh_settings(0.35), m.bond(a, b)
    e.support(e.faces(x="min") + e.faces(x="max"), "fixed")
    e.apply_temperature(r)
    T, mesh = e.solve().field("T"), e.mesh
    for bl in mesh.bloques:
        lado = mesh.nodes[bl.con].mean(axis=(0, 1))[0] < 1
        interior = np.abs(mesh.nodes[bl.con][..., 0] - 1) > 1e-9
        revisar = interior if caso == "bonded" else np.ones_like(interior)
        assert np.allclose(T[bl.con][revisar], 50 if lado else 90)
    if e is not m:
        e.close()


def test_bbar_sin_presion_falsa_con_gradiente(m):
    c = cubo(m, order=1, nu=0.4999)
    m.mapped_mesh(c, 6, 6, 6)
    isostatico(m)
    m.apply_temperature(lambda x, y, z: 20 + 100 * x)
    r = m.solve(formulation="bbar")
    assert max(np.abs(r.field(s)).max() for s in ("sx", "sy", "sz")) <= 5  # E a dT = 100


@pytest.mark.parametrize("method", ["euler", "crank-nicolson"])
def test_no_se_pierde_un_pulso_entre_pasos(m, method):
    cubo(m, 0.5, density=1.0, specific_heat=1.0, conductivity=100.0)
    m.heat_flow(m.faces(x="min"), [(0, 0), (4, 0), (4.5, 10), (5, 0)])
    r = m.solve_transient(10, 3, initial=0.0, method=method)
    T = r.temperature()
    assert _Red(r.mesh, r.materials).almacenado(0 * T, T).sum() == pytest.approx(5, rel=1e-9)
    m.clear_thermal_loads()
    m.heat_flow(m.faces(), lambda t: t**2)
    r = m.solve_transient(3, 3, initial=0.0, method="euler")
    assert r.at((0.5, 0.5, 0.5)) == pytest.approx(9, abs=0.05)


def test_avisa_si_la_temperatura_sale_del_rango(m):
    m.mapped_mesh(m.box((0, 0, 0), (0.05, 0.01, 0.01)), 10, 1, 1)
    m.material("m", conductivity=15.0, density=7800, specific_heat=500)
    m.temperature(m.faces(x="min"), 500.0)
    with pytest.warns(UserWarning, match="possible range"):
        r = m.solve_transient(0.1, 10)
    assert "Warning" in r.summary()
    assert not m.solve_transient(200, 20).warnings


def test_maximo_de_todo_el_proceso_aunque_no_se_guarde(m):
    cubo(m, 0.5, density=1.0, specific_heat=1.0)
    m.temperature(m.faces(x="min"), lambda t: 100 * np.sin(np.pi * t / 10))
    r = m.solve_transient(10, 10, initial=0.0, save_every=10)
    assert r.pico == (pytest.approx(100), pytest.approx(5))


def test_cargas_repetidas_y_entradas_invalidas(m):
    cubo(m, 0.5)
    m.convection(m.faces(x="min"), 5.0, 0.0), m.convection(m.faces(x="min"), 5.0, 0.0)
    with pytest.raises(ModelError, match="defined twice"):
        m.solve_thermal()
    m.clear_thermal_loads()
    m.temperature(m.faces(x="min"), 7.0)
    r = m.solve_thermal()
    for p in [(np.nan, 0, 0), (1, 0), (1.3, 0.5, 0.5)]:
        with pytest.raises(ModelError):
            r.at(p)
    for malo in (True, "30", float("nan")):
        with pytest.raises(ModelError):
            m.temperature(m.faces(x="max"), malo)
        with pytest.raises(ModelError):
            m.material("otro", 1.0, conductivity=malo)
        with pytest.raises(ModelError):
            m.material("otro", 1.0, T_expansion=malo)


# ---- convección según la temperatura ----------------------------------------------------
@pytest.mark.parametrize("varies_with", ["surface", "film", "difference"])
@pytest.mark.parametrize("kind", ["tabla", "función de un número"])
def test_conveccion_segun_la_temperatura(m, varies_with, kind):
    """Barra con flujo q: la temperatura de la superficie cumple q = h(x) (T - Ta)."""
    cubo(m, hexa=True)
    q, Ta = 400.0, 30.0
    pares = [(0.0, 4.0), (40.0, 6.0), (200.0, 14.0)]

    def h(x):
        return 4 + x / 20 if x < 40 else 6 + (x - 40) / 20  # la misma tabla; no acepta arreglos

    m.heat_flux(m.faces(z="min"), q)
    m.convection(m.faces(z="max"), pares if kind == "tabla" else h, Ta, varies_with=varies_with)
    r = m.solve_thermal()
    T = r.at((0.5, 0.5, 1))
    x = {"surface": T, "film": (T + Ta) / 2, "difference": T - Ta}[varies_with]
    assert h(x) * (T - Ta) == pytest.approx(q, rel=1e-6)
    assert r.at((0.5, 0.5, 0)) == pytest.approx(T + q / 2, rel=1e-6)


@pytest.mark.parametrize("method", ["euler", "crank-nicolson"])
def test_h_constante_da_lo_mismo_por_los_dos_caminos(m, method):
    cubo(m, hexa=True, density=1.0, specific_heat=5.0)
    casos = []
    for h, varies_with in ((3.0, "time"), (3.0, "surface"), (lambda x: 3.0, "difference")):
        m.clear_thermal_loads()
        m.temperature(m.faces(x="min"), 100.0)
        m.convection(m.faces(x="max"), h, [(0, 20), (2, 60)], varies_with=varies_with)
        casos.append(m.solve_transient(2.0, 8, 20.0, method=method))
    for r in casos[1:]:
        np.testing.assert_allclose(r.T, casos[0].T, rtol=1e-5)
        np.testing.assert_allclose(r.nodal_heat, casos[0].nodal_heat, atol=1e-4 * abs(casos[0].nodal_heat).max())


def test_conveccion_natural_puede_calentar(m):
    """Con el fluido más caliente, el calor entra; sin otra carga, el cuerpo llega a su temperatura."""
    cubo(m, density=1.0, specific_heat=5.0)
    m.convection(m.faces(), [(0, 0), (100, 10)], 120.0, varies_with="difference")
    T = m.solve_transient(5.0, 20, 20.0).T
    assert (np.diff(T.mean(1)) > 0).all() and T.max() <= 120.001
    np.testing.assert_allclose(m.solve_thermal().temperature(), 120.0, atol=1e-3)


def test_errores_de_h_segun_la_temperatura(m):
    cubo(m)
    cara = m.faces(z="max")
    with pytest.raises(ModelError, match="varies_with"):
        m.convection(cara, 5.0, 20.0, varies_with="espacio")
    with pytest.raises(ModelError, match="negative"):
        m.convection(cara, [(0, 5), (10, -1)], 20.0, varies_with="surface")
    m.convection(cara, lambda x: -1.0, 20.0, varies_with="surface")
    with pytest.raises(ModelError, match="negative"):
        m.solve_thermal()
    m.clear_thermal_loads()
    m.convection(cara, 0.0, 20.0, varies_with="difference")
    with pytest.raises(ModelError, match="undetermined"):
        m.solve_thermal()


@pytest.mark.parametrize("varies_with", ["surface", "difference"])
@pytest.mark.parametrize(
    "pares, q",
    [([(0, 0), (10, 0), (50, 50)], 30.0), ([(0, 0), (50, 0), (60, 50)], 300.0), ([(0, 0), (150, 0), (1150, 100)], 40.0)],
)
def test_conveccion_que_empieza_a_cierta_temperatura(m, pares, q, varies_with):
    """Con h = 0 en un tramo solo hay sujeción más allá de él."""
    cubo(m, hexa=True)
    m.heat_flux(m.faces(z="min"), q)
    m.convection(m.faces(z="max"), pares, 20.0, varies_with=varies_with)
    T = m.solve_thermal().at((0.5, 0.5, 1))
    x = T if varies_with == "surface" else T - 20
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
        m.clear_thermal_loads()
        m.heat_flux(m.faces(z="min"), q)
        m.convection(m.faces(z="max"), h, 20.0, varies_with="surface")
        T = m.solve_thermal().at((0.5, 0.5, 1))
        assert real(T) * (T - 20) == pytest.approx(q, rel=1e-5)
    m.clear_thermal_loads()
    m.convection(m.faces(z="max"), lambda T: "mucho", 20.0, varies_with="surface")
    with pytest.raises(ModelError, match="function for h"):
        m.solve_thermal()
    m.clear_thermal_loads()
    m.convection(m.faces(z="max"), [(0, 5), (50, 12)], 20.0)
    with pytest.raises(ModelError, match="set varies_with"):
        m.solve_thermal()
