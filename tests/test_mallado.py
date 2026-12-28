"""Métodos de malla: que empalmen, llenen el volumen y respeten lo que se pidió."""

import random
from collections import Counter

import gmsh
import numpy as np
import pytest

from myonx import ModelError, SolidModel
from myonx.formas import FORMAS
from myonx.mallador import avances
from myonx.solidos import MaterialSolido, Restricciones, solve
from myonx.validacion_mallado import CASOS


@pytest.fixture
def m():
    m = SolidModel()
    m.material("m", 200e9, 0.3, conductivity=50.0)
    yield m
    m.close()


@pytest.mark.parametrize("titulo, f", CASOS, ids=[t for t, _ in CASOS])
def test_validacion(titulo, f):
    for name, calculado, referencia, tol in f():
        assert calculado == pytest.approx(referencia, abs=tol * (1 + 1e-6)), name


def _tipos(mesh, body=None):
    r = Counter()
    for b in mesh.bloques:
        if body is None or b.body in body.ids:
            r[b.kind] += len(b.con)
    return r


def _volumen(mesh):
    v = 0.0
    for b in mesh.bloques:
        f, X = FORMAS[b.kind], mesh.nodes[b.con]
        for p, w in zip(*f.integracion):
            v += np.linalg.det(np.einsum("eni,nj->eij", X, f.dN(p)[0])).sum() * w
    return v


def _revisar(mesh, tol=1e-9):
    """Cada cara de un elemento la comparte otro o está en la frontera, no hay huecos ni encimados."""
    claves, _, _ = mesh.caras_de_elementos()
    unicas, veces = np.unique(claves, axis=0, return_counts=True)
    assert veces.max() <= 2
    superficie = set()
    for lista in mesh.faces.values():
        for kind, con in lista:
            q = np.sort(con[:, : 3 if kind.startswith("tri") else 4], 1)
            superficie |= {(-1, *c) if len(c) == 3 else tuple(c) for c in q.tolist()}
    assert set(map(tuple, unicas[veces == 1].tolist())) <= superficie <= set(map(tuple, unicas.tolist()))
    geometria = sum(gmsh.model.occ.getMass(3, i) for i in {b.body for b in mesh.bloques})
    assert _volumen(mesh) == pytest.approx(geometria, rel=tol)
    return mesh


def _parche(mesh):
    """Error al reproducir un campo lineal impuesto en la frontera: descubre elementos mal conectados."""
    borde = np.unique(np.concatenate([c.ravel() for lista in mesh.faces.values() for _, c in lista]))
    exacto = mesh.nodes @ (np.array([[1, 0.2, 0.3], [-0.1, 0.5, 0.4], [0.2, 0.1, -0.7]]) * 1e-3).T
    r = Restricciones(len(mesh.nodes))
    for k, d in enumerate(np.eye(3)):
        r.agregar(borde, d, exacto[borde, k])
    u = solve(mesh, {b.body: MaterialSolido(2e11, 0.3) for b in mesh.bloques}, r, np.zeros_like(exacto)).u
    return np.abs(u - exacto).max() / np.abs(exacto).max()


def _tres(m, size=0.4, order=1):
    c = [m.box((i, 0, 0), (1, 1, 1)) for i in range(3)]
    m.bond(*c), m.mesh_settings(size, order=order)
    return c


# ---- mezclas al azar ----------------------------------------------------------------
def _brida(m):
    a, b = m.cylinder((0, 0, 0), "z", 2, 0.5), m.cylinder((0, 0, 0.5), "z", 1.1, 1.5)
    h = m.cylinder((0, 0, -1), "z", 0.6, 5)
    m.subtract(b, h, keep=True), m.subtract(a, h)
    d = m.box((-2, -2, 2), (4, 4, 0.6))
    m.bond(a, b, d)
    return [a, b, d]


def _perno(m):
    a, b = m.box((0, 0, 0), (3, 2, 1)), m.cylinder((1.5, 1, -0.5), "z", 0.5, 2)
    m.subtract(a, b, keep=True), m.bond(a, b)
    return [a, b]


def _arco(m):
    a, d = m.cylinder((0, 0, 0), "z", 2, 1, angle=180), m.box((1, -1, 0), (1, 1, 1))
    m.subtract(a, m.cylinder((0, 0, -1), "z", 1, 3))
    c = [*m.split(a, (0, 0, 0), "x"), d]
    m.bond(*c)
    return c


METODOS = {
    "automatica": lambda m, c: m.automatic_mesh(c),
    "sweep": lambda m, c: m.sweep_mesh(c),
    "prisms": lambda m, c: m.sweep_mesh(c, layers=3, elements="prisms"),
    "frontal": lambda m, c: m.tetrahedra(c, algorithm="frontal"),
    "hxt": lambda m, c: m.tetrahedra(c, algorithm="hxt"),
    "dividir": lambda m, c: m.split_into_hexahedra(c),
    "ordenada": lambda m, c: m.mapped_mesh(c, 2, 3, 4),
    "layers": lambda m, c: m.inflation(m.faces(c), 0.01, 3, body=c),
    "packing": lambda m, c: m.face_mesh(m.faces(c)),
    "refine": lambda m, c: m.refine(m.faces(c), 0.2),
    "nada": lambda m, c: None,
}


@pytest.mark.parametrize("semilla", range(24))
def test_mezclas_al_azar(m, semilla):
    """Cualquier mezcla da una malla correcta o un error que se entiende; nunca una malla con huecos."""
    r = random.Random(semilla)
    bodies = [_tres, _brida, _perno, _arco][semilla % 4](m)
    m.mesh_settings(0.45, order=r.choice([1, 2]))
    try:
        for c in bodies:
            METODOS[r.choice(list(METODOS))](m, c)
        for c in r.sample(bodies, r.randrange(len(bodies) + 1)):
            m.generate_mesh(c)
        mesh = m.mesh
    except ModelError as e:
        assert "Error:" not in str(e)  # los de Gmsh serían nuestros
        return
    _revisar(mesh, 0.05)
    cuadratica = any(FORMAS[b.kind].edges for b in mesh.bloques)
    assert _parche(mesh) < (1e-4 if cuadratica else 1e-9)


def test_las_piramides_no_se_enciman(m):
    a, b = m.box((0, 0, 0), (1, 1, 1)), m.box((1, 0, 0), (1, 1, 1))
    m.bond(a, b)
    for n in (2, 3, 5):
        for t in (0.17, 0.23, 0.31):
            m.reset_mesh(), m.mesh_settings(t, order=1), m.mapped_mesh(a, n, n + 1, n)
            m.refine(m.faces(b, z="min"), 0.12)
            mesh = _revisar(m.generate_mesh())
            assert _tipos(mesh)["pir5"] == n * (n + 1) and mesh.quality["minimum"] > 0.15


# ---- malla ordenada y automática ------------------------------------------------------------
def test_automatica_elige_por_cuerpo(m):
    box, cil = m.box((0, 0, 0), (1, 1, 1)), m.cylinder((3, 0, 0), "z", 0.5, 1)
    sphere = m.sphere((6, 0, 0), 0.5)
    m.mesh_settings(0.25, order=1), m.automatic_mesh()
    mesh = m.generate_mesh()
    assert set(_tipos(mesh, box)) == {"hex8"} and _tipos(mesh, box)["hex8"] == 64
    assert set(_tipos(mesh, cil)) <= {"hex8", "pri6"} and set(_tipos(mesh, sphere)) == {"tet4"}
    m.automatic_mesh(sweep=False)
    assert set(_tipos(m.generate_mesh(), cil)) == {"tet4"}


def test_automatica_respeta_un_vecino_ordenado(m):
    a, b, c = _tres(m)
    m.mapped_mesh(a, 2, 5, 3), m.automatic_mesh(b, c)
    mesh = _revisar(m.generate_mesh())
    assert set(_tipos(mesh)) == {"hex8"} and _tipos(mesh, c)["hex8"] % 15 == 0


def test_automatica_con_divisiones_que_no_cuadran(m):
    a, b, c = _tres(m)
    m.automatic_mesh()
    m.divide_edges(m.edges(a, x=0, y=0), 3), m.divide_edges(m.edges(c, x=3, y=0), 5)
    _revisar(m.generate_mesh())


def test_concentrar_en_los_extremos(m):
    a = m.box((0, 0, 0), (1, 1, 1))
    m.mesh_settings(order=1), m.mapped_mesh(a, 4, 1, 1, ratio=(3, 1, 1), ends="x")
    x = np.unique(m.generate_mesh().nodes[:, 0].round(9))
    assert np.allclose(np.diff(x), np.array([1, 3, 3, 1]) / 8)


@pytest.mark.parametrize("toward, tamanos", [("cara", [1, 2, 4]), ("point", [4, 2, 1]), ("center", [2, 1, 2])])
def test_dividir_aristas_con_concentracion(m, toward, tamanos):
    m.box((0, 0, 0), (1, 1, 1))
    m.mesh_settings(0.5, order=1)
    region = {"cara": lambda: m.faces(x=0), "point": lambda: m.points(x=1, y=0, z=0), "center": lambda: "center"}[toward]()
    m.divide_edges(m.edges(y=0, z=0), 3, 2, region)
    n = m.generate_mesh().nodes
    x = np.sort(n[(abs(n[:, 1]) < 1e-9) & (abs(n[:, 2]) < 1e-9), 0])
    assert np.allclose(np.diff(x), np.array(tamanos) / sum(tamanos))


def test_avances():
    assert np.allclose(avances(4), [0, 0.25, 0.5, 0.75, 1])
    for q in (0.01, 100):  # sin desbordarse con muchas divisiones
        s = avances(1000, q)
        assert np.isfinite(s).all() and s[0] == 0 and s[-1] == 1


def test_ordenada_de_tetraedros_junto_a_otra(m):
    a, b, _ = _tres(m)
    m.mapped_mesh(a, 2, 3, 2, hexahedra=False), m.mapped_mesh(b, 4, 3, 2, hexahedra=False)
    mesh = _revisar(m.generate_mesh())
    assert set(_tipos(mesh)) == {"tet4"} and _tipos(mesh, a)["tet4"] == 72


# ---- barrido ---------------------------------------------------------------------------------
def test_barrer_una_placa_con_agujeros(m):
    p = m.box((0, 0, 0), (4, 3, 0.5))
    m.subtract(p, m.cylinder((1, 1, -1), "z", 0.5, 3), m.cylinder((3, 2, -1), "z", 0.4, 3))
    m.mesh_settings(0.3), m.sweep_mesh(p, layers=3, ratio=2)
    mesh = _revisar(m.generate_mesh(), 1e-3)
    assert set(_tipos(mesh)) == {"hex20", "pri15"} and _tipos(mesh)["hex20"] > 10 * _tipos(mesh)["pri15"]
    z = np.unique(mesh.nodes[np.concatenate([b.con[:, :8].ravel() for b in mesh.bloques if b.kind == "hex20"]), 2].round(9))
    assert np.allclose(sorted(np.diff(z)), np.array([1, 2, 4]) / 14)


@pytest.mark.parametrize("angle", [40, 200, 300])
def test_barrer_girando(m, angle):
    c = m.revolve([(1, 0, 0), (2, 0, 0), (2, 0, 1), (1.5, 0, 1.4), (1, 0, 1)], (0, 0, 0), "z", angle)
    m.rotate(c, point=(1, 2, 3), axis=(1, 1, 0), angle=35)
    m.mesh_settings(0.3), m.sweep_mesh(c, layers=angle // 10)
    _revisar(m.generate_mesh(), 1e-3)
    assert m.quality()["elements"] % (angle // 10) == 0


def test_barrer_oblicuo_y_desde_una_cara(m):
    c = m.extrude([(0, 0, 0), (3, 0, 0), (3, 1, 0), (1, 1, 0), (1, 3, 0), (0, 3, 0)], (0.5, 0.3, 2))
    m.mesh_settings(0.4, order=1), m.sweep_mesh(c, layers=4, source=m.faces(z="max"), ratio=2)
    z = np.unique(_revisar(m.generate_mesh()).nodes[:, 2].round(9))
    assert np.allclose(np.diff(z), 2 * np.array([8, 4, 2, 1]) / 15)


def test_barrer_con_huella_en_la_cara(m):
    a, b = m.box((0, 0, 0), (3, 3, 1)), m.cylinder((1.5, 1.5, 1), "z", 0.8, 1)
    m.bond(a, b), m.mesh_settings(0.5), m.sweep_mesh(a), m.sweep_mesh(b)
    assert "tet10" not in _tipos(_revisar(m.generate_mesh(), 1e-3))


def test_barrer_rechaza_lo_que_no_se_puede(m):
    c = m.sphere((0, 0, 0), 1)
    m.sweep_mesh(c)
    with pytest.raises(ModelError, match="no sweep path"):
        m.generate_mesh()


# ---- capas y división --------------------------------------------------------------------------
def test_capas_con_el_espesor_pedido(m):
    m.cylinder((0, 0, 0), "z", 1, 2)
    m.mesh_settings(0.4), m.inflation(m.faces(radius=1), 0.01, 3, 2)
    mesh = _revisar(m.generate_mesh(), 1e-3)
    assert _tipos(mesh)["pri15"] % 3 == 0 and _tipos(mesh)["tet10"] > 0
    r = np.hypot(*mesh.nodes[mesh.bloques[[b.kind for b in mesh.bloques].index("pri15")].con[:, :6].ravel(), :2].T)
    r = np.unique(r.round(7))
    assert np.allclose(r[r > 0.9], [0.93, 0.97, 0.99, 1.0])
    assert m.quality()["minimum"] > 0


def test_capas_en_una_esquina_y_junto_a_un_vecino(m):
    a, b, c = _tres(m)
    m.inflation(m.faces(b, z="min") + m.faces(b, z="max") + m.faces(b, y="max"), 0.01, 3)
    mesh = _revisar(m.generate_mesh())
    assert _tipos(mesh, c)["pir5"] and _tipos(mesh, b)["pri6"] and _parche(mesh) < 1e-9


def test_capas_que_siguen_en_el_vecino(m):
    a, b, c = _tres(m)
    m.inflation(m.faces(a, z="min") + m.faces(b, z="min"), 0.01, 3)
    mesh = _revisar(m.generate_mesh())
    assert _tipos(mesh, a)["pri6"] and _tipos(mesh, b)["pri6"] and _parche(mesh) < 1e-9


def test_capas_que_no_caben(m):
    m.box((0, 0, 0), (1, 1, 1))
    m.mesh_settings(0.4), m.inflation(m.faces(x=0), 0.3, 4, 2)
    with pytest.raises(ModelError, match="not fit"):
        m.generate_mesh()


def test_capas_en_una_cara_compartida(m):
    a, b, _ = _tres(m)
    junta = m.faces(a, x="max", internal=True)
    m.inflation(junta, 0.01, 2)
    with pytest.raises(ModelError, match="body"):
        m.generate_mesh()
    m.reset_mesh(), m.mesh_settings(0.4, order=1), m.inflation(junta, 0.01, 2, body=b)
    mesh = _revisar(m.generate_mesh())
    assert _tipos(mesh, b)["pri6"] and not _tipos(mesh, a)["pri6"]


def test_dividir_en_hexaedros(m):
    a, b = m.cylinder((0, 0, 0), "z", 1, 1), m.box((-2, -2, 1), (4, 4, 1))
    m.bond(a, b), m.mesh_settings(0.4), m.split_into_hexahedra(a)
    mesh = _revisar(m.generate_mesh(), 1e-3)
    assert set(_tipos(mesh, a)) == {"hex20"} and _tipos(mesh, b)["pir13"]
    m.divide_edges(m.edges(a, z=0), 9)
    with pytest.raises(ModelError, match="even number of divisions"):
        m.generate_mesh()


# ---- un sólido a la vez ---------------------------------------------------------------------------
def _nodos(mesh, body):
    n = np.unique(np.concatenate([b.con.ravel() for b in mesh.bloques if b.body in body.ids]))
    return np.unique(mesh.nodes[n].round(9), axis=0)


def test_mallar_un_solido_no_toca_los_demas(m):
    a, b, c = _tres(m)
    sola = m.generate_mesh(b)
    assert {x.body for x in sola.bloques} == b.ids and m._malla is None
    antes = _nodos(sola, b)
    m.mesh_settings(0.2)
    dos = m.generate_mesh(a)
    assert np.array_equal(_nodos(dos, b), antes)
    m.support(m.faces(x=0)), m.pressure(m.faces(x=3), 1e6)
    r = m.solve()  # completa el que falta y conserva los dos
    _revisar(r.mesh)
    assert np.array_equal(_nodos(r.mesh, b), antes) and np.array_equal(_nodos(r.mesh, a), _nodos(dos, a))
    # Rehacer uno con todo mallado deja igual a los otros.
    m.sweep_mesh(c, layers=7)
    otra = m.generate_mesh(c)
    _revisar(otra)
    assert m._malla is otra and np.array_equal(_nodos(otra, b), antes)


def test_mallar_todo_despues_de_uno(m):
    a, b, _ = _tres(m)
    m.generate_mesh()
    m.mesh_settings(0.25)
    antes = _nodos(m.generate_mesh(a), b)  # b conserva la malla general que ya tenía
    assert not np.array_equal(_nodos(m.generate_mesh(), b), antes)  # al pedir todo, b toma el tamaño nuevo
    m.box((9, 0, 0), (1, 1, 1))
    assert not m._piezas.volumenes


def test_mallar_un_solido_en_cada_analisis(m):
    a, b, _ = _tres(m)
    m.analysis("thermal"), m.generate_mesh(a)
    m.analysis("structural"), m.mesh_settings(0.2), m.generate_mesh(b)
    m.analysis("thermal")
    assert m._piezas.volumenes == a.ids
    m.analysis("structural")
    assert m._piezas.volumenes == b.ids
    _revisar(m.mesh)


def test_un_solido_deja_lugar_a_su_vecino_ordenado(m):
    a, b, _ = _tres(m)
    m.mapped_mesh(b, 3, 4, 5), m.generate_mesh(a)
    mesh = _revisar(m.mesh)
    assert _tipos(mesh, b)["hex8"] == 60 and _tipos(mesh, a)["pir5"] == 20


def test_errores_de_datos(m):
    a = m.box((0, 0, 0), (1, 1, 1))
    for f in (
        lambda: m.tetrahedra(a, algorithm="otro"), lambda: m.sweep_mesh(a, elements="tetrahedra"), lambda: m.sweep_mesh(a, layers=0),
        lambda: m.face_mesh(m.faces(), "circulos"), lambda: m.face_mesh(m.faces(), algorithm="hxt"),
        lambda: m.inflation(m.faces(), -1), lambda: m.inflation(m.faces(), 0.1, 0), lambda: m.divide_edges(m.edges(), 3, 2, "lado"),
        lambda: m.mapped_mesh(a, 1, 1, 1, ends="w"), lambda: m.generate_mesh("a"),
    ):  # fmt: skip
        with pytest.raises(ModelError):
            f()


# ---- hallazgos de la revisión --------------------------------------------------------------------
@pytest.mark.parametrize("size", [0.45, 0.5])
@pytest.mark.parametrize("order", [1, 2])
def test_cuadrilateros_en_una_pieza_redondeada(m, size, order):
    c = m.cylinder((0, 0, 0), "z", 1, 1)
    m.fillet(c, m.edges(c, z="max"), 0.2)
    m.mesh_settings(size, order=order), m.face_mesh(m.faces(c))
    assert _parche(_revisar(m.generate_mesh(), 0.05)) < (1e-9 if order == 1 else 1e-3)


@pytest.mark.parametrize("shape", ["sphere", "torus", "cone"])
@pytest.mark.parametrize("algorithm", [None, "meshadapt"])
def test_cuadrilateros_en_caras_cerradas(m, shape, algorithm):
    if shape == "sphere":
        m.sphere((0, 0, 0), 1)
    elif shape == "torus":
        m.torus((0, 0, 0), 2, 0.5)
    else:
        m.cone((0, 0, 0), (0, 0, 2), 1, 0)
    m.mesh_settings(0.3, order=1), m.face_mesh(m.faces(), "quadrilaterals", algorithm)
    assert _parche(_revisar(m.generate_mesh(), 0.1)) < 1e-9


def _de(m, body):
    p = m._piezas
    return p.posiciones()[p.elements[3, min(body.ids)]["tet4"]]


def test_un_ajuste_nuevo_rehace_lo_que_no_se_mallo_aparte(m):
    a, b, c = _tres(m)
    m.generate_mesh(), m.mesh_settings(0.15), m.generate_mesh(a)
    antes, vieja = _de(m, a), len(_de(m, b))
    m.mesh
    assert np.array_equal(_de(m, a), antes) and len(_de(m, b)) > 3 * vieja


def test_quitar_la_malla_de_un_solido(m):
    a, b, c = _tres(m)
    m.generate_mesh(b), m.generate_mesh(a)
    antes = _de(m, a)
    m.clear_mesh(b)
    assert m._piezas.volumenes == a.ids and np.array_equal(_de(m, a), antes)
    m.clear_mesh(b), m.refine(b, 0.2), m.generate_mesh(b)
    assert np.array_equal(_de(m, a), antes)
    _revisar(m.mesh, 1e-9)
    with pytest.raises(ModelError):
        m.clear_mesh()


def test_division_propia_en_una_arista_de_un_cuerpo_ordenado(m):
    a = m.box((0, 0, 0), (2, 1, 1))
    m.mapped_mesh(a, 4, 1, 1), m.mesh_settings(order=1)
    m.divide_edges(m.edges(y=0, z=0), 4, 3, m.points(x=0, y=0, z=0))
    x = _revisar(m.generate_mesh(), 1e-9).nodes
    assert np.sort(x[(x[:, 1] == 0) & (x[:, 2] == 0)][:, 0]) == pytest.approx([0, 0.05, 0.2, 0.65, 2])


def test_concentrar_hacia_algo_frente_al_centro(m):
    m.box((0, 0, 0), (2, 1, 1))
    b = m.box((0.9, 2, 0), (0.2, 1, 1))
    m.mesh_settings(order=1), m.divide_edges(m.edges(y="min", z="min"), 6, 2, m.faces(b))
    x = m.generate_mesh().nodes
    x = np.sort(x[(x[:, 1] == 0) & (x[:, 2] == 0)][:, 0])
    assert np.argmin(np.diff(x)) in (2, 3)
