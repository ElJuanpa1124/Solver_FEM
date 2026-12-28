import math

import numpy as np
import pytest

from myonx import ModelError, MechanismError, SolidModel
from myonx.mesh import Bloque, Malla
from myonx.solidos import MaterialSolido, Restricciones, solve
from myonx.validacion_solidos import CASOS


@pytest.fixture
def m():
    m = SolidModel()
    m.material("m", 200e9, 0.3)
    yield m
    m.close()


@pytest.mark.parametrize("titulo, f", CASOS, ids=[t for t, _ in CASOS])
def test_validacion(titulo, f):
    for name, calculado, referencia, tol in f():
        assert calculado == pytest.approx(referencia, abs=tol * (1 + 1e-6)), name


# ---- geometría ----------------------------------------------------------------
def test_booleanas_y_referencias(m):
    a, b = m.box((0, 0, 0), (2, 1, 1)), m.box((1, 0, 0), (2, 1, 1))
    c = m.copy(a, (0, 5, 0))
    m.subtract(a, b, keep=True)
    assert a.volume == pytest.approx(1) and b.volume == pytest.approx(2)
    m.unite(a, b)
    assert a.volume == pytest.approx(3) and not b.ids
    with pytest.raises(ModelError, match="no longer exists"):
        m.move(b, vector=(1, 0, 0))
    d = m.box((0, 5, 0), (0.5, 1, 1))
    m.intersect(c, d)
    assert c.volume == pytest.approx(0.5)
    m.rotate(c, point=(0, 5, 0), axis="z", angle=90)
    assert np.allclose(c.center, (-0.5, 5.25, 0.5))


def test_restar_que_deja_dos_pedazos(m):
    a, b = m.box((0, 0, 0), (3, 1, 1)), m.box((0, 3, 0), (1, 1, 1))
    m.subtract(a, m.box((1, -1, -1), (1, 9, 9)))
    assert len(a.ids) == 2 and a.volume == pytest.approx(2) and b.volume == pytest.approx(1)


def test_extremos_con_caras_curvas(m):
    a = m.box((0, 0, 0), (1, 1, 1))
    m.fillet(a, m.edges(x="max", z="max"), 0.3)
    assert m.faces(x="max").measure == pytest.approx(0.7) and m.faces(z="max").measure == pytest.approx(0.7)


def test_partir_ordena_y_conserva_volumen(m):
    a = m.box((0, 0, 0), (1, 1, 1))
    n = np.array([1.0, 1.0, 0.5])
    p, q = m.split(a, (0.4, 0.4, 0.4), n)
    assert p.volume + q.volume == pytest.approx(1) and a.volume == pytest.approx(1)
    assert p.center @ n < q.center @ n
    assert len(m.faces(internal=True) - m.faces()) == 1
    r, s = m.split(q, (0, 0, 0.5), "z")
    assert a.ids == p.ids | r.ids | s.ids and q.ids == r.ids | s.ids
    with pytest.raises(ModelError, match="does not cut"):
        m.split(p, (9, 0, 0), "x")


def test_partir_sin_unir_deja_cuerpos_sueltos(m):
    a = m.box((0, 0, 0), (1, 1, 1))
    p, q = m.split(a, (0.5, 0, 0), "x", bonded=False)
    m.mesh_settings(0.5), m.support(m.faces(x="min")), m.force(m.faces(x="max"), (1, 0, 0))
    with pytest.raises(MechanismError):
        m.solve()
    m.bond(p, q)
    assert m.solve().reaction(m.faces(x="min"))[0] == pytest.approx(-1)


def test_unir_caras_rechaza_traslapes_y_huecos(m):
    with pytest.raises(ModelError, match="overlap"):
        m.bond(m.box((0, 0, 0), (1, 1, 1)), m.box((0.5, 0, 0), (1, 1, 1)))
    with pytest.raises(ModelError, match="share no face"):
        m.bond(m.box((5, 0, 0), (1, 1, 1)), m.box((6.1, 0, 0), (1, 1, 1)))


def test_unir_caras_de_distinto_tamano(m):
    a, b = m.box((0, 0, 0), (1, 1, 0.2)), m.box((0.4, 0.4, 0.2), (0.2, 0.2, 0.5))
    union = m.bond(a, b)
    assert union.measure == pytest.approx(0.04)
    assert m.faces(a, z=0.2).measure == pytest.approx(0.96)


def test_redondeo_y_chaflan(m):
    a = m.box((0, 0, 0), (1, 1, 1))
    m.fillet(a, m.edges(x=0, y=0), 0.2)
    v = 1 - (1 - math.pi / 4) * 0.04
    assert a.volume == pytest.approx(v) and len(m.faces(radius=0.2)) == 1
    m.chamfer(a, m.edges(x=1, y=1), 0.1)
    assert a.volume == pytest.approx(v - 0.005)


def test_extruir_y_revolucionar(m):
    a = m.extrude([(0, 0), (2, 0), (2, 1), (0, 1)], (0, 0, 3), holes=[[(0.5, 0.2), (1, 0.2), (1, 0.7), (0.5, 0.7)]])
    assert a.volume == pytest.approx((2 - 0.25) * 3)
    perfil = [(1, 0, 0), (2, 0, 0), (2, 0, 1), (1, 0, 1)]
    for angle in (90, 270, 360):
        b = m.revolve(perfil, (0, 0, 0), "z", angle)
        assert b.volume == pytest.approx(3 * math.pi * angle / 360, rel=1e-6)


def test_importar_step_con_unidades(m, tmp_path):
    m.box((0, 0, 0), (10, 20, 30))
    m.export_cad(tmp_path / "a.step")
    k = SolidModel()
    assert k.import_cad(tmp_path / "a.step")[0].volume == pytest.approx(6000)
    assert k.import_cad(tmp_path / "a.step", "M")[0].volume == pytest.approx(6e-6)
    with pytest.raises(ModelError, match="not found"):
        k.import_cad(tmp_path / "b.step")
    k.close()


def test_selecciones(m):
    a = m.box((0, 0, 0), (1, 2, 3))
    m.subtract(a, m.cylinder((0.5, 1, -1), "z", 0.25, 9))
    assert len(m.faces()) == 7
    assert m.faces(normal="z").measure == pytest.approx(2 * (2 - math.pi / 16))
    assert m.faces(x="max").measure == pytest.approx(6)
    assert len(m.faces(radius=0.25)) == 1 and len(m.edges(radius=0.25)) == 2
    assert len(m.edges(direction="z", x=0)) == 2
    assert len(m.points(x=0, y=0)) == 2
    assert len(m.faces() - m.faces(normal="x") - m.faces(normal="y")) == 3
    assert len(m.faces(near=((1, 1, 1.5), 0.01))) == 1
    with pytest.raises(ModelError, match="is empty"):
        m.pressure(m.faces(x=7), 1)
    with pytest.raises(ModelError, match="filter"):
        m.faces(w=1)


def test_las_selecciones_siguen_a_la_geometria(m):
    a = m.box((0, 0, 0), (1, 1, 1))
    m.mesh_settings(0.5)
    m.support(m.faces(x="min")), m.pressure(m.faces(x="max"), -3.0)
    m.split(a, (0, 0.5, 0), "y")
    assert m.solve().reaction(m.faces(x="min"))[0] == pytest.approx(-3)


# ---- malla ----------------------------------------------------------------------
def _tamanos(mesh, inside):
    x = np.concatenate([mesh.nodes[b.con[:, :4]] for b in mesh.bloques])
    x = x[inside(x.mean(1))]
    return np.linalg.norm(x[:, 1] - x[:, 0], axis=1).mean()


@pytest.mark.parametrize("region", ["cara", "box", "sphere", "body", "point"])
def test_refinar(m, region):
    a = m.box((0, 0, 0), (1, 1, 1))
    p, _ = m.split(a, (0.2, 0, 0), "x")
    z = {
        "cara": lambda: m.faces(x=0), "box": lambda: ((0, 0, 0), (0.2, 1, 1)),
        "sphere": lambda: ((0, 0, 0), 0.25), "body": lambda: p, "point": lambda: m.points(x=0, y=0, z=0),
    }[region]()  # fmt: skip
    m.mesh_settings(0.3), m.refine(z, 0.05, transition=0.3)
    mesh = m.generate_mesh()
    near = _tamanos(mesh, lambda c: np.linalg.norm(c, axis=1) < 0.15)
    lejos = _tamanos(mesh, lambda c: c[:, 0] > 0.7)
    assert near < 0.09 and lejos > 2.5 * near


def test_estructurar_con_progresion(m):
    a = m.box((0, 0, 0), (1, 1, 1))
    m.mesh_settings(order=1), m.mapped_mesh(a, 4, 2, 3, ratio=(2, 1, 1))
    mesh = m.generate_mesh()
    assert mesh.elements == 24 and mesh.bloques[0].kind == "hex8"
    x = np.unique(mesh.nodes[:, 0].round(9))
    assert np.allclose(np.diff(x), np.array([1, 2, 4, 8]) / 15)


def test_dividir_aristas(m):
    m.box((0, 0, 0), (1, 1, 1))
    m.mesh_settings(0.5, order=1), m.divide_edges(m.edges(x=0, y=0), 7)
    mesh = m.generate_mesh()
    n = mesh.nodes
    assert ((abs(n[:, 0]) < 1e-9) & (abs(n[:, 1]) < 1e-9)).sum() == 8


def test_estructurar_rechaza_formas_no_aptas(m):
    c = m.cylinder((0, 0, 0), "z", 1, 1)
    m.mapped_mesh(c, 2, 2, 2)
    with pytest.raises(ModelError, match="six faces"):
        m.generate_mesh()


# ---- análisis --------------------------------------------------------------------
def test_directo_e_iterativo_coinciden(m):
    m.box((0, 0, 0), (1, 0.3, 0.2)), m.mesh_settings(0.08)
    m.support(m.faces(x="min")), m.support(m.faces(y="min"), "normal"), m.force(m.faces(x="max"), (1e3, 0, 2e3))
    a, b = m.solve(method="direct"), m.solve(method="iterative")
    assert np.allclose(a.u, b.u, atol=1e-7 * np.abs(a.u).max())
    assert np.abs(a.equilibrium()).max() < 1e-4 and np.abs(b.equilibrium()).max() < 1e-4


def test_desplazamiento_impuesto(m):
    a = m.box((0, 0, 0), (1, 1, 1))
    m.mesh_settings(order=1), m.mapped_mesh(a, 2, 2, 2)
    for e in "xyz":
        m.support(m.faces(**{e: "min"}), "normal")
    m.support(m.faces(x="max"), ux=1e-3)
    r = m.solve()
    assert r.field("sx") == pytest.approx(200e6) and r.reaction(m.faces(x="max"))[0] == pytest.approx(200e6)


def test_bisagra_entre_cuerpos_se_detecta():
    # Dos cubos que solo comparten una arista giran entre sí.
    c = np.array([(x, y, z) for z in (0, 1) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))], float)
    x = np.vstack([c, c + (1, 1, 0)])
    con = np.array([range(8), range(8, 16)])
    con[1][[0, 4]] = [2, 6]
    usados, con = np.unique(con, return_inverse=True)
    mesh = Malla(x[usados], [Bloque("hex8", con.reshape(2, 8))])
    a = Restricciones(len(usados))
    for d in np.eye(3):
        a.agregar(range(8), d)
    f = np.zeros_like(mesh.nodes)
    f[-1] = 1
    with pytest.raises(MechanismError, match="1 rigid"):
        solve(mesh, {1: MaterialSolido(1e9, 0.3)}, a, f)


def test_apoyos_insuficientes_y_contradictorios(m):
    m.box((0, 0, 0), (1, 1, 1)), m.mesh_settings(0.5)
    m.support(m.faces(x="min"), "ux")
    with pytest.raises(MechanismError, match="3 rigid"):
        m.solve()
    m.support(m.faces(x="min")), m.support(m.edges(x=0, y=0), ux=0.1)
    with pytest.raises(ModelError, match="different"):
        m.solve()


def test_errores_de_datos(m):
    a = m.box((0, 0, 0), (1, 1, 1))
    m.support(m.faces(x=0)), m.gravity("z")
    with pytest.raises(ModelError, match="density"):
        m.solve()
    m.material("otro", 1e9)
    with pytest.raises(ModelError, match="no material"):
        m.solve()
    for f in (
        lambda: m.material("x", 1e9, 0.5),
        lambda: m.box((0, 0, 0), (1, 0, 1)),
        lambda: m.support(m.faces(x=0), "uw"),
        lambda: m.pressure(m.edges(x=0), 1),
        lambda: m.pressure(m.faces(x=0), float("nan")),
        lambda: m.mesh_settings(order=3),
        lambda: m.refine(a, -1),
        lambda: m.mapped_mesh(a, 0, 1, 1),
        lambda: m.assign("nada", a),
    ):
        with pytest.raises(ModelError):
            f()


def test_dos_modelos_a_la_vez(m):
    k = SolidModel()
    k.material("m", 1e9)
    for q, lado in ((m, 1.0), (k, 2.0)):
        q.box((0, 0, 0), (lado,) * 3)
        q.mesh_settings(lado / 2), q.support(q.faces(x="min")), q.pressure(q.faces(x="max"), 1.0)
    rm, rk = m.solve(), k.solve()
    assert rm.reaction(m.faces(x="min"))[0] == pytest.approx(1)
    assert rk.reaction(k.faces(x="min"))[0] == pytest.approx(4)
    k.close()
    assert rk.volume() == pytest.approx(8)


@pytest.mark.parametrize("hexahedra", [True, False])
def test_vtk_respeta_el_orden_de_los_nodos(m, tmp_path, hexahedra):
    a = m.box((0, 0, 0), (1, 1, 1))
    m.mesh_settings(0.6)
    if hexahedra:
        m.mapped_mesh(a, 2, 1, 1)
    m.support(m.faces(x=0)), m.pressure(m.faces(x=1), 1.0)
    m.solve().save_vtk(tmp_path / "a.vtk")
    lineas = (tmp_path / "a.vtk").read_text().splitlines()
    i = next(k for k, t in enumerate(lineas) if t.startswith("POINTS"))
    n = int(lineas[i].split()[1])
    x = np.array([list(map(float, t.split())) for t in lineas[i + 1 : i + 1 + n]])
    edges = (
        [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
        if hexahedra
        else [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]
    )
    for t in lineas[i + 2 + n : i + 4 + n]:
        c = list(map(int, t.split()))[1:]
        e = 8 if hexahedra else 4
        for k, (p, q) in enumerate(edges):
            assert np.allclose(x[c[e + k]], (x[c[p]] + x[c[q]]) / 2)


# ---- uniones que sobreviven a operaciones posteriores ------------------------------
def _rigidez(m):
    """Fuerza para estirar 1e-3 el modelo entre sus dos extremos en x."""
    m.mesh_settings(0.4)
    m.support(m.faces(x="min")), m.support(m.faces(x="max"), ux=1e-3)
    return m.solve().reaction(m.faces(x="max"))[0]


def _dos(m):
    return m.box((0, 0, 0), (1, 1, 1)), m.box((1, 0, 0), (1, 1, 1))


def _partir_pegado(m):
    a, b = _dos(m)
    m.bond(a, b), m.split(a, (0, 0, 0.5), "z")


def _partir_dos_veces(m):
    a = m.box((0, 0, 0), (2, 1, 1))
    _, q = m.split(a, (1, 0, 0), "x")
    m.split(q, (0, 0, 0.5), "z")


def _unir_en_cadena(m):
    a, b = _dos(m)
    m.bond(a, b)
    q1, q2 = m.split(b, (0, 0.5, 0), "y")
    m.unite(q1, q2)


def _fundir_vecino(m):
    a, b = m.box((0, 0, 0), (1, 1, 1)), m.box((1, 0, 0), (1, 1, 0.5))
    m.bond(a, b), m.unite(b, m.box((1, 0, 0.5), (1, 1, 0.5)))


@pytest.mark.parametrize("armar", [_partir_pegado, _partir_dos_veces, _unir_en_cadena, _fundir_vecino])
def test_la_union_sobrevive_a_otras_operaciones(m, armar):
    k = SolidModel()
    k.material("m", 200e9, 0.3)
    k.box((0, 0, 0), (2, 1, 1))
    referencia = _rigidez(k)
    k.close()
    armar(m)
    assert _rigidez(m) == pytest.approx(referencia, rel=0.01)


def test_restar_en_la_union(m):
    a, b = _dos(m)
    m.bond(a, b)
    m.subtract(a, m.cylinder((-1, 0.5, 0.5), "x", 0.2, 3))
    assert (m.faces(internal=True) - m.faces()).measure == pytest.approx(1 - math.pi * 0.04)


def test_unir_caras_sobre_una_junta(m):
    a, b = _dos(m)
    m.bond(a, b)
    c = m.box((0.5, 0, 1), (1, 1, 1))
    # c también toca a a, que quedaría pegado sin haberlo pedido.
    with pytest.raises(ModelError, match="single call"):
        m.bond(b, c)
    m.bond(a, b, c)
    assert (m.faces(internal=True) - m.faces()).measure == pytest.approx(2)


def test_no_pega_en_silencio_lo_que_estaba_suelto(m):
    a, b = _dos(m)
    c = m.box((0, 0, 1), (2, 1, 1))
    m.bond(a, c)
    with pytest.raises(ModelError, match="move them together"):
        m.move(a, vector=(1, 0, 0))
    with pytest.raises(ModelError, match="bonded=False"):
        m.split(c, (1, 0, 0), "x", bonded=False)
    assert not (m.faces(b, internal=True).ids & m.faces(a, internal=True).ids)


def test_partir_sueltos_actualiza_las_demas_referencias(m):
    a = m.box((0, 0, 0), (1, 1, 1))
    p, _ = m.split(a, (0.5, 0, 0), "x", bonded=False)
    m.split(p, (0, 0.5, 0), "y", bonded=False)
    assert a.volume == pytest.approx(1) and p.volume == pytest.approx(0.5) and len(a.ids) == 3


def test_material_sigue_a_los_pedazos(m):
    m.material("al", 70e9)
    a, b = m.box((0, 0, 0), (1, 1, 1)), m.box((1, 0, 0), (1, 1, 1))
    m.assign("m", a), m.assign("al", b)
    p, q = m.split(b, (1.5, 0, 0), "x")
    m.unite(a, p)
    assert b.volume == pytest.approx(0.5) and a.volume == pytest.approx(1.5) and not p.ids
    c = m.copy(q, (0, 5, 0))
    de = m._material_por_volumen(a.ids | q.ids | c.ids)
    assert [de[next(iter(x.ids))].E.y[0] for x in (a, q, c)] == [200e9, 70e9, 70e9]


def test_extremos_de_un_cuerpo_pegado(m):
    a, b = _dos(m)
    m.bond(a, b)
    assert not m.faces(a, x="max").ids and len(m.faces(a, x="max", internal=True)) == 1


@pytest.mark.parametrize("lado", [1e-3, 5e-3, 1e3, 1e5])
def test_selecciones_en_cualquier_escala(m, lado):
    m.box((0, 0, 0), (lado,) * 3)
    assert all(len(m.faces(**{e: v})) == 1 for e in "xyz" for v in ("min", "max", 0))


def test_gmsh_sigue_util_despues_de_un_error(m):
    c = m.box((0, 0, 0), (1, 1, 1))
    m.mapped_mesh(c, 4, 4, 4), m.divide_edges(m.edges(x=0, y=0), 7)
    with pytest.raises(ModelError, match="conflicts"):
        m.generate_mesh()
    m.reset_mesh()
    m.mapped_mesh(c, 4, 4, 4), m.mapped_mesh(c, 2, 2, 2), m.mesh_settings(order=1)
    assert m.generate_mesh().elements == 8


def test_ajustes_de_un_cuerpo_absorbido(m):
    a, b = _dos(m)
    m.refine(b, 0.1), m.unite(a, b)
    with pytest.raises(ModelError, match="reset_mesh"):
        m.generate_mesh()


def test_refinar_una_arista_larga(m):
    m.box((0, 0, 0), (40, 1, 1))
    m.mesh_settings(0.6, order=1), m.refine(m.edges(y=0, z=0), 0.1)
    n = m.generate_mesh().nodes
    x = np.sort(n[(abs(n[:, 1]) < 1e-9) & (abs(n[:, 2]) < 1e-9), 0])
    assert np.diff(x).max() < 0.13


@pytest.mark.parametrize("giro", [0, 30, 90])
def test_progresion_igual_en_los_dos_extremos_de_un_medio_tubo(m, giro):
    c = m.cylinder((0, 0, 0), "z", 2, 1, angle=180)
    m.subtract(c, m.cylinder((0, 0, -1), "z", 1, 3))
    m.rotate(c, point=(0, 0, 0), axis="z", angle=giro)
    m.mesh_settings(order=1), m.mapped_mesh(c, 6, 6, 1, ratio=(1.3, 1.3, 1))
    n = m.generate_mesh().nodes
    n = n[abs(n[:, 2]) < 1e-9]
    r, t = np.hypot(n[:, 0], n[:, 1]), np.arctan2(n[:, 1], n[:, 0]) - math.radians(giro)
    radios = [np.sort(r[abs(np.sin(t - k)) + (np.cos(t - k) < 0) < 1e-6]) for k in (0, math.pi)]
    assert len(radios[0]) == 7 and np.allclose(*radios)


def test_pieza_muy_esbelta(m):
    c = m.box((0, 0, 0), (5, 0.01, 0.01))
    m.mapped_mesh(c, 100, 1, 1)
    m.support(m.faces(x="min")), m.force(m.faces(x="max"), (0, 0, -1))
    r = m.solve()
    assert -r.values(m.faces(x="max"), "uz")[1].mean() == pytest.approx(5**3 / (3 * 200e9 * 1e-8 / 12), rel=2e-3)


def test_apoyos_contradictorios_en_un_eje(m):
    m.box((0, 0, 0), (1, 1, 1)), m.mesh_settings(0.6)
    m.support(m.faces(x=0), ux=1e-3, uy=1, uz=0), m.support(m.faces(x=0), ux=1.01e-3)
    with pytest.raises(ModelError, match="different"):
        m.solve()


def test_cono_con_apoyo_normal(m):
    m.cone((0, 0, 0), "z", 1, 0), m.mesh_settings(0.5)
    m.support(m.faces(), "normal"), m.support(m.faces(z=0)), m.gravity("z")
    m.material("m", 200e9, 0.3, density=1.0)
    assert m.solve().reactions.sum(0)[2] == pytest.approx(-math.pi / 3, rel=0.03)


def test_resultados_de_un_modelo_que_cambio(m):
    a, b = m.box((0, 0, 0), (1, 1, 1)), m.box((3, 0, 0), (1, 1, 1))
    m.mesh_settings(0.6), m.support(m.faces(x=0) + m.faces(x=3)), m.pressure(m.faces(x=1), 1.0)
    r = m.solve()
    m.delete(b)
    with pytest.raises(ModelError, match="changed after"):
        r.values(a, "vm")
