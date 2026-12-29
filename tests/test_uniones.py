"""Perfiles, vigas a partir de sólidos, volumen interior, uniones entre mallas distintas y soldaduras."""

import math

import numpy as np
import pytest

from myonx import FrameModel, ModelError, SolidModel, perfiles, seccion


@pytest.fixture
def m():
    x = SolidModel()
    x.material("steel", E=200e3, nu=0.3)
    yield x
    x.close()


# ---- secciones ----------------------------------------------------------------------------
def test_todo_el_catalogo_tiene_contorno_y_propiedades_que_coinciden():
    n = perfiles.nombres()
    assert len(n) > 1500 and set(perfiles.FAMILIAS) == {perfiles.buscar(x)["family"] for x in n}
    peor = 0
    for x in n:
        p, _ = perfiles.propiedades(x)
        A, c, (Iyy, Izz, Iyz) = seccion.momentos(p.contorno)
        assert np.abs(c).max() < 1e-6 * math.sqrt(A), x
        Iz, Iy, _ = seccion.principales(Iyy, Izz, Iyz)
        peor = max(peor, abs(A / p.A - 1), abs(Iz / p.Iz - 1))
        assert p.J > 0 and p.Asy > 0 and p.Asz > 0, x
    assert peor < 0.12  # las propiedades publicadas son las del perfil real, no las de su dibujo


@pytest.mark.parametrize("unidad, factor", [("m", 1e-3), ("mm", 1), ("in", 1 / 25.4)])
def test_un_perfil_en_las_unidades_del_modelo(unidad, factor):
    m = FrameModel()
    m.standard_section("ipe 200", units=unidad)
    s = m.sections["ipe 200"]
    assert s.A == pytest.approx(2848 * factor**2, rel=2e-3) and s.Iz == pytest.approx(19.43e6 * factor**4, rel=2e-3)
    assert s.cy == pytest.approx(100 * factor) and s.cz == pytest.approx(50 * factor)


def test_un_perfil_que_no_existe_propone_otros():
    m = FrameModel()
    with pytest.raises(ModelError, match="similar ones: IPE2"):
        m.standard_section("IPE201")
    with pytest.raises(ModelError, match="units"):
        m.standard_section("IPE200", units="yd")
    for malo in (lambda: m.i_section("a", 10, 5, 6, 1), lambda: m.angle_section("a", 10, 5, 6), lambda: m.box_section("a", 5, 5, 3),
                 lambda: m.tee_section("a", 10, 5, 1, 1, r=9), lambda: m.outline_section("a", [(0, 0), (1, 1)]),
                 lambda: m.outline_section("a", [(0, 0), (1, 0), (2, 0)]), lambda: m.channel_section("a", 10, 5, 0, 1)):  # fmt: skip
        with pytest.raises(ModelError):
            malo()
    assert not m.sections


def test_cambiar_la_seccion_gira_los_ejes_y_conserva_la_carga():
    def viga(cambiar):
        m = FrameModel()
        m.material("s", 200e9)
        m.rectangular_section("r", 0.1, 0.2), m.angle_section("a", 0.2, 0.1, 0.01)
        m.node(0), m.node(3)
        m.beam(1, 2, "s", "r" if cambiar else "a", y_axis=(0, 0, 1))
        m.distributed_load(1, (0, 0, -1e3))
        if cambiar:
            m.change_section("a", 1)
        m.support(1)
        return m.solve().displacement(2)

    assert viga(True) == pytest.approx(viga(False), rel=1e-9)
    m = FrameModel("plane")
    m.material("s", 1.0), m.rectangular_section("r", 1, 1), m.angle_section("a", 2, 1, 0.1)
    m.node(0), m.node(1), m.beam(1, 2, "s", "r")
    with pytest.raises(ModelError, match="space model"):
        m.change_section("a", 1)
    with pytest.raises(ModelError, match="element 7"):
        m.change_section("r", 7)


# ---- de sólidos a vigas -------------------------------------------------------------------------
def test_marco_de_solidos_a_vigas(m):
    ipe = perfiles.contorno(perfiles.buscar("IPE200"))[0]
    columna = m.extrude([(a, b, 0) for a, b in ipe], (0, 0, 3000))
    viga = m.extrude([(100, b, 2900 + a) for a, b in ipe], (4000, 0, 0))
    m.box((0, 5000, 0), (50, 50, 50))  # no es alargado
    h = m.find_beams()
    assert [x.bodies for x in h] == [(columna,), (viga,)] and not any(x.problem for x in h)
    f = m.to_beams(columna, viga)
    nudo = next(q for q in f.nodes.values() if np.allclose(q, (0, 0, 2900), atol=1e-6))
    assert nudo is not None and len(f.sections) == 1
    A = perfiles.buscar("IPE200")
    s = next(iter(f.sections.values()))
    assert s.A == pytest.approx(float(A["A"]), rel=1e-3) and s.J == pytest.approx(float(A["J"]), rel=0.02)
    # El peralte de la viga queda vertical.
    assert abs(next(e for e in f.elements.values() if abs(e.R[0][0]) > 0.99).R[1][2]) == pytest.approx(1)


def test_lo_que_no_es_una_viga(m):
    a = m.box((0, 0, 0), (300, 20, 20))
    m.subtract(a, m.cylinder((150, 10, -1), "z", 4, 30))
    assert m.find_beams() == []
    with pytest.raises(ModelError, match="shorter than the width"):
        m.to_beams(a)
    m.subtract(a, m.sphere((40, 10, 10), 3))
    with pytest.raises(ModelError, match="constant section"):
        m.to_beams(a)


# ---- volumen interior -------------------------------------------------------------------------------
def test_interior_de_un_tubo_con_una_toma_lateral(m):
    t = m.cylinder((0, 0, 0), "z", 10, 100)
    m.subtract(t, m.cylinder((0, 0, -1), "z", 8, 102))
    m.subtract(t, m.cylinder((0, 0, 50), "x", 3, 20))
    (h,) = m.find_cavities()
    assert "3 openings" in h.text and h.bodies == (t,)
    v = m.extract_volume(t, inside=(0, 0, 20))
    toma = v.volume - math.pi * 64 * 100
    assert 0 < toma < 2.6 * math.pi * 9
    assert m.find_interference() == [] and m.find_cavities() == []
    with pytest.raises(ModelError, match="already filled"):
        m.extract_volume(t, inside=(0, 0, 20))
    with pytest.raises(ModelError, match="interior volume"):
        m.extract_volume(t, inside=(0, 0, 200))


def test_hueco_cerrado_y_agujero_ciego(m):
    a = m.box((0, 0, 0), (50, 50, 50))
    m.subtract(a, m.sphere((25, 25, 25), 10))
    m.subtract(a, m.cylinder((10, 10, 40), "z", 4, 20))
    h = m.find_cavities()
    assert [round(x.value, 1) for x in h] == [4188.8, 502.7]
    assert "closed void" in h[0].text and "1 opening" in h[1].text


def test_caja_con_tapa_y_una_pieza_dentro(m):
    caja = m.box((0, 0, 0), (100, 60, 40))
    m.subtract(caja, m.box((5, 5, 5), (90, 50, 40)))
    m.box((0, 0, 40), (100, 60, 5))
    m.cylinder((50, 30, 5), "z", 10, 20)
    h = next(x for x in m.find_cavities() if len(x.bodies) > 1)
    v = m.extract_volume(inside=h.point)
    assert v.volume == pytest.approx(90 * 50 * 35 - math.pi * 100 * 20)


# ---- uniones entre mallas distintas --------------------------------------------------------------------
def test_unir_a_traves_de_una_holgura(m):
    _, b = m.box((0, 0, 0), (40, 20, 20)), m.box((40.4, 0, 0), (40, 20, 20))
    assert m.find_ties(max_gap=0.1) == []
    (h,) = m.find_ties(max_gap=0.5)
    assert h.value == pytest.approx(0.4)
    m.support(m.faces(x=0), "fixed"), m.force(m.faces(x="max"), (0, 0, -500)), m.mesh_settings(9)
    with pytest.raises(ModelError, match="join it to another body"):
        m.solve()
    m.tie(*h.bodies, max_gap=0.5)
    assert m.find_ties(max_gap=0.5) == [] and m.find_contacts() == []
    r = m.solve()
    assert r.reactions.sum(0) == pytest.approx([0, 0, 500], abs=1e-6)
    assert np.abs(r.equilibrium()).max() < 1e-3
    m.delete(b)
    with pytest.raises(ModelError):
        m.solve()


def test_unir_rechaza_lo_que_no_tiene_sentido(m):
    a = m.box((0, 0, 0), (10, 10, 10))
    b = m.box((50, 0, 0), (10, 10, 10))
    with pytest.raises(ModelError):
        m.tie(a, a)
    with pytest.raises(ModelError):
        m.tie(a, "b")
    with pytest.raises(ModelError):
        m.tie(a, b, max_gap=-1)
    m.tie(a, b)
    m.support(m.faces(x=0), "fixed"), m.force(m.faces(x="max"), (1, 0, 0))
    with pytest.raises(ModelError, match="face each other"):
        m.solve()


# ---- soldaduras ------------------------------------------------------------------------------------
def test_puntos_de_soldadura(m):
    a, b = m.box((0, 0, 0), (100, 40, 2)), m.box((70, 0, 2), (100, 40, 2))
    h = m.find_spot_welds(diameter=5, spacing=15, edge_distance=8)
    assert len(h) >= 2
    for x in h:  # dentro del traslape, con su distancia a la orilla
        assert 78 - 1e-6 <= x.point[0] <= 92 + 1e-6 and 8 - 1e-6 <= x.point[1] <= 32 + 1e-6
    m.spot_weld(a, b, [x.point for x in h], 5)
    m.support(m.faces(a, x=0), "fixed"), m.force(m.faces(b, x="max"), (1000, 0, 0)), m.mesh_settings(8)
    r = m.solve()
    assert r.reactions.sum(0) == pytest.approx([-1000, 0, 0], abs=1e-3)
    u = np.abs(r.u).max()
    m.rotate(a, b, point=(0, 0, 0), axis="z", angle=90)  # los puntos siguen a sus cuerpos
    m._apoyos.clear(), m._cargas.clear()
    m.support(m.faces(a, y=0), "fixed"), m.force(m.faces(b, y="max"), (0, 1000, 0))
    assert np.abs(m.solve().u).max() == pytest.approx(u, rel=0.02)


def test_puntos_que_no_caben(m):
    a, b = m.box((0, 0, 0), (100, 40, 2)), m.box((70, 0, 2), (100, 40, 2))
    volumen = a.volume
    for puntos, d, falla in (((71, 20, 2), 5, "crosses an edge"), ((20, 20, 2), 5, "not between"), ([(85, 20, 2), (88, 20, 2)], 5, "overlap")):
        with pytest.raises(ModelError, match=falla):
            m.spot_weld(a, b, puntos, d)
    assert a.volume == pytest.approx(volumen) and not m._uniones
    with pytest.raises(ModelError, match="spacing"):
        m.find_spot_welds(diameter=5, spacing=4)


def test_cordon_recto_toma_el_material_y_une(m):
    m.material("aluminum", E=70e3, nu=0.3)
    base, alma = m.box((0, 0, 0), (100, 60, 10)), m.box((0, 27, 10), (100, 6, 50))
    m.assign("steel", base), m.assign("aluminum", alma)
    h = m.find_welds()
    assert len(h) >= 2 and {x.bodies for x in h} == {(alma, base)}
    largos = [x for x in h if x.value == pytest.approx(100)]
    c = m.weld(largos[0].edges + largos[1].edges, base, 5)
    assert c.volume == pytest.approx(2 * 12.5 * 100)
    m.support(m.faces(base, z=0), "fixed"), m.force(m.faces(alma, z="max"), (0, 500, 0)), m.mesh_settings(12)
    r = m.solve()
    assert r.reactions.sum(0) == pytest.approx([0, -500, 0], abs=1e-3)
    assert not any(x.value == pytest.approx(100) for x in m.find_welds())


def test_cordon_que_no_cabe(m):
    base, alma = m.box((0, 0, 0), (100, 12, 10)), m.box((0, 3, 10), (100, 6, 50))
    arista = next(x.edges for x in m.find_welds() if x.value == pytest.approx(100))
    with pytest.raises(ModelError, match="fit"):
        m.weld(arista, base, 5)
    with pytest.raises(ModelError, match="no open corner"):
        m.weld(m.edges(alma, z="max", x=0), base, 1)
    assert len(m.bodies) == 2 and not m._uniones


# ---- casos que encontró la revisión ---------------------------------------------------------------------
@pytest.mark.parametrize("tallas", [(6, 9), (9, 6)])
@pytest.mark.parametrize("lado", [0, 1])
def test_lo_impuesto_en_un_lado_llega_al_otro(tallas, lado):
    m = SolidModel()
    m.material("s", E=200e3, nu=0, conductivity=50)
    c = m.box((0, 0, 0), (40, 20, 20)), m.box((40, 0, 0), (40, 20, 20))
    for x, h in zip(c, tallas):
        m.refine(x, h)
    m.tie(*c)
    cara = m.faces(c[lado], x=40)
    m.temperature(m.faces(x=0), 0), m.temperature(m.faces(x=80), 0), m.temperature(cara, 100)
    r = m.solve_thermal()
    x, q = r.mesh.nodes[:, 0], np.ravel(r.nodal_heat)
    assert [q[x < 1e-6].sum(), q[x > 80 - 1e-6].sum()] == pytest.approx([-50000, -50000])
    m.support(m.faces(x=0)), m.support(m.faces(x=80)), m.support(cara, ux=0.01)
    r = m.solve()
    assert [r.reactions[x < 1e-6, 0].sum(), r.reactions[x > 80 - 1e-6, 0].sum()] == pytest.approx([-20000, -20000])
    m.close()


def test_lo_impuesto_que_no_puede_pasar_avisa():
    m = SolidModel()
    m.material("s", E=200e3, nu=0, conductivity=50)
    placa, columna = m.box((0, 0, 0), (200, 200, 20)), m.box((95, 95, 20), (10, 10, 30))
    m.refine(columna, 5), m.mapped_mesh(placa, 3, 3, 1)
    m.tie(placa, columna)
    m.temperature(m.faces(columna, z="min"), 100), m.convection(m.faces(placa, z=0), 10, 20)
    with pytest.raises(ModelError, match="would not reach the other body"):
        m.solve_thermal()
    m.close()


def test_unir_todas_las_caras_solo_une_las_que_se_miran(m):
    a, b = m.box((0, 0, 0), (40, 40, 40)), m.box((40, 0, 0), (40, 40, 40))
    m.mesh_settings(16), m.tie(m.faces(a), m.faces(b))
    for e in "xyz":
        m.support(m.faces(**{e: 0}), "normal")
    m.traction(m.faces(x="max"), (10, 0, 0))
    assert m.solve().u[:, 0].max() == pytest.approx(80 * 10 / 200e3, rel=5e-3)


def test_el_hueco_de_varios_cuerpos_es_el_que_se_crea(m):
    a, b = m.cylinder((0, 0, 0), "z", 10, 50), m.cylinder((0, 0, 50), "z", 10, 150)
    m.subtract(a, m.cylinder((0, 0, 0), "z", 6, 50)), m.subtract(b, m.cylinder((0, 0, 50), "z", 6, 150))
    h = next(x for x in m.find_cavities() if len(x.bodies) == 2)
    assert m.extract_volume(a, b, inside=h.point).volume == pytest.approx(h.value)
    assert h.value == pytest.approx(math.pi * 36 * 200)


def test_un_cordon_circular_se_mueve_y_se_borra(m):
    placa, tubo = m.box((-50, -50, -10), (100, 100, 10)), m.cylinder((0, 0, 0), "z", 20, 60)
    m.subtract(tubo, m.cylinder((0, 0, 0), "z", 16, 60))
    w = m.weld(m.edges(tubo, z="min", radius=20), placa, 3)
    m.move(placa, tubo, w, vector=(10, 0, 0)), m.mesh_settings(15)
    m.support(m.faces(placa, z=-10)), m.force(m.faces(tubo, z="max"), (0, 0, 100))
    assert m.solve().reactions.sum(0) == pytest.approx([0, 0, -100], abs=1e-4)
    m.delete(w), m.tie(placa, tubo)
    assert m.solve().reactions.sum(0) == pytest.approx([0, 0, -100], abs=1e-4)


def test_un_cordon_que_atraviesa_otro_cuerpo_avisa(m):
    from myonx.informe import escuchar

    base, alma = m.box((0, 0, 0), (100, 60, 10)), m.box((0, 27, 10), (100, 6, 50))
    m.box((40, 33, 10), (6, 20, 50))
    textos, antes = [], None
    antes = escuchar(textos.append)
    try:
        m.weld(m.edges(alma, z=10, y=33), base, 4)
    finally:
        escuchar(antes)
    assert any("goes through box 3" in t for t in textos), textos


def test_vigas_lado_a_lado_y_muy_inclinadas(m):
    a, b = m.box((0, 0, 0), (1000, 10, 20)), m.box((0, 10, 0), (1000, 10, 20))
    f = m.to_beams(a, b)
    assert sorted((e.i, e.j) for e in f.elements.values()) == [(1, 2), (3, 4)]
    m.delete(a, b)
    columna = m.box((-10, -10, 0), (20, 20, 1000))
    larga = m.box((-10, -10, 0), (20, 20, 900))
    m.rotate(larga, point=(0, 0, 0), axis="y", angle=12)
    m.move(larga, vector=(0, 0, 200))
    puntal = m.split(larga, (10, 0, 0), "x", bonded=False)[1]
    f = m.to_beams(columna, puntal)
    assert len(f.elements) == 3 and any(np.allclose(q[:2], 0, atol=1e-6) and 100 < q[2] < 300 for q in f.nodes.values())


def test_orientar_la_seccion_que_reemplaza_a_otra():
    m = FrameModel()
    m.material("s", 200e3)
    m.rectangular_section("r", 10, 20), m.tee_section("t", 50, 100, 6, 8)
    m.node(0), m.node(1000), m.beam(1, 2, "s", "r", y_axis=(0, 1, 0))
    m.change_section("t", 1, y_axis=(0, 0, 1))
    m.support(1), m.load(2, fz=-1)
    assert m.solve().displacement(2)[2] == pytest.approx(-(1000**3) / (3 * 200e3 * m.sections["t"].Iz))
    with pytest.raises(ModelError, match="element 1"):
        m.change_section("t", 1, y_axis=(1, 0, 0))


def test_un_material_por_tabla_no_se_ofrece_para_vigas():
    m = SolidModel()
    m.material("s", E=[(20, 200e3), (400, 170e3)], nu=0.3)
    m.box((0, 0, 0), (300, 20, 20))
    assert "constant E" in m.find_beams()[0].problem
    m.close()
