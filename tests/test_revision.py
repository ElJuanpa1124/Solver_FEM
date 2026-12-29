"""Búsquedas y correcciones de la geometría, contra casos con respuesta conocida."""

import math

import gmsh
import pytest

from myonx import ModelError, SolidModel


@pytest.fixture
def m():
    m = SolidModel()
    m.material("m", 200e9, 0.3)
    yield m
    m.close()


def entidades():
    return sorted(gmsh.model.getEntities()), sorted(gmsh.model.occ.getEntities())


def buscar_todo(m):
    return m.find_contacts() + m.find_interference() + m.find_gaps() + m.find_holes() + m.find_connections()


def test_buscar_no_cambia_el_modelo(m):
    a = m.box((0, 0, 0), (10, 10, 1))
    m.subtract(a, m.cylinder((5, 5, -1), "z", 1, 3))
    m.box((0, 0, 1), (4, 4, 1))
    m.box((9, 9, 0.5), (4, 4, 4))
    m.box((0, 0, 0), (10, 10, 1))
    antes = entidades()
    assert buscar_todo(m)
    assert entidades() == antes
    m._activar()
    gmsh.model.occ.synchronize()
    assert entidades() == antes


def test_contactos(m):
    a, b = m.box((0, 0, 0), (10, 10, 1)), m.box((2, 2, 1), (3, 4, 1))
    m.box((20, 0, 0), (1, 1, 1)), m.box((10, 10, 1), (1, 1, 1))  # solo toca a `a` en un punto
    (x,) = m.find_contacts()
    assert x.bodies == (a, b) and x.value == pytest.approx(12) and len(x.faces) == 2
    assert x.shown.measure == pytest.approx(12)  # la cara del cuerpo chico, no toda la placa
    m.bond(*x.bodies)
    assert m.find_contacts() == []
    (y,) = m.find_connections()
    assert set(y.bodies) == {a, b} and y.value == pytest.approx(12) and len(y.faces) == 1


def test_contacto_de_un_perno_en_su_agujero(m):
    placa = m.box((0, 0, 0), (10, 10, 2))
    m.subtract(placa, m.cylinder((5, 5, -1), "z", 1, 4))
    m.cylinder((5, 5, 0), "z", 1, 2)
    (x,) = m.find_contacts()
    assert x.value == pytest.approx(2 * math.pi * 2)


def test_interferencia_y_duplicados(m):
    a, b = m.box((0, 0, 0), (2, 1, 1)), m.box((1.5, 0, 0), (1, 1, 1))
    c = m.copy(b)
    m.box((2.5, 0, 0), (1, 1, 1))  # toca, pero no se encima
    h = m.find_interference()
    assert [x.kind for x in h].count("duplicate") == 1
    assert next(x for x in h if x.kind == "duplicate").bodies == (b, c)
    assert next(x for x in h if x.bodies == (a, b)).value == pytest.approx(0.5)
    m.delete(c)
    m.subtract(a, b, keep=True)
    assert m.find_interference() == [] and a.volume == pytest.approx(1.5)


def test_partes_de_un_cuerpo_no_cuentan_como_encimadas(m):
    a = m.box((0, 0, 0), (2, 1, 1))
    p, q = m.split(a, (1, 0, 0), "x")
    assert m.find_interference() == [] and m.find_contacts() == []
    (x,) = m.find_connections()
    assert set(x.bodies) == {p, q}


def test_holgura_y_cerrarla(m):
    a, b = m.box((0, 0, 0), (10, 10, 1)), m.box((2, 2, 1.05), (3, 3, 1))
    assert m.find_gaps(max_gap=0.01) == []
    (x,) = m.find_gaps(max_gap=0.1)
    assert x.value == pytest.approx(0.05) and len(x.faces) == 2
    m.close_gap(a, b)
    assert m.find_gaps(max_gap=0.1) == [] and m.find_contacts()[0].value == pytest.approx(9)
    lugar = b.box[0]
    m.close_gap(a, b)
    assert b.box[0] == pytest.approx(lugar)


def test_cerrar_una_holgura_no_encima_otro_cuerpo(m):
    a = m.box((0, 0, 0), (1, 1, 1))
    b = m.box((1.1, 0, 0), (1, 3, 1))
    m.box((0.5, 2, 0), (0.55, 1, 1))
    with pytest.raises(ModelError, match="overlap"):
        m.close_gap(a, b)
    assert b.box[0][0] == pytest.approx(1.1, abs=1e-6)


def test_agujeros(m):
    c = m.box((0, 0, 0), (40, 20, 10))
    m.subtract(c, m.cylinder((5, 10, -1), "z", 1, 12))  # pasante
    m.subtract(c, m.cylinder((15, 10, 4), "z", 2, 7))  # ciego
    m.subtract(c, m.cylinder((28, 10, -1), "z", 1.5, 12), m.cylinder((28, 10, 6), "z", 3, 5))  # con caja
    m.fillet(c, m.edges(c, x="max", y="max"), 2)  # un redondeo no es un agujero
    m.unite(c, m.cylinder((36, 5, 10), "z", 1, 3))  # ni una saliente
    h = sorted(m.find_holes(), key=lambda x: x.value)
    assert [(round(x.value, 6), len(x.faces)) for x in h] == [(1, 1), (2, 2), (3, 3)]
    assert len(m.find_holes(max_radius=2)) == 2
    lleno = c.volume + math.pi * (1 * 10 + 4 * 6 + 2.25 * 6 + 9 * 4)
    m.remove_faces(c, h[0].faces + h[1].faces + h[2].faces)
    assert c.volume == pytest.approx(lleno) and m.find_holes() == []


def test_agujero_partido_en_dos_caras(m):
    c = m.box((0, 0, 0), (10, 10, 2))
    m.subtract(c, m.cylinder((5, 5, -1), "z", 1, 4))
    a, b = m.split(c, (5, 0, 0), "x")
    assert m.find_holes() == []  # cada mitad tiene medio cilindro
    m.unite(a, b)
    assert len(m.find_holes()) == 1


def test_quitar_una_saliente(m):
    c = m.unite(m.box((0, 0, 0), (10, 10, 2)), m.box((4, 4, 2), (2, 2, 2)))
    m.remove_faces(c, m.faces(c, z=4) + m.faces(c, inside=((4, 4, 2), (6, 6, 4))))
    assert c.volume == pytest.approx(200)


def test_quitar_lo_que_no_se_puede_deja_el_cuerpo_igual(m):
    c = m.box((0, 0, 0), (10, 10, 2))
    m.fillet(c, m.edges(c, x="max", y="max"), 1)
    antes, v = entidades(), c.volume
    for caras in (m.faces(c, radius=1), m.faces(c, z="max")):
        with pytest.raises(ModelError, match="could not be removed"):
            m.remove_faces(c, caras)
        assert c.volume == v and entidades() == antes


def test_quitar_caras_conserva_el_material(m):
    m.material("otro", 1e9, 0.3)
    c = m.box((0, 0, 0), (10, 10, 2))
    m.assign("otro", c)
    m.subtract(c, m.cylinder((5, 5, -1), "z", 1, 4))
    m.remove_faces(c, m.faces(c, radius=1))
    assert {m._material_de[i] for i in c.ids} == {"otro"}


def test_imprimir_el_contorno_sin_unir(m):
    a, b = m.box((0, 0, 0), (10, 10, 1)), m.box((2, 2, 1), (3, 4, 1))
    v = a.volume, b.volume
    m.imprint(a, b)
    assert len(m.faces(a)) == 7 and len(m.faces(b)) == 6
    assert (a.volume, b.volume) == pytest.approx(v)
    assert m.find_connections() == []
    (x,) = m.find_contacts()
    assert x.value == pytest.approx(12)
    assert {round(gmsh.model.occ.getMass(2, i), 9) for i in x.faces.ids} == {12}
    assert x.matched
    m.imprint(a, b)  # otra vez no cambia nada
    assert len(m.faces(a)) == 7


def test_imprimir_en_los_dos(m):
    a, b = m.box((0, 0, 0), (4, 4, 1)), m.box((2, 2, 1), (4, 4, 1))
    m.imprint(a, b)
    assert len(m.faces(a)) == len(m.faces(b)) == 7
    m.bond(a, b)
    m.mesh_settings(1)
    assert m.mesh.quality["minimum"] > 0


def test_fuerza_en_la_zona_impresa(m):
    """Quitar el molde después de imprimir permite cargar solo el contorno."""
    a, b = m.box((0, 0, 0), (10, 10, 1)), m.box((2, 2, 1), (3, 4, 1))
    m.imprint(a, b)
    m.delete(b)
    zona = m.faces(a, inside=((2, 2, 1), (5, 6, 1)))
    assert zona.measure == pytest.approx(12)
    m.support(m.faces(z="min"), "fixed")
    m.force(zona, (0, 0, -5))
    r = m.solve()
    assert r.reaction(m.faces(z="min"))[2] == pytest.approx(5, rel=1e-6)


def test_los_hallazgos_siguen_valiendo_tras_otra_operacion(m):
    c = m.box((0, 0, 0), (10, 10, 1))
    for x in (2, 5, 8):
        m.subtract(c, m.cylinder((x, 5, -1), "z", 0.5, 3))
    for h in m.find_holes():
        m.remove_faces(c, h.faces)
    assert c.volume == pytest.approx(100)


# ---- casos que encontró la revisión --------------------------------------------------------
def test_piezas_casi_en_contacto(m):
    a, b = m.box((0, 0, 0), (1000, 100, 100)), m.box((0, 0, 100.0005), (1000, 100, 100))
    (x,) = m.find_gaps()
    assert x.value == pytest.approx(0.0005)
    m.close_gap(a, b)
    assert len(m.find_contacts()) == 1
    m.move(b, vector=(0, 0, -0.00005))
    assert len(m.find_interference()) == 1


def test_contacto_chico_en_una_placa_grande(m):
    m.box((0, 0, 0), (10000, 1000, 100)), m.cylinder((50, 50, 100), "z", 5, 50)
    (x,) = m.find_contacts()
    assert x.value == pytest.approx(25 * math.pi)


def test_cerrar_holgura_mueve_lo_unido(m):
    a, b = m.box((0, 0, 0), (5, 5, 5)), m.box((5.1, 0, 0), (1, 5, 5))
    c = m.box((6.1, 0, 0), (1, 5, 5))
    m.bond(b, c)
    m.close_gap(a, b)
    assert c.box[0][0] == pytest.approx(6, abs=1e-6) and len(m.find_connections()) == 1
    with pytest.raises(ModelError, match="bonded"):
        m.close_gap(b, c)


def test_cerrar_holgura_pide_apoyo_en_una_cara(m):
    a = m.subtract(m.box((-5, -5, 0), (10, 10, 5)), m.cylinder((0, 0, -1), "z", 2.05, 7))
    b = m.cylinder((0, 0, 0), "z", 2, 5)
    with pytest.raises(ModelError, match="only at a line"):
        m.close_gap(a, b)
    assert b.center[:2] == pytest.approx([0, 0], abs=1e-9)


def test_agujero_avellanado(m):
    c = m.box((0, 0, 0), (20, 10, 5))
    m.subtract(c, m.cylinder((15, 5, -1), "z", 1, 7), m.cone((15, 5, 4), (0, 0, 1), 1, 2))
    (x,) = m.find_holes()
    assert len(x.faces) == 2 and not x.problem
    m.remove_faces(c, x.faces)
    assert c.volume == pytest.approx(1000)


def test_agujeros_que_no_se_pueden_llenar_lo_dicen(m):
    c = m.box((0, 0, 0), (20, 10, 5))
    m.subtract(c, m.cylinder((5, 5, -1), "z", 1, 7))
    m.split(c, (12, 0, 0), "x")
    antes = entidades()
    (x,) = m.find_holes()
    assert "before splitting" in x.problem and entidades() == antes


def test_agujeros_cruzados(m):
    c = m.box((0, 0, 0), (20, 20, 20))
    m.subtract(c, m.cylinder((10, 10, -1), "z", 2, 22), m.cylinder((-1, 10, 10), "x", 1, 22))
    h = sorted(m.find_holes(), key=lambda x: x.value)
    juntas = h[0].faces
    for x in h[1:]:
        juntas += x.faces
    for x in h:
        if not x.problem:
            m.remove_faces(c, x.faces)
    for x in m.find_holes():
        m.remove_faces(c, x.faces)
    assert c.volume == pytest.approx(8000)


def test_ranura_de_media_cana_no_es_un_agujero(m):
    a = m.box((0, 0, 0), (20, 10, 10))
    m.subtract(a, m.cylinder((0, 5, 10), "x", 2, 20))
    m.imprint(a, m.cylinder((0, 5, 10), "x", 2, 10))
    assert m.find_holes(a) == []
