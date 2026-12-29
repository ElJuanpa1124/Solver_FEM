"""Reparación de cuerpos e importados, contra casos con respuesta conocida."""

import math

import gmsh
import numpy as np
import pytest
from OCP.BRep import BRep_Builder
from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCP.BRepTools import BRepTools
from OCP.Geom import Geom_Plane
from OCP.gp import gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
from OCP.ShapeBuild import ShapeBuild_ReShape
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS_Face

from myonx import ModelError, SolidModel
from myonx import reparacion as r


@pytest.fixture
def m():
    m = SolidModel()
    m.material("m", 200e9, 0.3)
    yield m
    m.close()


def cuenta(b):
    p = r.Pieza(next(iter(b.ids)))
    return tuple(len(r.partes(p.solido, k)) for k in (r.CARA, r.ARISTA, r.VERTICE))



def escribir(tmp_path, formas, nombre="part.brep"):
    ruta = tmp_path / nombre
    BRepTools.Write_s(r.juntar(formas), str(ruta))
    return ruta


def caras_sueltas(b, mover=None):
    """Copias independientes de las caras de un cuerpo; `mover` es {posición de más alta a más baja: desplazamiento z}."""
    fs = sorted(r.partes(r.Pieza(next(iter(b.ids))).solido, r.CARA), key=lambda f: -r.medida(f, 2)[1][2])
    fs = [BRepBuilderAPI_Copy(f).Shape() for f in fs]
    for k, dz in (mover or {}).items():
        t = gp_Trsf()
        t.SetTranslation(gp_Vec(0, 0, dz))
        fs[k] = fs[k].Moved(TopLoc_Location(t))
    return fs


def todo(m):
    return (
        m.find_short_edges() + m.find_small_faces() + m.find_split_edges() + m.find_extra_edges()
        + m.find_inexact_edges() + m.find_bad_faces() + m.find_smooth_faces()
    )  # fmt: skip


def con_escalon(m):
    a = m.box((0, 0, 0), (10, 10, 1))
    return m.unite(a, m.box((0, 0, 1), (5, 10, 0.01)))


# ---- cuerpos -------------------------------------------------------------------------
def test_un_cuerpo_limpio_no_tiene_hallazgos_y_buscar_no_cambia_nada(m):
    a = m.box((0, 0, 0), (10, 10, 2))
    m.subtract(a, m.cylinder((5, 5, -1), "z", 1, 4))
    m.sphere((30, 0, 0), 2), m.torus((0, 40, 0), 5, 1), m.cone((0, 0, 20), (0, 0, 5), 2, 1)
    antes = sorted(gmsh.model.getEntities())
    assert todo(m) == []
    assert sorted(gmsh.model.getEntities()) == antes


def test_cara_angosta(m):
    a = con_escalon(m)
    (x,) = m.find_small_faces()
    assert x.kind == "small face" and x.value == pytest.approx(2 * 0.1 / 20.02) and not x.problem
    assert m.remove_small_faces(a, x.faces) is a
    assert a.volume == pytest.approx(100.5, rel=1e-3) and cuenta(a) == (7, 15, 10)
    assert m.find_small_faces() == [] and m.find_short_edges() == []


def test_quitar_la_cara_angosta_mejora_la_malla(m):
    a = con_escalon(m)
    m.mesh_settings(size=1)
    peor = m.generate_mesh().quality["minimum"]
    m.remove_small_faces(a, m.find_small_faces()[0].faces)
    assert m.generate_mesh().quality["minimum"] > 5 * peor


def test_aristas_cortas(m):
    a = m.extrude([(0, 0), (10, 0), (10, 5), (9.99, 5.01), (5, 8), (0, 5)], (0, 0, 2))
    x = m.find_short_edges()
    assert [h.value for h in x] == pytest.approx([0.01 * 2**0.5] * 2)
    assert m.find_short_edges(max_length=0.001) == []
    m.collapse_edges(a, x[0].edges + x[1].edges)
    assert cuenta(a) == (7, 15, 10) and a.volume == pytest.approx(130, rel=1e-3)
    assert m.find_short_edges() == []


def test_aristas_partidas(m):
    a = m.box((0, 0, 0), (10, 10, 1))
    o = gmsh.model.occ
    m._booleana(o.fragment, m._dt([a]), [(0, o.addPoint(4, 0, 0)), (0, o.addPoint(7, 0, 0)), (0, o.addPoint(0, 5, 1))])
    x = sorted(m.find_split_edges(), key=lambda h: len(h.edges))
    assert [len(h.edges) for h in x] == [2, 3] and all(h.value == pytest.approx(10) for h in x)
    m.merge_edges(a, x[1].edges)
    assert cuenta(a) == (6, 13, 9)
    m.merge_edges(a, m.find_split_edges()[0].edges)
    assert cuenta(a) == (6, 12, 8) and m.find_split_edges() == [] and a.volume == pytest.approx(100)


def test_aristas_sobrantes(m):
    a = m.box((0, 0, 0), (10, 10, 1))
    b, c = m.box((2, 2, 1), (2, 2, 1)), m.box((-1, 6, 1), (3, 2, 1))
    m.imprint(a, b), m.imprint(a, c)
    x = sorted((h for h in m.find_extra_edges() if h.bodies == (a,)), key=lambda h: len(h.edges))
    assert [len(h.edges) for h in x] == [3, 4]
    m.remove_edges(a, x[0].edges)  # el contorno que llega al borde también deja de partirlo
    assert cuenta(a) == (7, 16, 12)
    m.remove_edges(a, next(h for h in m.find_extra_edges() if h.bodies == (a,)).edges)
    assert cuenta(a) == (6, 12, 8) and a.volume == pytest.approx(100)


def test_un_cambio_de_cuerpo_conserva_material_y_referencias(m):
    a = con_escalon(m)
    b = m.box((20, 0, 0), (1, 1, 1))
    m.material("n", 1e9, 0.3)
    m.assign("m", a), m.assign("n", b)
    m.remove_small_faces(a, m.find_small_faces(a)[0].faces)
    assert {m._material_de[i] for i in a.ids} == {"m"} and b.volume == pytest.approx(1)
    assert set(m._material_de) == a.ids | b.ids


def test_unir_caras_casi_planas(m):
    a = m.extrude([(0, 0), (10, 0), (10, 2), (5, 2.1), (0, 2)], (0, 0, 4))
    (x,) = m.find_smooth_faces()
    assert x.value == pytest.approx(2 * math.degrees(math.atan(0.1 / 5)), rel=1e-4)
    m.merge_faces(a, x.faces)
    assert cuenta(a) == (6, 14, 10) and a.volume == pytest.approx(82, rel=2e-3)
    assert m.find_bad_faces() == []


def test_unir_caras_de_un_mismo_plano_es_exacto(m):
    a = m.box((0, 0, 0), (10, 10, 1))
    m.imprint(a, m.box((0, 0, 1), (5, 10, 1)))
    m.merge_faces(a, a.faces(z="max"))
    assert cuenta(a) == (6, 12, 8) and a.volume == pytest.approx(100, rel=1e-9)


def test_unir_caras_en_esquina_se_rechaza(m):
    a = m.box((0, 0, 0), (10, 10, 1))
    with pytest.raises(ModelError, match="merge_faces could not"):
        m.merge_faces(a, a.faces(x="max") + a.faces(y="max"))
    assert cuenta(a) == (6, 12, 8) and a.volume == pytest.approx(100)
    with pytest.raises(ModelError, match="at least two"):
        m.merge_faces(a, a.faces(x="max"))


def _caja_mala(m, tmp_path, como):
    """Placa con agujero cuya cara de arriba tiene la superficie 0.05 más alta o el agujero con el sentido al revés."""
    a = m.box((0, 0, 0), (4, 4, 2))
    m.subtract(a, m.cylinder((2, 2, -1), "z", 1, 4))
    s = r.Pieza(next(iter(a.ids))).solido
    f = max(r.partes(s, r.CARA), key=lambda f: r.medida(f, 2)[1][2])
    b, w = BRep_Builder(), r.partes(f, r.CONTORNO)
    if como == "superficie":
        n = TopoDS_Face()
        b.MakeFace(n, Geom_Plane(gp_Pnt(0, 0, 2.05), gp_Dir(0, 0, 1)), 1e-7)
        n.Orientation(f.Orientation())
    else:
        n, w = f.EmptyCopied(), [w[0], w[1].Reversed()]
    for x in w:
        b.Add(n, x)
    c = ShapeBuild_ReShape()
    c.Replace(f, n)
    m.delete(a)
    return escribir(tmp_path, [c.Apply(s)])


@pytest.mark.parametrize("como", ["superficie", "sentido"])
def test_cara_danada(m, tmp_path, como):
    (a,) = m.import_cad(_caja_mala(m, tmp_path, como))
    bien = 32 - 2 * math.pi
    assert abs(a.volume - bien) > 0.1
    (x,) = m.find_bad_faces()
    assert not x.problem and len(x.faces) == 1
    m.repair_faces(a, x.faces)
    assert a.volume == pytest.approx(bien) and m.find_bad_faces() == [] and cuenta(a) == (7, 15, 10)


def test_no_se_repara_un_cuerpo_unido(m):
    a, b = con_escalon(m), m.box((0, 0, -1), (10, 10, 1))
    m.bond(a, b)
    (x,) = m.find_small_faces(a)
    assert "before splitting or bonding" in x.problem
    with pytest.raises(ModelError, match="before splitting"):
        m.remove_small_faces(a, x.faces)


def _fileteada(m):
    b = m.box((0, 0, 0), (100, 60, 10))
    return m.fillet(b, b.edges(), 1)


def test_los_redondeos_no_son_caras_por_unir(m):
    b = _fileteada(m)
    assert m.find_smooth_faces() == []
    v = b.volume
    with pytest.raises(ModelError, match="merge_faces could not"):  # la cara nueva se saldría del cuerpo
        m.merge_faces(b, b.faces(z="max") + b.faces(near=((99.7, 30, 9.7), 1)))
    assert b.volume == v


@pytest.mark.parametrize("girado", [False, True])
def test_un_escalon_se_quita_por_los_dos_extremos(m, girado):
    a = con_escalon(m)
    if girado:
        m.rotate(a, point=(0, 0, 0), axis=(1, 2, 3), angle=33)
    (x,) = m.find_short_edges()
    assert len(x.edges) == 2 and not x.problem
    m.collapse_edges(a, x.edges)
    assert cuenta(a) == (7, 15, 10)
    m.mesh_settings(size=1)
    assert m.generate_mesh().quality["minimum"] > 0.1
    m.find_inexact_edges()  # no debe fallar aunque alguna no se pueda corregir


def test_dos_escalones_se_quitan_uno_por_uno(m):
    a = m.box((0, 0, 0), (10, 10, 1))
    m.unite(a, m.box((0, 0, 1), (2, 10, 0.01)), m.box((8, 0, 1), (2, 10, 0.01)))
    x = m.find_small_faces()
    assert len(x) == 2 and not any(h.problem for h in x)
    m.remove_small_faces(a, x[0].faces)
    assert len(m.find_small_faces()) == 1
    m.remove_small_faces(a, x[1].faces)
    assert m.find_small_faces() == [] and a.volume == pytest.approx(100.4, rel=3e-3)


def test_quitar_lo_impreso_en_un_cilindro_completo(m):
    a = m.cylinder((0, 0, 0), "z", 5, 10)
    t = m.subtract(m.cylinder((0, 0, 0), "z", 8, 10), m.cylinder((0, 0, -1), "z", 5, 12))
    q = m.intersect(t, m.box((-7, -1, 3), (3, 2, 2)))
    m.imprint(a, q), m.delete(q)
    (x,) = m.find_extra_edges(a)
    assert not x.problem
    m.remove_edges(a, x.edges)
    assert cuenta(a) == (3, 3, 2) and a.volume == pytest.approx(250 * math.pi)


# ---- superficies importadas ------------------------------------------------------------
@pytest.mark.parametrize("extension", ["brep", "step"])
def test_coser_un_solido(m, tmp_path, extension):
    a = m.box((0, 0, 0), (2, 3, 4))
    ruta = escribir(tmp_path, caras_sueltas(a))
    m.delete(a)
    if extension == "step":
        gmsh.model.occ.importShapes(str(ruta))
        gmsh.model.occ.synchronize()
        ruta = tmp_path / "part.step"
        gmsh.write(str(ruta))
        gmsh.model.occ.remove(gmsh.model.occ.getEntities(2), recursive=True)
        gmsh.model.occ.synchronize()
    assert m.import_cad(ruta) == [] and gmsh.model.occ.getEntities() == []
    (s,) = m.surfaces
    assert len(s) == 6 and s.groups() == [[k] for k in range(6)]
    (x,) = m.find_stitches()
    assert x.closes and x.pieces == (0, 1, 2, 3, 4, 5) and "6 faces that close a solid" in x.text
    assert m.find_surface_gaps() == [] and m.find_duplicate_faces() == []
    (b,) = m.stitch(s, x.pieces)
    assert b.volume == pytest.approx(24) and cuenta(b) == (6, 12, 8) and len(s) == 0 and m.find_stitches() == []
    m.mesh_settings(size=1)
    assert m.generate_mesh().quality["minimum"] > 0.2


@pytest.mark.parametrize("gap", [0.001, 0.01])
def test_rendija_y_aristas_exactas(m, tmp_path, gap):
    a = m.box((0, 0, 0), (1, 1, 1))
    ruta = escribir(tmp_path, caras_sueltas(a, {0: gap}))
    m.delete(a)
    m.import_cad(ruta)
    (s,) = m.surfaces
    (x,) = m.find_stitches()
    assert not x.closes and len(x.pieces) == 5 and "4 open edges" in x.text
    m.stitch(s, x.pieces)
    assert len(s) == 6 and len(s.groups()) == 2 and m.find_stitches() == []
    g = m.find_surface_gaps(max_gap=0.02)
    assert len(g) == 4 and all(h.value == pytest.approx(gap) for h in g)
    assert m.find_surface_gaps(max_gap=gap / 2) == []
    (b,) = m.stitch(s, sorted({k for h in g for k in h.pieces}), tolerance=1.05 * gap)
    # Coser estira la tolerancia; las aristas exactas quedan donde se cruzan las caras.
    x = m.find_inexact_edges(b)
    assert x and all(0.4 * gap < h.value < 1.6 * gap and not h.problem for h in x)
    m.refine_edges(b, sum((h.edges for h in x[1:]), x[0].edges))
    assert b.volume == pytest.approx(1 + gap, rel=1e-6) and m.find_inexact_edges(b) == []


def test_arista_curva_exacta(m, tmp_path):
    """La tapa de un cilindro bajó dentro de él: su borde debe volver a la pared, con el mismo radio."""
    a = m.cylinder((0, 0, 0), "z", 1, 1)
    ruta = escribir(tmp_path, caras_sueltas(a, {0: -0.01}))
    m.delete(a)
    m.import_cad(ruta)
    (b,) = m.stitch(m.surfaces[0], tolerance=0.02)
    x = m.find_inexact_edges(b)
    m.refine_edges(b, sum((h.edges for h in x[1:]), x[0].edges))
    assert m.find_inexact_edges(b) == [] and b.volume == pytest.approx(math.pi * 0.99, rel=1e-5)


def test_caras_repetidas(m, tmp_path):
    a = m.box((0, 0, 0), (1, 1, 1))
    fs = caras_sueltas(a)
    ruta = escribir(tmp_path, [*fs, BRepBuilderAPI_Copy(fs[2]).Shape()])
    m.delete(a)
    m.import_cad(ruta)
    (s,) = m.surfaces
    (x,) = m.find_duplicate_faces()
    assert x.value == pytest.approx(1) and len(x.pieces) == 1
    assert [h.closes for h in m.find_stitches()] == [1]  # una repetida no estorba para coser
    m.remove_surfaces(s, x.pieces)
    assert m.find_duplicate_faces() == []
    (b,) = m.stitch(s)
    assert b.volume == pytest.approx(1)


def test_dos_solidos_y_un_cuerpo_en_el_mismo_archivo(m, tmp_path):
    a, b, c = m.box((0, 0, 0), (1, 1, 1)), m.box((5, 0, 0), (1, 1, 2)), m.box((0, 5, 0), (1, 1, 3))
    ruta = escribir(tmp_path, [*caras_sueltas(a), *caras_sueltas(b), r.Pieza(next(iter(c.ids))).solido])
    m.delete(a, b, c)
    (d,) = m.import_cad(ruta)
    assert d.volume == pytest.approx(3) and len(m.surfaces[0]) == 12
    x = m.find_stitches()
    assert len(x) == 2 and all(h.closes for h in x)
    (e,) = m.stitch(m.surfaces[0], x[1].pieces)
    (f,) = m.stitch(m.surfaces[0], x[0].pieces)  # los números de las otras caras no cambian
    assert {round(e.volume), round(f.volume)} == {1, 2} and len(m.surfaces[0]) == 0


def _por_iges(m, tmp_path):
    """Pasa los cuerpos del modelo por un IGES, que solo guarda sus caras."""
    m.export_cad(tmp_path / "part.igs")
    m.delete(*[b for b in m.bodies if b.ids])
    m.import_cad(tmp_path / "part.igs")
    return m.surfaces[-1]


@pytest.mark.parametrize("otro", [((1, 0, 0), (1, 1, 2)), ((1, 0, 0), (1, 1, 1)), ((1, 1, 0), (1, 1, 1))])
def test_cuerpos_que_se_tocan_se_separan(m, tmp_path, otro):
    """Comparten una cara, parte de ella o solo una arista."""
    a, b = m.box((0, 0, 0), (1, 1, 1)), m.box(*otro)
    v = sorted((a.volume, b.volume))
    s = _por_iges(m, tmp_path)
    (x,) = m.find_stitches()
    assert x.closes == 2 and not x.problem
    r = m.stitch(s, x.pieces)
    assert sorted(b.volume for b in r) == pytest.approx(v) and m._pares() == set()
    m.mesh_settings(size=0.5)
    assert m.generate_mesh().quality["minimum"] > 0.1


def test_hueco_interno(m, tmp_path):
    b = m.box((0, 0, 0), (10, 6, 3))
    m.subtract(b, m.box((3, 2, 1), (1, 1, 1)))
    s = _por_iges(m, tmp_path)
    (x,) = m.find_stitches()
    assert x.closes == 1 and len(x.pieces) == 12
    (b,) = m.stitch(s)
    assert b.volume == pytest.approx(179) and len(s) == 0


@pytest.mark.parametrize("crear, v", [(lambda m: m.sphere((0, 0, 0), 2), 32 / 3 * math.pi),
                                      (lambda m: m.torus((0, 0, 0), 5, 1), 10 * math.pi**2)])  # fmt: skip
def test_un_solido_de_una_sola_cara(m, tmp_path, crear, v):
    crear(m)
    s = _por_iges(m, tmp_path)
    assert [x.closes for x in m.find_stitches()] == [1]
    (b,) = m.stitch(s)
    assert b.volume == pytest.approx(v, rel=1e-4)


def test_rendija_en_diagonal(m, tmp_path):
    """En las esquinas los bordes están más separados que en su parte recta."""
    a = m.box((0, 0, 0), (1, 1, 1))
    fs = caras_sueltas(a)
    t = gp_Trsf()
    t.SetTranslation(gp_Vec(0.01, 0.01, 0))
    fs[0] = fs[0].Moved(TopLoc_Location(t))
    ruta = escribir(tmp_path, fs)
    m.delete(a)
    m.import_cad(ruta)
    s = m.surfaces[0]
    m.stitch(s)
    x = m.find_surface_gaps(max_gap=0.03)
    (b,) = m.stitch(s, sorted({k for h in x for k in h.pieces}), max(h.tolerance for h in x))
    assert cuenta(b) == (6, 12, 8)
    if y := m.find_inexact_edges(b):
        m.refine_edges(b, sum((h.edges for h in y[1:]), y[0].edges))
    assert b.volume == pytest.approx(1) and m.find_inexact_edges(b) == []


def test_la_unidad_de_un_archivo_no_afecta_al_siguiente(m, tmp_path):
    b = m.box((0, 0, 0), (1, 1, 1))
    m.export_cad(tmp_path / "a.step"), m.delete(b)
    assert m.import_cad(tmp_path / "a.step", "M")[0].volume == pytest.approx(1e-9)
    assert m.import_cad(tmp_path / "a.step")[0].volume == pytest.approx(1)


def test_coser_con_datos_malos(m, tmp_path):
    a = m.box((0, 0, 0), (1, 1, 1))
    ruta = escribir(tmp_path, caras_sueltas(a)[:2])
    m.delete(a)
    m.import_cad(ruta)
    s = m.surfaces[0]
    for malo, texto in ((lambda: m.stitch(a), "imported surfaces"), (lambda: m.stitch(s, [9]), "no face 9"),
                        (lambda: m.stitch(s, tolerance=0), "greater than zero")):  # fmt: skip
        with pytest.raises(ModelError, match=texto):
            malo()
    m.remove_surfaces(s)
    with pytest.raises(ModelError, match="no faces left"):
        m.stitch(s)


def test_dibujo_de_las_caras(m, tmp_path):
    a = m.cylinder((0, 0, 0), "z", 1, 1)
    p, t, cara, seg, arista, cuales = r.dibujar(caras_sueltas(a), 2.0)
    m.delete(a)
    v = p[t]
    area = np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1) / 2
    assert [area[cara == k].sum() for k in range(3)] == pytest.approx([math.pi, 2 * math.pi, math.pi], rel=0.02)
    assert len(seg) == len(arista) and arista.max() == len(cuales) - 1
