import numpy as np
import pytest

from myonx import ModelError, PrecisionError, MechanismError, FrameModel
from myonx.__main__ import main
from myonx.validacion import CASOS


@pytest.mark.parametrize("titulo, f", CASOS, ids=[t for t, _ in CASOS])
def test_validacion(titulo, f):
    for name, calculado, referencia, tol in f():
        assert calculado == pytest.approx(referencia, abs=tol * (1 + 1e-6)), name


def marco(R=np.eye(3), **beam):
    """Marco espacial arbitrario, girado por R (columnas = nuevos ejes)."""
    m = FrameModel()
    m.material("m", 200e9, nu=0.3)
    m.section("s", 0.01, Iy=2e-5, Iz=6e-5, J=1e-5, Asy=0.007, Asz=0.006)
    for p in ((0, 0, 0), (0, 0, 3), (4, 0, 3), (4, 2, 3.5)):
        m.node(*(R @ p))
    for i, y in ((1, (0, 1, 0)), (2, (0, 1, 0)), (3, (0, 0, 1))):
        m.beam(i, i + 1, "m", "s", y_axis=R @ y, **(beam if i == 2 else {}))
    m.support(1), m.support(4)
    m.load(2, **dict(zip(("fx", "fy", "fz"), R @ [3e3, -2e3, 1e3])))
    m.distributed_load(2, R @ [500, 100, -4e3], R @ [0, 0, -9e3])
    return m


def giro():
    Q, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))
    return Q * np.sign(np.linalg.det(Q))


@pytest.mark.parametrize("beam", [{}, {"hinged": "i"}, {"hinged": "j"}])
def test_invariante_al_girar_el_modelo(beam):
    R = giro()
    a, b = marco(**beam).solve(), marco(R, **beam).solve()
    for n in range(1, 5):
        ua, ub = a.displacement(n), b.displacement(n)
        assert np.allclose(np.r_[R @ ua[:3], R @ ua[3:]], ub, atol=1e-10)
    for e in range(1, 4):
        assert np.allclose(a.forces(e), b.forces(e), atol=1e-4)


@pytest.mark.parametrize("beam", [{}, {"hinged": "i"}, {"hinged": "j"}])
def test_equilibrio_y_continuidad(beam):
    m = marco(giro(), **beam)
    r = m.solve()
    assert np.allclose(r.equilibrium(), 0, atol=1e-5)
    for n, e in m.elements.items():
        d = r.diagram(n)
        # La deformada integrada desde i tiene que llegar al nodo j.
        fin = e.R @ r.displacement(e.j)[:3]
        assert np.allclose([d["u"][-1], d["v"][-1], d["w"][-1]], fin, atol=1e-10)
        f = r.forces(n)
        assert np.allclose(
            [d["N"][-1], d["Vy"][-1], d["Vz"][-1], d["My"][-1], d["Mz"][-1]],
            [f[6], -f[7], -f[8], -f[10], f[11]],
            atol=1e-4,
        )


def test_articulacion_sin_momento():
    m = marco(hinged="i")
    f = m.solve().forces(2)
    assert np.allclose(f[[4, 5]], 0, atol=1e-6)


def test_dividir_una_viga_no_cambia_el_resultado():
    def beam(n):
        m = FrameModel("plane")
        m.material("m", 200e9), m.section("s", 0.01, Iz=1e-5, Asy=0.005)
        for x in np.linspace(0, 6, n + 1):
            m.node(x)
        q = np.linspace(-1e3, -5e3, n + 1)
        for i in range(n):
            m.beam(i + 1, i + 2, "m", "s")
            m.distributed_load(i + 1, (0, q[i], 0), (0, q[i + 1], 0))
        m.support(1), m.support(n + 1, "uy")
        return m.solve()

    a, b = beam(1), beam(300)
    assert a.reaction(1)[[1, 5]] == pytest.approx(b.reaction(1)[[1, 5]], rel=1e-6)
    assert a.diagram(1, 3)["v"][1] == pytest.approx(b.displacement(151)[1], rel=1e-6)


def test_vigas_articuladas_en_un_nudo_inclinado():
    # Los giros del nudo solo tienen rigidez a torsión: no es un mecanismo.
    m = FrameModel()
    m.material("m", 200e9), m.circular_section("s", 0.1)
    pies = [(3, 0, 0), (-2, 2, 0), (-1, -3, 0)]
    m.node(0, 0, 4)
    for p in pies:
        j = m.node(*p)
        m.beam(1, j, "m", "s", hinged="both"), m.support(j)
    m.load(1, fz=-1e4, fx=2e3)
    r = m.solve()
    b = FrameModel()
    b.material("m", 200e9), b.circular_section("s", 0.1)
    b.node(0, 0, 4)
    for p in pies:
        j = b.node(*p)
        b.truss(1, j, "m", "s"), b.support(j, "pinned")
    b.load(1, fz=-1e4, fx=2e3)
    assert np.allclose(r.displacement(1)[:3], b.solve().displacement(1)[:3], rtol=1e-8)


def test_desplazamiento_impuesto_y_apoyo_elastico():
    m = FrameModel("plane")
    m.material("m", 200e9), m.section("s", 0.01, Iz=1e-5)
    m.node(0), m.node(2)
    m.beam(1, 2, "m", "s")
    m.support(1), m.support(2, uy=-0.01)
    assert m.solve().reaction(2)[1] == pytest.approx(-0.01 * 3 * 2e6 / 8)

    m = FrameModel("plane")
    m.material("m", 200e9), m.section("s", 0.01, Iz=1e-5)
    m.node(0), m.node(2)
    m.beam(1, 2, "m", "s")
    m.support(1), m.spring_support(2, uy=1e5), m.load(2, fy=-1e3)
    r = m.solve()
    u = -1e3 / (3 * 2e6 / 8 + 1e5)
    assert r.displacement(2)[1] == pytest.approx(u)
    assert r.reaction(2)[1] == pytest.approx(-1e5 * u)
    assert np.allclose(r.equilibrium(), 0, atol=1e-6)


@pytest.mark.parametrize("apoyos", [("uy", "uy"), ("ux uy", "ux")])
def test_detecta_mecanismos(apoyos):
    m = FrameModel("plane")
    m.material("m", 200e9), m.section("s", 0.01, Iz=1e-5)
    m.node(0), m.node(2), m.node(4)
    m.beam(1, 2, "m", "s"), m.beam(2, 3, "m", "s")
    m.support(1, apoyos[0]), m.support(3, apoyos[1])
    m.load(2, fy=-1)
    with pytest.raises(MechanismError):
        m.solve()


def test_cuadro_de_barras_sin_diagonal_es_mecanismo():
    m = FrameModel("plane")
    m.material("m", 200e9), m.section("s", 0.01)
    for p in ((0, 0), (0, 1), (1, 1), (1, 0)):
        m.node(*p)
    for i in (1, 2, 3):
        m.truss(i, i + 1, "m", "s")
    m.support(1, "ux uy"), m.support(4, "ux uy")
    with pytest.raises(MechanismError, match="ux"):
        m.solve()


def test_momento_en_nudo_de_armadura():
    m = FrameModel("plane")
    m.material("m", 200e9), m.section("s", 0.01)
    m.node(0), m.node(1)
    m.truss(1, 2, "m", "s")
    m.support(1, "ux uy"), m.support(2, "uy"), m.load(2, mz=5)
    with pytest.raises(MechanismError, match="node 2"):
        m.solve()


def test_datos_invalidos():
    m = FrameModel("plane")
    m.material("m", 200e9), m.section("s", 0.01)
    m.node(0), m.node(0)
    for f in (
        lambda: m.material("x", -1),
        lambda: m.node(0, 0, 1),
        lambda: m.truss(1, 2, "m", "s"),
        lambda: m.truss(1, 9, "m", "s"),
        lambda: m.truss(1, 2, "otro", "s"),
        lambda: m.support(1, "ug"),
        lambda: m.load(1, fz=1),
        lambda: m.solve(),
    ):
        with pytest.raises(ModelError):
            f()


def test_linea_de_comandos(tmp_path, capsys):
    assert main(["--validate"]) == 0
    assert "FAIL" not in capsys.readouterr().out
    malo = tmp_path / "malo.py"
    malo.write_text("from myonx import FrameModel\nModelo('x')\n", encoding="utf-8")
    assert main([str(malo)]) == 1
    marco().solve().save_csv(tmp_path / "res")
    assert (tmp_path / "res" / "forces.csv").read_text(encoding="utf-8").count("\n") == 4


def voladizo(n=1, L=2.0, **s):
    m = FrameModel("plane")
    m.material("m", 200e9), m.section("s", 0.01, **{"Iz": 1e-5, **s})
    for x in np.linspace(0, L, n + 1):
        m.node(x)
    for i in range(n):
        m.beam(i + 1, i + 2, "m", "s")
    m.support(1)
    return m


def test_vigas_muy_rigidas_junto_a_muy_flexibles():
    # Viga rígida que empotra un alambre: el alambre trabaja como viga empotrada y apoyada.
    m = FrameModel("plane")
    m.material("r", 200e10), m.section("r", 0.01, Iz=1e-4)
    m.material("a", 200e9), m.circular_section("a", 1e-3)
    for x in (0, 0.1, 0.6, 1.1):
        m.node(x)
    m.beam(1, 2, "r", "r"), m.beam(2, 3, "a", "a"), m.beam(3, 4, "a", "a")
    m.support(1), m.support(4, "uy"), m.load(3, fy=-1e-3)
    EI = 200e9 * np.pi * 1e-12 / 64
    assert m.solve().displacement(3)[1] == pytest.approx(-7 * 1e-3 / (768 * EI), rel=1e-6)


@pytest.mark.parametrize("L", [1.7, 2.0, 3.1])
@pytest.mark.parametrize("n", [100, 1000, 5000])
def test_cadena_larga_valida(n, L):
    m = voladizo(n, L)
    m.load(n + 1, fy=-1e3)
    r = m.solve()
    assert r.displacement(n + 1)[1] == pytest.approx(-1e3 * L**3 / (3 * 2e6), rel=1e-6)
    assert r.reaction(1)[[1, 5]] == pytest.approx([1e3, 1e3 * L], rel=1e-6)
    # El cortante de un tramo muy corto pierde cifras; el momento y los desplazamientos, no.
    assert r.forces(n // 2)[1] == pytest.approx(1e3, rel=1e-6 if n <= 1000 else 1e-4)
    assert abs(r.forces(n // 2)[11]) == pytest.approx(1e3 * L / 2, rel=1e-6)


@pytest.mark.parametrize("n", [100, 1000, 5000])
def test_cadena_larga_con_mecanismo(n):
    m = FrameModel("plane")
    m.material("m", 200e9), m.section("s", 0.01, Iz=1e-5)
    for x in np.linspace(0, 10, n + 1):
        m.node(x)
    for i in range(n):
        m.beam(i + 1, i + 2, "m", "s", hinged="j" if i == n // 2 - 1 else None)
    m.support(1, "ux uy"), m.support(n + 1, "uy"), m.load(n // 2 + 1, fy=-1e3)
    with pytest.raises(MechanismError):
        m.solve()


@pytest.mark.parametrize("k", [1e2, 1e5, 1e8, 1e10, 1e12])
def test_nunca_devuelve_un_resultado_impreciso(k):
    m = FrameModel("plane")
    m.material("m", 200e9), m.material("r", 200e9 * k), m.section("s", 0.01, Iz=1e-5)
    for x in (0, 2, 2.1, 4.1):
        m.node(x)
    m.beam(1, 2, "m", "s"), m.beam(2, 3, "r", "s"), m.beam(3, 4, "m", "s")
    m.support(1), m.load(4, fy=-1e3)
    exacto = -1e3 / 2e6 * (2**3 / 3 + (4.1**3 - 2.1**3) / 3 + (2.1**3 - 2**3) / (3 * k))
    try:
        u = m.solve().displacement(4)[1]
    except (PrecisionError, MechanismError):
        assert k > 1e5
    else:
        assert u == pytest.approx(exacto, rel=1e-2)


def test_los_resultados_no_cambian_al_editar_el_modelo():
    m = voladizo()
    m.distributed_load(1, (0, -1e3, 0))
    r = m.solve()
    antes = r.diagram(1, 3)["Mz"]
    m.distributed_load(1, (0, -1e3, 0))
    assert np.array_equal(r.diagram(1, 3)["Mz"], antes)


def test_esfuerzo_biaxial():
    def tension(definir):
        m = FrameModel()
        m.material("m", 200e9), definir(m)
        m.node(0), m.node(1)
        m.beam(1, 2, "m", "s"), m.support(1), m.load(2, fy=1e3, fz=2e3)
        return m.solve().stress(1)

    b, h = 0.1, 0.2
    esperado = 1e3 * 6 / (b * h**2) + 2e3 * 6 / (h * b**2)
    assert tension(lambda m: m.rectangular_section("s", b, h)) == pytest.approx((-esperado, esperado))
    esperado = np.hypot(1e3, 2e3) * 32 / (np.pi * 0.1**3)
    assert tension(lambda m: m.circular_section("s", 0.1)) == pytest.approx((-esperado, esperado))


def test_esfuerzo_de_barra_con_peso_propio():
    m = FrameModel("plane")
    m.material("m", 200e9), m.section("s", 0.01)
    m.node(0, 0), m.node(0, 10)
    m.truss(1, 2, "m", "s"), m.support(2, "ux uy"), m.support(1, "ux")
    m.distributed_load(1, (0, -1e3, 0))
    assert m.solve().stress(1) == pytest.approx(1e6)


def test_tripode_biarticulado_con_apoyos_articulados():
    m = FrameModel()
    m.material("m", 200e9), m.circular_section("s", 0.1), m.node(0, 0, 4)
    for p in ((3, 0, 0), (-2, 2, 0), (-1, -3, 0)):
        j = m.node(*p)
        m.beam(1, j, "m", "s", hinged="both"), m.support(j, "pinned")
    m.load(1, fz=-1e4)
    assert np.allclose(m.solve().equilibrium(), 0, atol=1e-6)


def test_rechaza_datos_ambiguos():
    def con(accion):
        m = voladizo()
        accion(m)

    for accion in (
        lambda m: (m.support(2, "uy", angle=30), m.support(2, "rz", angle=0)),
        lambda m: (m.support(2, uy=-0.01), m.support(2, "uy")),
        lambda m: m.support(2, uz=-0.01),
        lambda m: m.spring_support(2, uz=1e3),
        lambda m: m.beam(1, 2, "m", "s", y_axis=(0, 0, 1)),
        lambda m: m.section("s", 0.02),
        lambda m: m.material("m", 1e9),
        lambda m: m.load(2, fy=float("nan")),
        lambda m: m.distributed_load(1, (0, float("nan"), 0)),
    ):
        with pytest.raises(ModelError):
            con(accion)


def test_el_modelo_puede_importar_su_carpeta(tmp_path):
    (tmp_path / "datos_vecinos.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "m.py").write_text("import datos_vecinos\n", encoding="utf-8")
    assert main([str(tmp_path / "m.py")]) == 0
