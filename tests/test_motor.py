import numpy as np
import pytest

from estructural import ErrorModelo, ErrorPrecision, Mecanismo, Modelo
from estructural.__main__ import main
from estructural.validacion import CASOS


@pytest.mark.parametrize("titulo, f", CASOS, ids=[t for t, _ in CASOS])
def test_validacion(titulo, f):
    for nombre, calculado, referencia, tol in f():
        assert calculado == pytest.approx(referencia, abs=tol * (1 + 1e-6)), nombre


def marco(R=np.eye(3), **viga):
    """Marco espacial arbitrario, girado por R (columnas = nuevos ejes)."""
    m = Modelo()
    m.material("m", 200e9, nu=0.3)
    m.seccion("s", 0.01, Iy=2e-5, Iz=6e-5, J=1e-5, Asy=0.007, Asz=0.006)
    for p in ((0, 0, 0), (0, 0, 3), (4, 0, 3), (4, 2, 3.5)):
        m.nodo(*(R @ p))
    for i, y in ((1, (0, 1, 0)), (2, (0, 1, 0)), (3, (0, 0, 1))):
        m.viga(i, i + 1, "m", "s", eje_y=R @ y, **(viga if i == 2 else {}))
    m.apoyo(1), m.apoyo(4)
    m.carga(2, **dict(zip(("fx", "fy", "fz"), R @ [3e3, -2e3, 1e3])))
    m.carga_distribuida(2, R @ [500, 100, -4e3], R @ [0, 0, -9e3])
    return m


def giro():
    Q, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))
    return Q * np.sign(np.linalg.det(Q))


@pytest.mark.parametrize("viga", [{}, {"articulado": "i"}, {"articulado": "j"}])
def test_invariante_al_girar_el_modelo(viga):
    R = giro()
    a, b = marco(**viga).resolver(), marco(R, **viga).resolver()
    for n in range(1, 5):
        ua, ub = a.desplazamiento(n), b.desplazamiento(n)
        assert np.allclose(np.r_[R @ ua[:3], R @ ua[3:]], ub, atol=1e-10)
    for e in range(1, 4):
        assert np.allclose(a.fuerzas(e), b.fuerzas(e), atol=1e-4)


@pytest.mark.parametrize("viga", [{}, {"articulado": "i"}, {"articulado": "j"}])
def test_equilibrio_y_continuidad(viga):
    m = marco(giro(), **viga)
    r = m.resolver()
    assert np.allclose(r.equilibrio(), 0, atol=1e-5)
    for n, e in m.elementos.items():
        d = r.diagrama(n)
        # La deformada integrada desde i tiene que llegar al nodo j.
        fin = e.R @ r.desplazamiento(e.j)[:3]
        assert np.allclose([d["u"][-1], d["v"][-1], d["w"][-1]], fin, atol=1e-10)
        f = r.fuerzas(n)
        assert np.allclose(
            [d["N"][-1], d["Vy"][-1], d["Vz"][-1], d["My"][-1], d["Mz"][-1]],
            [f[6], -f[7], -f[8], -f[10], f[11]],
            atol=1e-4,
        )


def test_articulacion_sin_momento():
    m = marco(articulado="i")
    f = m.resolver().fuerzas(2)
    assert np.allclose(f[[4, 5]], 0, atol=1e-6)


def test_dividir_una_viga_no_cambia_el_resultado():
    def viga(n):
        m = Modelo("plano")
        m.material("m", 200e9), m.seccion("s", 0.01, Iz=1e-5, Asy=0.005)
        for x in np.linspace(0, 6, n + 1):
            m.nodo(x)
        q = np.linspace(-1e3, -5e3, n + 1)
        for i in range(n):
            m.viga(i + 1, i + 2, "m", "s")
            m.carga_distribuida(i + 1, (0, q[i], 0), (0, q[i + 1], 0))
        m.apoyo(1), m.apoyo(n + 1, "uy")
        return m.resolver()

    a, b = viga(1), viga(300)
    assert a.reaccion(1)[[1, 5]] == pytest.approx(b.reaccion(1)[[1, 5]], rel=1e-6)
    assert a.diagrama(1, 3)["v"][1] == pytest.approx(b.desplazamiento(151)[1], rel=1e-6)


def test_vigas_articuladas_en_un_nudo_inclinado():
    # Los giros del nudo solo tienen rigidez a torsión: no es un mecanismo.
    m = Modelo()
    m.material("m", 200e9), m.seccion_circular("s", 0.1)
    pies = [(3, 0, 0), (-2, 2, 0), (-1, -3, 0)]
    m.nodo(0, 0, 4)
    for p in pies:
        j = m.nodo(*p)
        m.viga(1, j, "m", "s", articulado="ambos"), m.apoyo(j)
    m.carga(1, fz=-1e4, fx=2e3)
    r = m.resolver()
    b = Modelo()
    b.material("m", 200e9), b.seccion_circular("s", 0.1)
    b.nodo(0, 0, 4)
    for p in pies:
        j = b.nodo(*p)
        b.barra(1, j, "m", "s"), b.apoyo(j, "articulado")
    b.carga(1, fz=-1e4, fx=2e3)
    assert np.allclose(r.desplazamiento(1)[:3], b.resolver().desplazamiento(1)[:3], rtol=1e-8)


def test_desplazamiento_impuesto_y_apoyo_elastico():
    m = Modelo("plano")
    m.material("m", 200e9), m.seccion("s", 0.01, Iz=1e-5)
    m.nodo(0), m.nodo(2)
    m.viga(1, 2, "m", "s")
    m.apoyo(1), m.apoyo(2, uy=-0.01)
    assert m.resolver().reaccion(2)[1] == pytest.approx(-0.01 * 3 * 2e6 / 8)

    m = Modelo("plano")
    m.material("m", 200e9), m.seccion("s", 0.01, Iz=1e-5)
    m.nodo(0), m.nodo(2)
    m.viga(1, 2, "m", "s")
    m.apoyo(1), m.apoyo_elastico(2, uy=1e5), m.carga(2, fy=-1e3)
    r = m.resolver()
    u = -1e3 / (3 * 2e6 / 8 + 1e5)
    assert r.desplazamiento(2)[1] == pytest.approx(u)
    assert r.reaccion(2)[1] == pytest.approx(-1e5 * u)
    assert np.allclose(r.equilibrio(), 0, atol=1e-6)


@pytest.mark.parametrize("apoyos", [("uy", "uy"), ("ux uy", "ux")])
def test_detecta_mecanismos(apoyos):
    m = Modelo("plano")
    m.material("m", 200e9), m.seccion("s", 0.01, Iz=1e-5)
    m.nodo(0), m.nodo(2), m.nodo(4)
    m.viga(1, 2, "m", "s"), m.viga(2, 3, "m", "s")
    m.apoyo(1, apoyos[0]), m.apoyo(3, apoyos[1])
    m.carga(2, fy=-1)
    with pytest.raises(Mecanismo):
        m.resolver()


def test_cuadro_de_barras_sin_diagonal_es_mecanismo():
    m = Modelo("plano")
    m.material("m", 200e9), m.seccion("s", 0.01)
    for p in ((0, 0), (0, 1), (1, 1), (1, 0)):
        m.nodo(*p)
    for i in (1, 2, 3):
        m.barra(i, i + 1, "m", "s")
    m.apoyo(1, "ux uy"), m.apoyo(4, "ux uy")
    with pytest.raises(Mecanismo, match="ux"):
        m.resolver()


def test_momento_en_nudo_de_armadura():
    m = Modelo("plano")
    m.material("m", 200e9), m.seccion("s", 0.01)
    m.nodo(0), m.nodo(1)
    m.barra(1, 2, "m", "s")
    m.apoyo(1, "ux uy"), m.apoyo(2, "uy"), m.carga(2, mz=5)
    with pytest.raises(Mecanismo, match="nodo 2"):
        m.resolver()


def test_datos_invalidos():
    m = Modelo("plano")
    m.material("m", 200e9), m.seccion("s", 0.01)
    m.nodo(0), m.nodo(0)
    for f in (
        lambda: m.material("x", -1),
        lambda: m.nodo(0, 0, 1),
        lambda: m.barra(1, 2, "m", "s"),
        lambda: m.barra(1, 9, "m", "s"),
        lambda: m.barra(1, 2, "otro", "s"),
        lambda: m.apoyo(1, "ug"),
        lambda: m.carga(1, fz=1),
        lambda: m.resolver(),
    ):
        with pytest.raises(ErrorModelo):
            f()


def test_linea_de_comandos(tmp_path, capsys):
    assert main(["--validar"]) == 0
    assert "FALLA" not in capsys.readouterr().out
    malo = tmp_path / "malo.py"
    malo.write_text("from estructural import Modelo\nModelo('x')\n", encoding="utf-8")
    assert main([str(malo)]) == 1
    marco().resolver().guardar_csv(tmp_path / "res")
    assert (tmp_path / "res" / "fuerzas.csv").read_text(encoding="utf-8").count("\n") == 4


def voladizo(n=1, L=2.0, **s):
    m = Modelo("plano")
    m.material("m", 200e9), m.seccion("s", 0.01, **{"Iz": 1e-5, **s})
    for x in np.linspace(0, L, n + 1):
        m.nodo(x)
    for i in range(n):
        m.viga(i + 1, i + 2, "m", "s")
    m.apoyo(1)
    return m


def test_vigas_muy_rigidas_junto_a_muy_flexibles():
    # Viga rígida que empotra un alambre: el alambre trabaja como viga empotrada y apoyada.
    m = Modelo("plano")
    m.material("r", 200e10), m.seccion("r", 0.01, Iz=1e-4)
    m.material("a", 200e9), m.seccion_circular("a", 1e-3)
    for x in (0, 0.1, 0.6, 1.1):
        m.nodo(x)
    m.viga(1, 2, "r", "r"), m.viga(2, 3, "a", "a"), m.viga(3, 4, "a", "a")
    m.apoyo(1), m.apoyo(4, "uy"), m.carga(3, fy=-1e-3)
    EI = 200e9 * np.pi * 1e-12 / 64
    assert m.resolver().desplazamiento(3)[1] == pytest.approx(-7 * 1e-3 / (768 * EI), rel=1e-6)


@pytest.mark.parametrize("L", [1.7, 2.0, 3.1])
@pytest.mark.parametrize("n", [100, 1000, 5000])
def test_cadena_larga_valida(n, L):
    m = voladizo(n, L)
    m.carga(n + 1, fy=-1e3)
    r = m.resolver()
    assert r.desplazamiento(n + 1)[1] == pytest.approx(-1e3 * L**3 / (3 * 2e6), rel=1e-6)
    assert r.reaccion(1)[[1, 5]] == pytest.approx([1e3, 1e3 * L], rel=1e-6)
    # El cortante de un tramo muy corto pierde cifras; el momento y los desplazamientos, no.
    assert r.fuerzas(n // 2)[1] == pytest.approx(1e3, rel=1e-6 if n <= 1000 else 1e-4)
    assert abs(r.fuerzas(n // 2)[11]) == pytest.approx(1e3 * L / 2, rel=1e-6)


@pytest.mark.parametrize("n", [100, 1000, 5000])
def test_cadena_larga_con_mecanismo(n):
    m = Modelo("plano")
    m.material("m", 200e9), m.seccion("s", 0.01, Iz=1e-5)
    for x in np.linspace(0, 10, n + 1):
        m.nodo(x)
    for i in range(n):
        m.viga(i + 1, i + 2, "m", "s", articulado="j" if i == n // 2 - 1 else None)
    m.apoyo(1, "ux uy"), m.apoyo(n + 1, "uy"), m.carga(n // 2 + 1, fy=-1e3)
    with pytest.raises(Mecanismo):
        m.resolver()


@pytest.mark.parametrize("k", [1e2, 1e5, 1e8, 1e10, 1e12])
def test_nunca_devuelve_un_resultado_impreciso(k):
    m = Modelo("plano")
    m.material("m", 200e9), m.material("r", 200e9 * k), m.seccion("s", 0.01, Iz=1e-5)
    for x in (0, 2, 2.1, 4.1):
        m.nodo(x)
    m.viga(1, 2, "m", "s"), m.viga(2, 3, "r", "s"), m.viga(3, 4, "m", "s")
    m.apoyo(1), m.carga(4, fy=-1e3)
    exacto = -1e3 / 2e6 * (2**3 / 3 + (4.1**3 - 2.1**3) / 3 + (2.1**3 - 2**3) / (3 * k))
    try:
        u = m.resolver().desplazamiento(4)[1]
    except (ErrorPrecision, Mecanismo):
        assert k > 1e5
    else:
        assert u == pytest.approx(exacto, rel=1e-2)


def test_los_resultados_no_cambian_al_editar_el_modelo():
    m = voladizo()
    m.carga_distribuida(1, (0, -1e3, 0))
    r = m.resolver()
    antes = r.diagrama(1, 3)["Mz"]
    m.carga_distribuida(1, (0, -1e3, 0))
    assert np.array_equal(r.diagrama(1, 3)["Mz"], antes)


def test_esfuerzo_biaxial():
    def tension(definir):
        m = Modelo()
        m.material("m", 200e9), definir(m)
        m.nodo(0), m.nodo(1)
        m.viga(1, 2, "m", "s"), m.apoyo(1), m.carga(2, fy=1e3, fz=2e3)
        return m.resolver().esfuerzo(1)

    b, h = 0.1, 0.2
    esperado = 1e3 * 6 / (b * h**2) + 2e3 * 6 / (h * b**2)
    assert tension(lambda m: m.seccion_rectangular("s", b, h)) == pytest.approx((-esperado, esperado))
    esperado = np.hypot(1e3, 2e3) * 32 / (np.pi * 0.1**3)
    assert tension(lambda m: m.seccion_circular("s", 0.1)) == pytest.approx((-esperado, esperado))


def test_esfuerzo_de_barra_con_peso_propio():
    m = Modelo("plano")
    m.material("m", 200e9), m.seccion("s", 0.01)
    m.nodo(0, 0), m.nodo(0, 10)
    m.barra(1, 2, "m", "s"), m.apoyo(2, "ux uy"), m.apoyo(1, "ux")
    m.carga_distribuida(1, (0, -1e3, 0))
    assert m.resolver().esfuerzo(1) == pytest.approx(1e6)


def test_tripode_biarticulado_con_apoyos_articulados():
    m = Modelo()
    m.material("m", 200e9), m.seccion_circular("s", 0.1), m.nodo(0, 0, 4)
    for p in ((3, 0, 0), (-2, 2, 0), (-1, -3, 0)):
        j = m.nodo(*p)
        m.viga(1, j, "m", "s", articulado="ambos"), m.apoyo(j, "articulado")
    m.carga(1, fz=-1e4)
    assert np.allclose(m.resolver().equilibrio(), 0, atol=1e-6)


def test_rechaza_datos_ambiguos():
    def con(accion):
        m = voladizo()
        accion(m)

    for accion in (
        lambda m: (m.apoyo(2, "uy", angulo=30), m.apoyo(2, "rz", angulo=0)),
        lambda m: (m.apoyo(2, uy=-0.01), m.apoyo(2, "uy")),
        lambda m: m.apoyo(2, uz=-0.01),
        lambda m: m.apoyo_elastico(2, uz=1e3),
        lambda m: m.viga(1, 2, "m", "s", eje_y=(0, 0, 1)),
        lambda m: m.seccion("s", 0.02),
        lambda m: m.material("m", 1e9),
        lambda m: m.carga(2, fy=float("nan")),
        lambda m: m.carga_distribuida(1, (0, float("nan"), 0)),
    ):
        with pytest.raises(ErrorModelo):
            con(accion)


def test_el_modelo_puede_importar_su_carpeta(tmp_path):
    (tmp_path / "datos_vecinos.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "m.py").write_text("import datos_vecinos\n", encoding="utf-8")
    assert main([str(tmp_path / "m.py")]) == 0
