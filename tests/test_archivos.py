import numpy as np
import pytest

from myonx import FrameModel, ModelError, salida
from myonx.archivos import PROPIEDADES, leer_propiedad, plantilla
from myonx.externas import Nube, leer
from myonx.geometria import SolidModel


def escribir(ruta, texto, codificacion="utf-8"):
    ruta.write_bytes(texto.encode(codificacion))
    return ruta


# ---- propiedades ---------------------------------------------------------------------
@pytest.mark.parametrize("propiedad", PROPIEDADES)
def test_la_plantilla_de_cada_propiedad_se_lee(tmp_path, propiedad):
    c = leer_propiedad(escribir(tmp_path / "p.csv", plantilla(propiedad)), propiedad)
    assert c.propiedad == propiedad and c.T == (20, 200, 400) and c.unidades[0] == "degC"


@pytest.mark.parametrize(
    "datos, codificacion",
    [("20, 1.5\n100, 2\n", "utf-8-sig"), ("20;1,5\r\n100;2,0\r\n", "cp1252"), ("20\t1.5\n100\t2\n", "utf-16"),
     ("  20   1.5   # nota\n\n 1e2 , 2.0,\n", "utf-8")],
)  # fmt: skip
def test_separadores_y_codificaciones(tmp_path, datos, codificacion):
    a = escribir(tmp_path / "e.txt", "# myonx_property: Youngs Modulus\n# UNITS: °C, MPa\n" + datos, codificacion)
    c = leer_propiedad(a, "E")
    assert c.T == (20, 100) and c.y == (1.5, 2) and c.unidades == ("°C", "MPa")


@pytest.mark.parametrize(
    "texto, error",
    [
        ("20, 1\n", "no .# MYONX_PROPERTY"), ("# MYONX_PROPERTY: DENSITY\n20, 1\n", "contains DENSITY"),
        ("# MYONX_PROPERTY: COLOR\n20, 1\n", "unknown property"), ("# MYONX_PROPERTY: YOUNGS_MODULUS\n", "no data"),
        ("# MYONX_PROPERTY: YOUNGS_MODULUS\n20, 1\n10, 2\n", "increasing"),
        ("# MYONX_PROPERTY: YOUNGS_MODULUS\n20, 1, 3\n", "line 2"), ("# MYONX_PROPERTY: YOUNGS_MODULUS\n20, abc\n", "line 2"),
    ],
)  # fmt: skip
def test_archivos_de_propiedad_con_errores(tmp_path, texto, error):
    with pytest.raises(ModelError, match=error):
        leer_propiedad(escribir(tmp_path / "x.csv", texto), "E")


def placa(m, **propiedades):
    c = m.box((0, 0, 0), (4, 1, 1))
    m.material("x", **propiedades)
    m.mesh_settings(0.5)
    return c


def test_material_con_archivos_igual_que_con_tablas(tmp_path):
    tabla = [(20, 200e9), (200, 185e9), (400, 165e9)]
    a = escribir(tmp_path / "e.csv", plantilla("E"))
    u = []
    for E in (str(a), a, tabla):
        m = SolidModel()
        placa(m, E=E, expansion=1e-5)
        m.support(m.faces(x="min")), m.pressure(m.faces(x="max"), -1e6)
        m.apply_temperature(300)
        u.append(m.solve().u)
        m.close()
    assert np.array_equal(u[0], u[2]) and np.array_equal(u[1], u[2])
    with pytest.raises(ModelError, match="contains YOUNGS_MODULUS"):
        SolidModel().material("x", nu=str(a))


def test_ruta_junto_al_script(tmp_path, monkeypatch):
    escribir(tmp_path / "e.csv", plantilla("E"))
    monkeypatch.chdir("/")
    codigo = 'from myonx import SolidModel\nm = SolidModel()\nm.material("a", E="e.csv")\n'
    exec(compile(codigo, str(tmp_path / "s.py"), "exec"), {"__file__": str(tmp_path / "s.py")})
    with pytest.raises(ModelError, match="file not found"):
        exec(compile(codigo, "s.py", "exec"), {"__file__": "/otra/s.py"})


def test_densidad_segun_la_temperatura():
    rho = [(0, 8000), (100, 7000), (300, 5000)]
    m = SolidModel()
    c = placa(m, E=200e9, density=rho, conductivity=50, specific_heat=[(0, 400), (200, 600)], expansion=0)
    # Se calienta por igual con un calor conocido: la energía es la integral de rho c dT.
    m.heat_generation(c, 1e7)
    r = m.solve_transient(100, 20, initial=0.0)
    T = float(r.T[-1].mean())
    t = np.linspace(0, T, 200001)
    y = np.interp(t, *zip(*rho)) * np.interp(t, (0, 200), (400, 600))
    assert np.trapezoid(y, t) == pytest.approx(1e9, rel=1e-6) and np.ptp(r.T[-1]) < 1e-6 * T
    # El peso usa la densidad a la temperatura aplicada.
    m.support(m.faces(x="min")), m.gravity((0, 0, -10))
    with pytest.raises(ModelError, match="density depends on temperature"):
        m.solve()
    m.apply_temperature(lambda x, y, z: 25 * x)
    assert m.solve().reaction(m.faces(x="min"))[2] == pytest.approx(4 * 7500 * 10)


# ---- temperaturas de otros programas --------------------------------------------------
def campo(p):
    return 20 + 30 * p[:, 0] - 5 * p[:, 1] + 2 * p[:, 2]


def nodos_de_ansys(factor=1.0):
    x = np.stack(np.meshgrid(np.linspace(0, 4, 17), np.linspace(0, 1, 5), np.linspace(0, 1, 5)), -1).reshape(-1, 3)
    return x * factor, campo(x)


def aplicar(ruta, **k):
    m = SolidModel()
    placa(m, E=200e9, expansion=1e-5)
    m.support(m.faces(x="min"))
    m.apply_temperature(ruta, **k)
    r = m.solve()
    return r.T, campo(r.mesh.nodes)


@pytest.mark.parametrize("coma, codificacion", [(False, "cp1252"), (True, "cp1252"), (False, "utf-8"), (True, "utf-16")])
def test_exportacion_de_ansys_mechanical(tmp_path, coma, codificacion):
    x, T = nodos_de_ansys(1000)
    lineas = ["Node Number\tX Location (mm)\tY Location (mm)\tZ Location (mm)\tTemperature (°C)"]
    lineas += [f"{i}\t{p[0]:.6g}\t{p[1]:.6g}\t{p[2]:.6g}\t{t:.6e}" for i, (p, t) in enumerate(zip(x, T), 1)]
    texto = "\r\n".join(lineas) + "\r\n"
    a = escribir(tmp_path / "t.txt", texto.replace(".", ",") if coma else texto, codificacion)
    obtenida, exacta = aplicar(a, scale=1e-3)
    assert obtenida == pytest.approx(exacta, abs=1e-3)
    with pytest.raises(ModelError, match="try scale=0.001"):
        aplicar(a)


def listados(x, T):
    nlist = "\n LIST ALL SELECTED NODES.   DSYS=      0\n"
    prnsol = "\n PRINT TEMP NODAL SOLUTION PER NODE\n"
    for i in range(0, len(x), 20):
        nlist += "\n   NODE        X             Y             Z           THXY     THYZ     THZX\n"
        prnsol += "\n  ***** POST1 NODAL DEGREE OF FREEDOM LISTING *****\n\n  LOAD STEP=     1  SUBSTEP=     1\n"
        prnsol += "   TIME=    1.0000      LOAD CASE=   0\n\n    NODE       TEMP\n"
        for k in range(i, min(i + 20, len(x))):
            # Las coordenadas negativas salen pegadas a la columna anterior.
            nlist += f"{k + 1:8d} " + "".join(f"{v:14.7E}" for v in x[k]) + "     0.00     0.00     0.00\n"
            prnsol += f"{k + 1:8d}  {T[k]:.5f}\n"
    prnsol += "\n MAXIMUM ABSOLUTE VALUES\n NODE         17\n VALUE    140.00\n"
    return nlist, prnsol


def test_listados_de_apdl(tmp_path):
    x, T = nodos_de_ansys()
    x = x - [0, 0.5, 0.5]
    nlist, prnsol = listados(x, T)
    n, t = escribir(tmp_path / "nlist.lis", nlist), escribir(tmp_path / "prnsol.lis", prnsol)
    juntos = escribir(tmp_path / "todo.lis", nlist + prnsol)
    for nube in (leer(t, n), leer(juntos)):
        assert np.allclose(nube.points, x, atol=1e-6) and np.allclose(nube.T, T, atol=1e-4)
    with pytest.raises(ModelError, match="no coordinates"):
        leer(t)
    with pytest.raises(ModelError, match="no node coordinates"):
        leer(t, t)


@pytest.mark.parametrize("cabeza, separador", [("", " "), ("x,y,z,T\n", ","), ("[Data]\nX [ m ], Y [ m ], Z [ m ], Temperature [ K ]\n", ", ")])
def test_tablas_de_puntos(tmp_path, cabeza, separador):
    x, T = nodos_de_ansys()
    filas = "\n".join(separador.join(f"{v:.9g}" for v in (*p, t)) for p, t in zip(x, T))
    obtenida, exacta = aplicar(escribir(tmp_path / "p.csv", cabeza + filas))
    assert obtenida == pytest.approx(exacta, abs=1e-5)


def test_archivos_de_temperatura_que_no_sirven(tmp_path):
    a = tmp_path / "malo.txt"
    for texto, error in (
        ("hola\n", "no temperatures"), ("1 2 3\n4 5 6\n", "without a header"), ("0 0 0 1\n1 1 1 2\n", "at least four"),
        ("NODE X Y Z TEMP\n1 0,0 0,0 0,0 20,5\n", "numbers for 5 columns"),
    ):  # fmt: skip
        with pytest.raises(ModelError, match=error):
            leer(escribir(a, texto))
    x, T = nodos_de_ansys()
    with pytest.raises(ModelError, match="do not cover"):
        Nube(x + [9, 0, 0], T, "nube").interpolar(x)
    with pytest.raises(ModelError, match="scale"):
        leer(a, scale=0)


def test_la_nube_sigue_un_campo_curvo():
    g = np.random.default_rng(1)
    x = g.random((8000, 3))
    f = lambda p: 100 * np.sin(2 * p[:, 0]) * np.cos(p[:, 1]) + 20 * p[:, 2] ** 2  # noqa: E731
    p = 0.02 + 0.96 * g.random((2000, 3))
    T = Nube(x, f(x), "nube").interpolar(p)
    assert np.abs(T - f(p)).max() < 1.0
    assert np.allclose(Nube(x, f(x), "nube").interpolar(x[:50]), f(x[:50]), atol=1e-3)


# ---- archivos de salida ----------------------------------------------------------------
def test_resultado_termico_de_ida_y_vuelta(tmp_path):
    m = SolidModel()
    placa(m, E=200e9, conductivity=50, density=7800, specific_heat=460, expansion=1e-5)
    m.temperature(m.faces(x="min"), 100), m.temperature(m.faces(x="max"), 20)
    t = m.solve_transient(5000, 5, initial=20)
    nombres = salida.guardar(t, tmp_path / "thermal_t")
    assert nombres == ["thermal_t.myx", "thermal_t.vtk", "thermal_t.csv"]
    tabla = np.genfromtxt(tmp_path / "thermal_t.csv", delimiter=",", names=True, deletechars="")
    assert np.allclose(tabla["T(t=5000)"], t.T[-1], rtol=1e-6)
    m.mesh_settings(0.35), m.support(m.faces(x="min"))
    T = []
    for origen, k in ((t, {}), (str(tmp_path / "thermal_t.myx"), {}), (t, {"time": 1500})):
        m.apply_temperature(origen, **k)
        T.append(m.solve())
    assert np.allclose(T[0].T, T[1].T) and not np.allclose(T[0].T, T[2].T)
    salida.guardar(T[0], tmp_path / "structural_r")
    with pytest.raises(ModelError, match="thermal one is needed"):
        m.apply_temperature(tmp_path / "structural_r.myx")
    tabla = np.genfromtxt(tmp_path / "structural_r.csv", delimiter=",", names=True)
    assert np.allclose(tabla["ux"], T[0].u[:, 0], rtol=1e-6, atol=1e-12)
    (tmp_path / "structural_mio.csv").write_text("no es del programa")
    salida.quitar_anteriores(tmp_path, "structural")
    assert {p.name for p in tmp_path.glob("structural_*")} == {"structural_mio.csv"}


def test_salida_de_barras(tmp_path):
    m = FrameModel()
    m.material("a", 200e9), m.circular_section("s", 0.1)
    m.node(0), m.node(1), m.beam(1, 2, "a", "s"), m.support(1), m.load(2, fy=-10)
    nombres = salida.guardar(m.solve(), tmp_path / "structural_r")
    assert len(nombres) == 4 and all((tmp_path / n).is_file() for n in nombres)
