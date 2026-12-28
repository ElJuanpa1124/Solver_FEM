import numpy as np
import pytest

from myonx import FrameModel, ModelError, salida
from myonx.archivos import PROPIEDADES, leer_propiedad, localizar, plantilla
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
    with pytest.raises(ModelError, match="not a results file"):
        m.apply_temperature(str(tmp_path / "structural_r.csv"))
    tabla = np.genfromtxt(tmp_path / "structural_r.csv", delimiter=",", names=True)
    assert np.allclose(tabla["ux"], T[0].u[:, 0], rtol=1e-6, atol=1e-12)


def test_salida_de_barras(tmp_path):
    m = FrameModel()
    m.material("a", 200e9), m.circular_section("s", 0.1)
    m.node(0), m.node(1), m.beam(1, 2, "a", "s"), m.support(1), m.load(2, fy=-10)
    nombres = salida.guardar(m.solve(), tmp_path / "structural_r")
    assert len(nombres) == 4 and all((tmp_path / n).is_file() for n in nombres)


def test_archivo_junto_al_script_desde_otra_carpeta(tmp_path, monkeypatch):
    """En el ejecutable las rutas del código del programa son relativas: se reconoce por el nombre del módulo."""
    (tmp_path / "E.csv").write_text('"# MYONX_PROPERTY: YOUNGS_MODULUS"\n"# UNITS: degC, Pa",\n20,1e9\n')
    espacio = {"__name__": "__main__", "__file__": str(tmp_path / "s.py"), "f": localizar}
    exec("r = f('E.csv')", espacio)
    assert espacio["r"] == tmp_path / "E.csv" and leer_propiedad(espacio["r"], "E").unidades == ("degC", "Pa")
