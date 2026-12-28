"""Métodos de malla: que empalmen, llenen el volumen y respeten lo que se pidió."""

import random
from collections import Counter

import gmsh
import numpy as np
import pytest

from estructural import ErrorModelo, ModeloSolido
from estructural.formas import FORMAS
from estructural.mallador import avances
from estructural.solidos import MaterialSolido, Restricciones, resolver
from estructural.validacion_mallado import CASOS


@pytest.fixture
def m():
    m = ModeloSolido()
    m.material("m", 200e9, 0.3, conductividad=50.0)
    yield m
    m.cerrar()


@pytest.mark.parametrize("titulo, f", CASOS, ids=[t for t, _ in CASOS])
def test_validacion(titulo, f):
    for nombre, calculado, referencia, tol in f():
        assert calculado == pytest.approx(referencia, abs=tol * (1 + 1e-6)), nombre


def _tipos(malla, cuerpo=None):
    r = Counter()
    for b in malla.bloques:
        if cuerpo is None or b.cuerpo in cuerpo.ids:
            r[b.tipo] += len(b.con)
    return r


def _volumen(malla):
    v = 0.0
    for b in malla.bloques:
        f, X = FORMAS[b.tipo], malla.nodos[b.con]
        for p, w in zip(*f.integracion):
            v += np.linalg.det(np.einsum("eni,nj->eij", X, f.dN(p)[0])).sum() * w
    return v


def _revisar(malla, tol=1e-9):
    """Cada cara de un elemento la comparte otro o está en la frontera, no hay huecos ni encimados."""
    claves, _, _ = malla.caras_de_elementos()
    unicas, veces = np.unique(claves, axis=0, return_counts=True)
    assert veces.max() <= 2
    superficie = set()
    for lista in malla.caras.values():
        for tipo, con in lista:
            q = np.sort(con[:, : 3 if tipo.startswith("tri") else 4], 1)
            superficie |= {(-1, *c) if len(c) == 3 else tuple(c) for c in q.tolist()}
    assert set(map(tuple, unicas[veces == 1].tolist())) <= superficie <= set(map(tuple, unicas.tolist()))
    geometria = sum(gmsh.model.occ.getMass(3, i) for i in {b.cuerpo for b in malla.bloques})
    assert _volumen(malla) == pytest.approx(geometria, rel=tol)
    return malla


def _parche(malla):
    """Error al reproducir un campo lineal impuesto en la frontera: descubre elementos mal conectados."""
    borde = np.unique(np.concatenate([c.ravel() for lista in malla.caras.values() for _, c in lista]))
    exacto = malla.nodos @ (np.array([[1, 0.2, 0.3], [-0.1, 0.5, 0.4], [0.2, 0.1, -0.7]]) * 1e-3).T
    r = Restricciones(len(malla.nodos))
    for k, d in enumerate(np.eye(3)):
        r.agregar(borde, d, exacto[borde, k])
    u = resolver(malla, {b.cuerpo: MaterialSolido(2e11, 0.3) for b in malla.bloques}, r, np.zeros_like(exacto)).u
    return np.abs(u - exacto).max() / np.abs(exacto).max()


def _tres(m, tamano=0.4, orden=1):
    c = [m.caja((i, 0, 0), (1, 1, 1)) for i in range(3)]
    m.unir_caras(*c), m.mallado(tamano, orden=orden)
    return c


# ---- mezclas al azar ----------------------------------------------------------------
def _brida(m):
    a, b = m.cilindro((0, 0, 0), "z", 2, 0.5), m.cilindro((0, 0, 0.5), "z", 1.1, 1.5)
    h = m.cilindro((0, 0, -1), "z", 0.6, 5)
    m.restar(b, h, conservar=True), m.restar(a, h)
    d = m.caja((-2, -2, 2), (4, 4, 0.6))
    m.unir_caras(a, b, d)
    return [a, b, d]


def _perno(m):
    a, b = m.caja((0, 0, 0), (3, 2, 1)), m.cilindro((1.5, 1, -0.5), "z", 0.5, 2)
    m.restar(a, b, conservar=True), m.unir_caras(a, b)
    return [a, b]


def _arco(m):
    a, d = m.cilindro((0, 0, 0), "z", 2, 1, angulo=180), m.caja((1, -1, 0), (1, 1, 1))
    m.restar(a, m.cilindro((0, 0, -1), "z", 1, 3))
    c = [*m.partir(a, (0, 0, 0), "x"), d]
    m.unir_caras(*c)
    return c


METODOS = {
    "automatica": lambda m, c: m.malla_automatica(c),
    "barrido": lambda m, c: m.barrer(c),
    "prismas": lambda m, c: m.barrer(c, capas=3, elementos="prismas"),
    "frontal": lambda m, c: m.tetraedros(c, algoritmo="frontal"),
    "hxt": lambda m, c: m.tetraedros(c, algoritmo="hxt"),
    "dividir": lambda m, c: m.dividir_en_hexaedros(c),
    "ordenada": lambda m, c: m.estructurar(c, 2, 3, 4),
    "capas": lambda m, c: m.capas(m.caras(c), 0.01, 3, cuerpo=c),
    "cuadros": lambda m, c: m.forma_caras(m.caras(c)),
    "refinar": lambda m, c: m.refinar(m.caras(c), 0.2),
    "nada": lambda m, c: None,
}


@pytest.mark.parametrize("semilla", range(24))
def test_mezclas_al_azar(m, semilla):
    """Cualquier mezcla da una malla correcta o un error que se entiende; nunca una malla con huecos."""
    r = random.Random(semilla)
    cuerpos = [_tres, _brida, _perno, _arco][semilla % 4](m)
    m.mallado(0.45, orden=r.choice([1, 2]))
    try:
        for c in cuerpos:
            METODOS[r.choice(list(METODOS))](m, c)
        for c in r.sample(cuerpos, r.randrange(len(cuerpos) + 1)):
            m.mallar(c)
        malla = m.malla
    except ErrorModelo as e:
        assert "Error:" not in str(e)  # los de Gmsh serían nuestros
        return
    _revisar(malla, 0.05)
    cuadratica = any(FORMAS[b.tipo].aristas for b in malla.bloques)
    assert _parche(malla) < (1e-4 if cuadratica else 1e-9)


def test_las_piramides_no_se_enciman(m):
    a, b = m.caja((0, 0, 0), (1, 1, 1)), m.caja((1, 0, 0), (1, 1, 1))
    m.unir_caras(a, b)
    for n in (2, 3, 5):
        for t in (0.17, 0.23, 0.31):
            m.reiniciar_malla(), m.mallado(t, orden=1), m.estructurar(a, n, n + 1, n)
            m.refinar(m.caras(b, z="min"), 0.12)
            malla = _revisar(m.mallar())
            assert _tipos(malla)["pir5"] == n * (n + 1) and malla.calidad["minima"] > 0.15


# ---- malla ordenada y automática ------------------------------------------------------------
def test_automatica_elige_por_cuerpo(m):
    caja, cil = m.caja((0, 0, 0), (1, 1, 1)), m.cilindro((3, 0, 0), "z", 0.5, 1)
    esfera = m.esfera((6, 0, 0), 0.5)
    m.mallado(0.25, orden=1), m.malla_automatica()
    malla = m.mallar()
    assert set(_tipos(malla, caja)) == {"hex8"} and _tipos(malla, caja)["hex8"] == 64
    assert set(_tipos(malla, cil)) <= {"hex8", "pri6"} and set(_tipos(malla, esfera)) == {"tet4"}
    m.malla_automatica(barrido=False)
    assert set(_tipos(m.mallar(), cil)) == {"tet4"}


def test_automatica_respeta_un_vecino_ordenado(m):
    a, b, c = _tres(m)
    m.estructurar(a, 2, 5, 3), m.malla_automatica(b, c)
    malla = _revisar(m.mallar())
    assert set(_tipos(malla)) == {"hex8"} and _tipos(malla, c)["hex8"] % 15 == 0


def test_automatica_con_divisiones_que_no_cuadran(m):
    a, b, c = _tres(m)
    m.malla_automatica()
    m.dividir_aristas(m.aristas(a, x=0, y=0), 3), m.dividir_aristas(m.aristas(c, x=3, y=0), 5)
    _revisar(m.mallar())


def test_concentrar_en_los_extremos(m):
    a = m.caja((0, 0, 0), (1, 1, 1))
    m.mallado(orden=1), m.estructurar(a, 4, 1, 1, progresion=(3, 1, 1), extremos="x")
    x = np.unique(m.mallar().nodos[:, 0].round(9))
    assert np.allclose(np.diff(x), np.array([1, 3, 3, 1]) / 8)


@pytest.mark.parametrize("hacia, tamanos", [("cara", [1, 2, 4]), ("punto", [4, 2, 1]), ("centro", [2, 1, 2])])
def test_dividir_aristas_con_concentracion(m, hacia, tamanos):
    m.caja((0, 0, 0), (1, 1, 1))
    m.mallado(0.5, orden=1)
    zona = {"cara": lambda: m.caras(x=0), "punto": lambda: m.puntos(x=1, y=0, z=0), "centro": lambda: "centro"}[hacia]()
    m.dividir_aristas(m.aristas(y=0, z=0), 3, 2, zona)
    n = m.mallar().nodos
    x = np.sort(n[(abs(n[:, 1]) < 1e-9) & (abs(n[:, 2]) < 1e-9), 0])
    assert np.allclose(np.diff(x), np.array(tamanos) / sum(tamanos))


def test_avances():
    assert np.allclose(avances(4), [0, 0.25, 0.5, 0.75, 1])
    for q in (0.01, 100):  # sin desbordarse con muchas divisiones
        s = avances(1000, q)
        assert np.isfinite(s).all() and s[0] == 0 and s[-1] == 1


def test_ordenada_de_tetraedros_junto_a_otra(m):
    a, b, _ = _tres(m)
    m.estructurar(a, 2, 3, 2, hexaedros=False), m.estructurar(b, 4, 3, 2, hexaedros=False)
    malla = _revisar(m.mallar())
    assert set(_tipos(malla)) == {"tet4"} and _tipos(malla, a)["tet4"] == 72


# ---- barrido ---------------------------------------------------------------------------------
def test_barrer_una_placa_con_agujeros(m):
    p = m.caja((0, 0, 0), (4, 3, 0.5))
    m.restar(p, m.cilindro((1, 1, -1), "z", 0.5, 3), m.cilindro((3, 2, -1), "z", 0.4, 3))
    m.mallado(0.3), m.barrer(p, capas=3, progresion=2)
    malla = _revisar(m.mallar(), 1e-3)
    assert set(_tipos(malla)) == {"hex20", "pri15"} and _tipos(malla)["hex20"] > 10 * _tipos(malla)["pri15"]
    z = np.unique(malla.nodos[np.concatenate([b.con[:, :8].ravel() for b in malla.bloques if b.tipo == "hex20"]), 2].round(9))
    assert np.allclose(sorted(np.diff(z)), np.array([1, 2, 4]) / 14)


@pytest.mark.parametrize("angulo", [40, 200, 300])
def test_barrer_girando(m, angulo):
    c = m.revolucionar([(1, 0, 0), (2, 0, 0), (2, 0, 1), (1.5, 0, 1.4), (1, 0, 1)], (0, 0, 0), "z", angulo)
    m.girar(c, punto=(1, 2, 3), eje=(1, 1, 0), angulo=35)
    m.mallado(0.3), m.barrer(c, capas=angulo // 10)
    _revisar(m.mallar(), 1e-3)
    assert m.calidad()["elementos"] % (angulo // 10) == 0


def test_barrer_oblicuo_y_desde_una_cara(m):
    c = m.extruir([(0, 0, 0), (3, 0, 0), (3, 1, 0), (1, 1, 0), (1, 3, 0), (0, 3, 0)], (0.5, 0.3, 2))
    m.mallado(0.4, orden=1), m.barrer(c, capas=4, desde=m.caras(z="max"), progresion=2)
    z = np.unique(_revisar(m.mallar()).nodos[:, 2].round(9))
    assert np.allclose(np.diff(z), 2 * np.array([8, 4, 2, 1]) / 15)


def test_barrer_con_huella_en_la_cara(m):
    a, b = m.caja((0, 0, 0), (3, 3, 1)), m.cilindro((1.5, 1.5, 1), "z", 0.8, 1)
    m.unir_caras(a, b), m.mallado(0.5), m.barrer(a), m.barrer(b)
    assert "tet10" not in _tipos(_revisar(m.mallar(), 1e-3))


def test_barrer_rechaza_lo_que_no_se_puede(m):
    c = m.esfera((0, 0, 0), 1)
    m.barrer(c)
    with pytest.raises(ErrorModelo, match="barrer"):
        m.mallar()


# ---- capas y división --------------------------------------------------------------------------
def test_capas_con_el_espesor_pedido(m):
    m.cilindro((0, 0, 0), "z", 1, 2)
    m.mallado(0.4), m.capas(m.caras(radio=1), 0.01, 3, 2)
    malla = _revisar(m.mallar(), 1e-3)
    assert _tipos(malla)["pri15"] % 3 == 0 and _tipos(malla)["tet10"] > 0
    r = np.hypot(*malla.nodos[malla.bloques[[b.tipo for b in malla.bloques].index("pri15")].con[:, :6].ravel(), :2].T)
    r = np.unique(r.round(7))
    assert np.allclose(r[r > 0.9], [0.93, 0.97, 0.99, 1.0])
    assert m.calidad()["minima"] > 0


def test_capas_en_una_esquina_y_junto_a_un_vecino(m):
    a, b, c = _tres(m)
    m.capas(m.caras(b, z="min") + m.caras(b, z="max") + m.caras(b, y="max"), 0.01, 3)
    malla = _revisar(m.mallar())
    assert _tipos(malla, c)["pir5"] and _tipos(malla, b)["pri6"] and _parche(malla) < 1e-9


def test_capas_que_siguen_en_el_vecino(m):
    a, b, c = _tres(m)
    m.capas(m.caras(a, z="min") + m.caras(b, z="min"), 0.01, 3)
    malla = _revisar(m.mallar())
    assert _tipos(malla, a)["pri6"] and _tipos(malla, b)["pri6"] and _parche(malla) < 1e-9


def test_capas_que_no_caben(m):
    m.caja((0, 0, 0), (1, 1, 1))
    m.mallado(0.4), m.capas(m.caras(x=0), 0.3, 4, 2)
    with pytest.raises(ErrorModelo, match="no caben"):
        m.mallar()


def test_capas_en_una_cara_compartida(m):
    a, b, _ = _tres(m)
    junta = m.caras(a, x="max", interiores=True)
    m.capas(junta, 0.01, 2)
    with pytest.raises(ErrorModelo, match="cuerpo"):
        m.mallar()
    m.reiniciar_malla(), m.mallado(0.4, orden=1), m.capas(junta, 0.01, 2, cuerpo=b)
    malla = _revisar(m.mallar())
    assert _tipos(malla, b)["pri6"] and not _tipos(malla, a)["pri6"]


def test_dividir_en_hexaedros(m):
    a, b = m.cilindro((0, 0, 0), "z", 1, 1), m.caja((-2, -2, 1), (4, 4, 1))
    m.unir_caras(a, b), m.mallado(0.4), m.dividir_en_hexaedros(a)
    malla = _revisar(m.mallar(), 1e-3)
    assert set(_tipos(malla, a)) == {"hex20"} and _tipos(malla, b)["pir13"]
    m.dividir_aristas(m.aristas(a, z=0), 9)
    with pytest.raises(ErrorModelo, match="par de divisiones"):
        m.mallar()


# ---- un sólido a la vez ---------------------------------------------------------------------------
def _nodos(malla, cuerpo):
    n = np.unique(np.concatenate([b.con.ravel() for b in malla.bloques if b.cuerpo in cuerpo.ids]))
    return np.unique(malla.nodos[n].round(9), axis=0)


def test_mallar_un_solido_no_toca_los_demas(m):
    a, b, c = _tres(m)
    sola = m.mallar(b)
    assert {x.cuerpo for x in sola.bloques} == b.ids and m._malla is None
    antes = _nodos(sola, b)
    m.mallado(0.2)
    dos = m.mallar(a)
    assert np.array_equal(_nodos(dos, b), antes)
    m.apoyo(m.caras(x=0)), m.presion(m.caras(x=3), 1e6)
    r = m.resolver()  # completa el que falta y conserva los dos
    _revisar(r.malla)
    assert np.array_equal(_nodos(r.malla, b), antes) and np.array_equal(_nodos(r.malla, a), _nodos(dos, a))
    # Rehacer uno con todo mallado deja igual a los otros.
    m.barrer(c, capas=7)
    otra = m.mallar(c)
    _revisar(otra)
    assert m._malla is otra and np.array_equal(_nodos(otra, b), antes)


def test_mallar_todo_despues_de_uno(m):
    a, b, _ = _tres(m)
    m.mallar()
    m.mallado(0.25)
    antes = _nodos(m.mallar(a), b)  # b conserva la malla general que ya tenía
    assert not np.array_equal(_nodos(m.mallar(), b), antes)  # al pedir todo, b toma el tamaño nuevo
    m.caja((9, 0, 0), (1, 1, 1))
    assert not m._piezas.volumenes


def test_mallar_un_solido_en_cada_analisis(m):
    a, b, _ = _tres(m)
    m.analisis("termico"), m.mallar(a)
    m.analisis("estructural"), m.mallado(0.2), m.mallar(b)
    m.analisis("termico")
    assert m._piezas.volumenes == a.ids
    m.analisis("estructural")
    assert m._piezas.volumenes == b.ids
    _revisar(m.malla)


def test_un_solido_deja_lugar_a_su_vecino_ordenado(m):
    a, b, _ = _tres(m)
    m.estructurar(b, 3, 4, 5), m.mallar(a)
    malla = _revisar(m.malla)
    assert _tipos(malla, b)["hex8"] == 60 and _tipos(malla, a)["pir5"] == 20


def test_errores_de_datos(m):
    a = m.caja((0, 0, 0), (1, 1, 1))
    for f in (
        lambda: m.tetraedros(a, algoritmo="otro"), lambda: m.barrer(a, elementos="tetraedros"), lambda: m.barrer(a, capas=0),
        lambda: m.forma_caras(m.caras(), "circulos"), lambda: m.forma_caras(m.caras(), algoritmo="hxt"),
        lambda: m.capas(m.caras(), -1), lambda: m.capas(m.caras(), 0.1, 0), lambda: m.dividir_aristas(m.aristas(), 3, 2, "lado"),
        lambda: m.estructurar(a, 1, 1, 1, extremos="w"), lambda: m.mallar("a"),
    ):  # fmt: skip
        with pytest.raises(ErrorModelo):
            f()


# ---- hallazgos de la revisión --------------------------------------------------------------------
@pytest.mark.parametrize("tamano", [0.45, 0.5])
@pytest.mark.parametrize("orden", [1, 2])
def test_cuadrilateros_en_una_pieza_redondeada(m, tamano, orden):
    c = m.cilindro((0, 0, 0), "z", 1, 1)
    m.redondear(c, m.aristas(c, z="max"), 0.2)
    m.mallado(tamano, orden=orden), m.forma_caras(m.caras(c))
    assert _parche(_revisar(m.mallar(), 0.05)) < (1e-9 if orden == 1 else 1e-3)


@pytest.mark.parametrize("forma", ["esfera", "toro", "cono"])
@pytest.mark.parametrize("algoritmo", [None, "adaptado"])
def test_cuadrilateros_en_caras_cerradas(m, forma, algoritmo):
    if forma == "esfera":
        m.esfera((0, 0, 0), 1)
    elif forma == "toro":
        m.toro((0, 0, 0), 2, 0.5)
    else:
        m.cono((0, 0, 0), (0, 0, 2), 1, 0)
    m.mallado(0.3, orden=1), m.forma_caras(m.caras(), "cuadrilateros", algoritmo)
    assert _parche(_revisar(m.mallar(), 0.1)) < 1e-9


def _de(m, cuerpo):
    p = m._piezas
    return p.posiciones()[p.elementos[3, min(cuerpo.ids)]["tet4"]]


def test_un_ajuste_nuevo_rehace_lo_que_no_se_mallo_aparte(m):
    a, b, c = _tres(m)
    m.mallar(), m.mallado(0.15), m.mallar(a)
    antes, vieja = _de(m, a), len(_de(m, b))
    m.malla
    assert np.array_equal(_de(m, a), antes) and len(_de(m, b)) > 3 * vieja


def test_quitar_la_malla_de_un_solido(m):
    a, b, c = _tres(m)
    m.mallar(b), m.mallar(a)
    antes = _de(m, a)
    m.quitar_malla(b)
    assert m._piezas.volumenes == a.ids and np.array_equal(_de(m, a), antes)
    m.quitar_malla(b), m.refinar(b, 0.2), m.mallar(b)
    assert np.array_equal(_de(m, a), antes)
    _revisar(m.malla, 1e-9)
    with pytest.raises(ErrorModelo):
        m.quitar_malla()


def test_division_propia_en_una_arista_de_un_cuerpo_ordenado(m):
    a = m.caja((0, 0, 0), (2, 1, 1))
    m.estructurar(a, 4, 1, 1), m.mallado(orden=1)
    m.dividir_aristas(m.aristas(y=0, z=0), 4, 3, m.puntos(x=0, y=0, z=0))
    x = _revisar(m.mallar(), 1e-9).nodos
    assert np.sort(x[(x[:, 1] == 0) & (x[:, 2] == 0)][:, 0]) == pytest.approx([0, 0.05, 0.2, 0.65, 2])


def test_concentrar_hacia_algo_frente_al_centro(m):
    m.caja((0, 0, 0), (2, 1, 1))
    b = m.caja((0.9, 2, 0), (0.2, 1, 1))
    m.mallado(orden=1), m.dividir_aristas(m.aristas(y="min", z="min"), 6, 2, m.caras(b))
    x = m.mallar().nodos
    x = np.sort(x[(x[:, 1] == 0) & (x[:, 2] == 0)][:, 0])
    assert np.argmin(np.diff(x)) in (2, 3)
