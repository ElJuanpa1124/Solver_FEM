import pytest

from estructural.errores import ErrorModelo
from estructural.geometria import ModeloSolido


def test_cada_analisis_conserva_su_malla():
    m = ModeloSolido()
    c = m.caja((0, 0, 0), (4, 1, 1))
    m.material("x", 200e9, 0.3, conductividad=50, dilatacion=1e-5)
    m.mallado(orden=1)  # antes de elegir análisis, vale para los dos
    m.analisis("termico")
    m.mallado(0.8)
    m.temperatura(m.caras(x="min"), 100), m.temperatura(m.caras(x="max"), 20)
    t = m.resolver_termico()
    gruesa = m.malla
    m.analisis("estructural")
    m.mallado(0.4)
    m.apoyo(m.caras(x="min"))
    m.aplicar_temperatura(t, sin_esfuerzos=20)
    r = m.resolver()
    assert r.T == pytest.approx(100 - 20 * r.malla.nodos[:, 0]) and len(r.malla.nodos) > len(gruesa.nodos)
    assert {b.tipo for x in (gruesa, r.malla) for b in x.bloques} == {"tet4"}
    m.analisis("termico")
    assert m.malla is gruesa
    m.mover(c, vector=(1, 0, 0))
    assert not m._mallas()  # la geometría cambió: no vale ninguna
    with pytest.raises(ErrorModelo):
        m.analisis("magnético")
    m.cerrar()
