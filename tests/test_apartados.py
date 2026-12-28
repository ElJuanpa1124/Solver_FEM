import pytest

from myonx.errores import ModelError
from myonx.geometria import SolidModel


def test_cada_analisis_conserva_su_malla():
    m = SolidModel()
    c = m.box((0, 0, 0), (4, 1, 1))
    m.material("x", 200e9, 0.3, conductivity=50, expansion=1e-5)
    m.mesh_settings(order=1)  # antes de elegir análisis, vale para los dos
    m.analysis("thermal")
    m.mesh_settings(0.8)
    m.temperature(m.faces(x="min"), 100), m.temperature(m.faces(x="max"), 20)
    t = m.solve_thermal()
    gruesa = m.mesh
    m.analysis("structural")
    m.mesh_settings(0.4)
    m.support(m.faces(x="min"))
    m.apply_temperature(t, stress_free=20)
    r = m.solve()
    assert r.T == pytest.approx(100 - 20 * r.mesh.nodes[:, 0]) and len(r.mesh.nodes) > len(gruesa.nodes)
    assert {b.kind for x in (gruesa, r.mesh) for b in x.bloques} == {"tet4"}
    m.analysis("thermal")
    assert m.mesh is gruesa
    m.move(c, vector=(1, 0, 0))
    assert not m._mallas()  # la geometría cambió: no vale ninguna
    with pytest.raises(ModelError):
        m.analysis("magnético")
    m.close()
