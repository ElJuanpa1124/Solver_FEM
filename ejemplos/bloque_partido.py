"""Dos placas de distinto material pegadas por una cara, con malla de hexaedros por zonas.

Unidades: N, m, Pa.
"""

from myonx import SolidModel

m = SolidModel("bimetal")
m.material("acero", E=200e9, nu=0.3)
m.material("aluminio", E=70e9, nu=0.33)

abajo = m.box((0, 0, 0), (0.4, 0.05, 0.01))
arriba = m.box((0, 0, 0.01), (0.4, 0.05, 0.02))
m.bond(abajo, arriba)
m.assign("acero", abajo)
m.assign("aluminio", arriba)

# El corte separa la zona cercana al empotramiento, que lleva una malla más fina.
for placa, capas in ((abajo, 2), (arriba, 3)):
    cerca, lejos = m.split(placa, point=(0.1, 0, 0), normal="x")
    m.mapped_mesh(cerca, 16, 4, capas)
    m.mapped_mesh(lejos, 20, 4, capas)
m.bond(abajo, arriba)

m.support(m.faces(x="min"), "fixed")
m.pressure(m.faces(z="max"), 20e3)

r = m.solve()
print(r.summary())
for nombre, placa in (("acero", abajo), ("aluminio", arriba)):
    print(f"Von Mises máximo en {nombre}: {r.values(placa, 'vm')[1].max() / 1e6:.1f} MPa")
