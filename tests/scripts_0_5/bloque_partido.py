"""Dos placas de distinto material pegadas por una cara, con malla de hexaedros por zonas.

Unidades: N, m, Pa.
"""

from estructural import ModeloSolido

m = ModeloSolido("bimetal")
m.material("acero", E=200e9, nu=0.3)
m.material("aluminio", E=70e9, nu=0.33)

abajo = m.caja((0, 0, 0), (0.4, 0.05, 0.01))
arriba = m.caja((0, 0, 0.01), (0.4, 0.05, 0.02))
m.unir_caras(abajo, arriba)
m.asignar("acero", abajo)
m.asignar("aluminio", arriba)

# El corte separa la zona cercana al empotramiento, que lleva una malla más fina.
for placa, capas in ((abajo, 2), (arriba, 3)):
    cerca, lejos = m.partir(placa, punto=(0.1, 0, 0), normal="x")
    m.estructurar(cerca, 16, 4, capas)
    m.estructurar(lejos, 20, 4, capas)
m.unir_caras(abajo, arriba)

m.apoyo(m.caras(x="min"), "fijo")
m.presion(m.caras(z="max"), 20e3)

r = m.resolver()
print(r.resumen())
for nombre, placa in (("acero", abajo), ("aluminio", arriba)):
    print(f"Von Mises máximo en {nombre}: {r.valores(placa, 'vm')[1].max() / 1e6:.1f} MPa")
