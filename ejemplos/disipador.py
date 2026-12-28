"""Disipador de aletas: temperatura en régimen permanente. Unidades SI y °C."""

from myonx import SolidModel

lado, base, alto = 0.05, 0.005, 0.025  # cambia estos valores y vuelve a resolver
aletas, espesor = 7, 0.002
potencia, h, ambiente = 30.0, 40.0, 25.0

m = SolidModel()
disipador = m.box((0, 0, 0), (lado, lado, base))
for i in range(aletas):
    x = i * (lado - espesor) / (aletas - 1)
    m.unite(disipador, m.box((x, 0, base), (espesor, lado, alto)))

m.material("aluminio", conductividad=200)
m.mesh_settings(0.004)
abajo = m.faces(z="min")
m.heat_flow(abajo, potencia)
m.convection(m.faces() - abajo, h, ambiente)

termico = m.solve_thermal()
print(termico.summary())
print("Resistencia térmica:", (termico.maximum()[0] - ambiente) / potencia, "K/W")
