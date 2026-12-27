"""Disipador de aletas: temperatura en régimen permanente. Unidades SI y °C."""

from estructural import ModeloSolido

lado, base, alto = 0.05, 0.005, 0.025  # cambia estos valores y vuelve a resolver
aletas, espesor = 7, 0.002
potencia, h, ambiente = 30.0, 40.0, 25.0

m = ModeloSolido()
disipador = m.caja((0, 0, 0), (lado, lado, base))
for i in range(aletas):
    x = i * (lado - espesor) / (aletas - 1)
    m.unir(disipador, m.caja((x, 0, base), (espesor, lado, alto)))

m.material("aluminio", conductividad=200)
m.mallado(0.004)
abajo = m.caras(z="min")
m.calor(abajo, potencia)
m.conveccion(m.caras() - abajo, h, ambiente)

termico = m.resolver_termico()
print(termico.resumen())
print("Resistencia térmica:", (termico.maximo()[0] - ambiente) / potencia, "K/W")
