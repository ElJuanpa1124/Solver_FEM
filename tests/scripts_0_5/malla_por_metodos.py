"""Una pieza de tres sólidos pegados, cada uno mallado con el método que le conviene.

Unidades: N, mm, MPa.
"""

from estructural import ModeloSolido

lado, largo_brazo, largo_tubo = 30, 100, 60
r_perno, r_tubo, pared = 7, 12, 4

m = ModeloSolido("brazo")
m.material("acero", E=200e3, nu=0.3)

brazo = m.caja((0, 0, 0), (largo_brazo, lado, lado))
nudo = m.caja((largo_brazo, 0, 0), (lado, lado, lado))
m.restar(nudo, m.cilindro((largo_brazo + lado / 2, lado / 2, -1), "z", r_perno, lado + 2))
tubo = m.cilindro((largo_brazo + lado, lado / 2, lado / 2), "x", r_tubo, largo_tubo)
m.restar(tubo, m.cilindro((largo_brazo + lado - 1, lado / 2, lado / 2), "x", r_tubo - pared, largo_tubo + 2))
m.unir_caras(brazo, nudo, tubo)

m.analisis("estructural")
m.mallado(5)
# El brazo es un bloque: malla ordenada, con los elementos concentrados hacia el empotramiento.
m.estructurar(brazo, 16, 6, 6, progresion=(1.15, 1, 1))
# El tubo repite la misma sección de un extremo al otro: barrido.
m.barrer(tubo, capas=12)
# El nudo no admite ninguno de los dos: tetraedros, con capas delgadas en la pared del agujero.
# Donde toca al brazo, unas pirámides unen sus tetraedros con los hexaedros.
m.tetraedros(nudo, algoritmo="frontal")
m.capas(m.caras(radio=r_perno), espesor=0.8, n=3, crecimiento=1.3)

# El nudo se malla antes que los demás; ellos usan sus mismos nodos en las caras que comparten.
m.mallar(nudo)
m.mallar()
m.calidad()

m.apoyo(m.caras(x="min"), "fijo")
m.fuerza(m.caras(x="max"), (0, 0, -1000))

r = m.resolver()
print(r.resumen())
print(f"Von Mises máximo en la pared del agujero: {r.valores(m.caras(radio=r_perno), 'vm')[1].max():.1f} MPa")
