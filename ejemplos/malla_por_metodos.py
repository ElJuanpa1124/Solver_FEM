"""Una pieza de tres sólidos pegados, cada uno mallado con el método que le conviene.

Unidades: N, mm, MPa.
"""

from myonx import SolidModel

lado, largo_brazo, largo_tubo = 30, 100, 60
r_perno, r_tubo, pared = 7, 12, 4

m = SolidModel("brazo")
m.material("acero", E=200e3, nu=0.3)

brazo = m.box((0, 0, 0), (largo_brazo, lado, lado))
nudo = m.box((largo_brazo, 0, 0), (lado, lado, lado))
m.subtract(nudo, m.cylinder((largo_brazo + lado / 2, lado / 2, -1), "z", r_perno, lado + 2))
tubo = m.cylinder((largo_brazo + lado, lado / 2, lado / 2), "x", r_tubo, largo_tubo)
m.subtract(tubo, m.cylinder((largo_brazo + lado - 1, lado / 2, lado / 2), "x", r_tubo - pared, largo_tubo + 2))
m.bond(brazo, nudo, tubo)

m.analysis("structural")
m.mesh_settings(5)
# El brazo es un bloque: malla ordenada, con los elementos concentrados hacia el empotramiento.
m.mapped_mesh(brazo, 16, 6, 6, ratio=(1.15, 1, 1))
# El tubo repite la misma sección de un extremo al otro: barrido.
m.sweep_mesh(tubo, layers=12)
# El nudo no admite ninguno de los dos: tetraedros, con capas delgadas en la pared del agujero.
# Donde toca al brazo, unas pirámides unen sus tetraedros con los hexaedros.
m.tetrahedra(nudo, algorithm="frontal")
m.inflation(m.faces(radius=r_perno), thickness=0.8, n=3, growth=1.3)

# El nudo se malla antes que los demás; ellos usan sus mismos nodos en las caras que comparten.
m.generate_mesh(nudo)
m.generate_mesh()
m.quality()

m.support(m.faces(x="min"), "fixed")
m.force(m.faces(x="max"), (0, 0, -1000))

r = m.solve()
print(r.summary())
print(f"Von Mises máximo en la pared del agujero: {r.values(m.faces(radius=r_perno), 'vm')[1].max():.1f} MPa")
