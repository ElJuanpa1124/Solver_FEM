"""Ménsula en L con agujeros, redondeo y malla refinada. Unidades: N, mm, MPa."""

from estructural import ModeloSolido

largo, alto, ancho, espesor = 120.0, 100.0, 60.0, 12.0  # cambia y vuelve a ejecutar
radio, d_perno, carga = 8.0, 11.0, 2000.0

m = ModeloSolido("mensula")
m.material("acero", E=200e3, nu=0.3)

perfil = [(0, 0), (espesor, 0), (espesor, alto - espesor), (largo, alto - espesor), (largo, alto), (0, alto)]
pieza = m.extruir([(x, 0, z) for x, z in perfil], (0, ancho, 0))
for y in (ancho / 4, 3 * ancho / 4):
    m.restar(pieza, m.cilindro((-1, y, alto / 4), "x", d_perno / 2, espesor + 2))
rincon = m.aristas(pieza, direccion="y", x=espesor, z=alto - espesor)
m.redondear(pieza, rincon, radio)

m.mallado(tamano=8)
m.refinar(m.caras(radio=radio), tamano=2)
m.refinar(m.caras(radio=d_perno / 2), tamano=2.5)

m.apoyo(m.caras(radio=d_perno / 2), "fijo")
m.apoyo(m.caras(x=0), "normal")
m.fuerza(m.caras(x="max"), (0, 0, -carga))

r = m.resolver()
print(r.resumen())
print("Calidad de la malla:", m.calidad())
