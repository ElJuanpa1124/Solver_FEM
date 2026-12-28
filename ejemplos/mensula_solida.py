"""Ménsula en L con agujeros, redondeo y malla refinada. Unidades: N, mm, MPa."""

from myonx import SolidModel

largo, alto, ancho, espesor = 120.0, 100.0, 60.0, 12.0  # cambia y vuelve a ejecutar
radio, d_perno, carga = 8.0, 11.0, 2000.0

m = SolidModel("mensula")
m.material("acero", E=200e3, nu=0.3)

perfil = [(0, 0), (espesor, 0), (espesor, alto - espesor), (largo, alto - espesor), (largo, alto), (0, alto)]
pieza = m.extrude([(x, 0, z) for x, z in perfil], (0, ancho, 0))
for y in (ancho / 4, 3 * ancho / 4):
    m.subtract(pieza, m.cylinder((-1, y, alto / 4), "x", d_perno / 2, espesor + 2))
rincon = m.edges(pieza, direction="y", x=espesor, z=alto - espesor)
m.fillet(pieza, rincon, radio)

m.mesh_settings(size=8)
m.refine(m.faces(radius=radio), size=2)
m.refine(m.faces(radius=d_perno / 2), size=2.5)

m.support(m.faces(radius=d_perno / 2), "fixed")
m.support(m.faces(x=0), "normal")
m.force(m.faces(x="max"), (0, 0, -carga))

r = m.solve()
print(r.summary())
print("Calidad de la malla:", m.quality())
