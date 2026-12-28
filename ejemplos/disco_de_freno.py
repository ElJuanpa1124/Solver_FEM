"""Disco que se calienta 10 s y los esfuerzos que deja la temperatura. Unidades SI y °C."""

from myonx.geometria import SolidModel

R, r, e = 0.14, 0.05, 0.012

m = SolidModel()
disco = m.cylinder((0, 0, 0), "z", R, e, angle=90)
m.subtract(disco, m.cylinder((0, 0, -1), "z", r, 2))
m.material(
    "fundicion",
    E=[(20, 120e9), (400, 105e9), (600, 85e9)],
    nu=0.26,
    densidad=7200,
    conductividad=[(20, 52), (400, 43), (600, 38)],
    calor_especifico=[(20, 450), (400, 580), (600, 700)],
    dilatacion=[(20, 10.5e-6), (600, 13.5e-6)],
)

# ---- Análisis térmico: su malla, sus cargas y su cálculo ----
m.analysis("thermal")
m.mesh_settings(0.008)
# Las pastillas frotan las dos caras: el calor baja mientras el disco frena.
planas = m.faces(normal="z")
m.heat_flux(planas, [(0, 1.5e6), (10, 0)])
m.convection(m.faces(radius=R) + m.faces(radius=r), 60.0, 20.0)
termico = m.solve_transient(duration=10, steps=40, initial=20.0)
print(termico.summary())

# ---- Análisis estructural: su malla, sus apoyos, sus cargas y su cálculo ----
# La malla es más fina; las temperaturas se interpolan.
m.analysis("structural")
m.mesh_settings(0.006)
m.support(m.faces(normal="x") + m.faces(normal="y"), "normal")
m.support(m.points(x="max", y="min", z="min"), "uz")
m.apply_temperature(termico, stress_free=20.0, time=5.0)
resultado = m.solve()
print(resultado.summary())
