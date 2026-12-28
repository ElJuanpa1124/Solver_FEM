"""Disco que se calienta 10 s y los esfuerzos que deja la temperatura. Unidades SI y °C."""

from estructural.geometria import ModeloSolido

R, r, e = 0.14, 0.05, 0.012

m = ModeloSolido()
disco = m.cilindro((0, 0, 0), "z", R, e, angulo=90)
m.restar(disco, m.cilindro((0, 0, -1), "z", r, 2))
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
m.analisis("termico")
m.mallado(0.008)
# Las pastillas frotan las dos caras: el calor baja mientras el disco frena.
planas = m.caras(normal="z")
m.flujo_calor(planas, [(0, 1.5e6), (10, 0)])
m.conveccion(m.caras(radio=R) + m.caras(radio=r), 60.0, 20.0)
termico = m.resolver_transitorio(duracion=10, pasos=40, inicial=20.0)
print(termico.resumen())

# ---- Análisis estructural: su malla, sus apoyos, sus cargas y su cálculo ----
# La malla es más fina; las temperaturas se interpolan.
m.analisis("estructural")
m.mallado(0.006)
m.apoyo(m.caras(normal="x") + m.caras(normal="y"), "normal")
m.apoyo(m.puntos(x="max", y="min", z="min"), "uz")
m.aplicar_temperatura(termico, sin_esfuerzos=20.0, tiempo=5.0)
resultado = m.resolver()
print(resultado.resumen())
