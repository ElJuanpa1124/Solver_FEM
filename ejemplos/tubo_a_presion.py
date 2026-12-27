"""Tubo grueso a presión y con la pared interior caliente. Unidades: N, mm, MPa y °C."""

import math

from estructural import ModeloSolido

ri, re, largo = 50.0, 100.0, 20.0
presion, T_interior, T_exterior = 60.0, 120.0, 20.0

m = ModeloSolido()
tubo = m.cilindro((0, 0, 0), "z", re, largo, angulo=90)  # un cuarto, por simetría
m.restar(tubo, m.cilindro((0, 0, -1), "z", ri, largo + 2))
m.material("acero", E=200e3, nu=0.3, conductividad=0.045, dilatacion=12e-6)
m.estructurar(tubo, 12, 12, 2)

m.temperatura(m.caras(radio=ri), T_interior)
m.temperatura(m.caras(radio=re), T_exterior)
termico = m.resolver_termico()

# Extremos fijos en z: deformación plana.
m.apoyo(m.caras(normal="x") + m.caras(normal="y") + m.caras(normal="z"), "normal")
m.presion(m.caras(radio=ri), presion)
solo_presion = m.resolver()
m.aplicar_temperatura(termico, sin_esfuerzos=20.0)
con_calor = m.resolver()

lame = presion * (re**2 + ri**2) / (re**2 - ri**2)
_, s1 = solo_presion.valores(m.caras(radio=ri), "s1")
print(f"Circunferencial interior: {s1.mean():.2f} MPa, exacto {lame:.2f} MPa (Lamé)")
print("Con temperatura:", con_calor.resumen(), sep="\n")
