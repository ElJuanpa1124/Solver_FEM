"""Tubo grueso a presión y con la pared interior caliente. Unidades: N, mm, MPa y °C."""


from myonx import SolidModel

ri, re, largo = 50.0, 100.0, 20.0
presion, T_interior, T_exterior = 60.0, 120.0, 20.0

m = SolidModel()
tubo = m.cylinder((0, 0, 0), "z", re, largo, angle=90)  # un cuarto, por simetría
m.subtract(tubo, m.cylinder((0, 0, -1), "z", ri, largo + 2))
m.material("acero", E=200e3, nu=0.3, conductividad=0.045, dilatacion=12e-6)
m.mapped_mesh(tubo, 12, 12, 2)

m.temperature(m.faces(radius=ri), T_interior)
m.temperature(m.faces(radius=re), T_exterior)
termico = m.solve_thermal()

# Extremos fijos en z: deformación plana.
m.support(m.faces(normal="x") + m.faces(normal="y") + m.faces(normal="z"), "normal")
m.pressure(m.faces(radius=ri), presion)
solo_presion = m.solve()
m.apply_temperature(termico, stress_free=20.0)
con_calor = m.solve()

lame = presion * (re**2 + ri**2) / (re**2 - ri**2)
_, s1 = solo_presion.values(m.faces(radius=ri), "s1")
print(f"Circunferencial interior: {s1.mean():.2f} MPa, exacto {lame:.2f} MPa (Lamé)")
print("Con temperatura:", con_calor.summary(), sep="\n")
