"""Thick-walled tube with internal pressure and a hot inner wall. Units: N, mm, MPa and degrees Celsius."""


from myonx import SolidModel

ri, ro, length = 50.0, 100.0, 20.0
pressure, T_inner, T_outer = 60.0, 120.0, 20.0

m = SolidModel()
tube = m.cylinder((0, 0, 0), "z", ro, length, angle=90)  # one quarter, by symmetry
m.subtract(tube, m.cylinder((0, 0, -1), "z", ri, length + 2))
m.material("steel", E=200e3, nu=0.3, conductivity=0.045, expansion=12e-6)
m.mapped_mesh(tube, 12, 12, 2)

m.temperature(m.faces(radius=ri), T_inner)
m.temperature(m.faces(radius=ro), T_outer)
thermal = m.solve_thermal()

# Ends restrained along z: plane strain.
m.support(m.faces(normal="x") + m.faces(normal="y") + m.faces(normal="z"), "normal")
m.pressure(m.faces(radius=ri), pressure)
pressure_only = m.solve()
m.apply_temperature(thermal, stress_free=20.0)
with_heat = m.solve()

lame = pressure * (ro**2 + ri**2) / (ro**2 - ri**2)
_, s1 = pressure_only.values(m.faces(radius=ri), "s1")
print(f"Hoop stress at the inner wall: {s1.mean():.2f} MPa, exact {lame:.2f} MPa (Lamé)")
print("With temperature:", with_heat.summary(), sep="\n")
