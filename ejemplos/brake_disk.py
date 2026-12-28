"""Brake disk heated for 10 s and its thermal stresses. SI units and degrees Celsius."""

from myonx import SolidModel

R, r, e = 0.14, 0.05, 0.012

m = SolidModel()
disk = m.cylinder((0, 0, 0), "z", R, e, angle=90)
m.subtract(disk, m.cylinder((0, 0, -1), "z", r, 2))
m.material(
    "cast_iron",
    E=[(20, 120e9), (400, 105e9), (600, 85e9)],
    nu=0.26,
    density=7200,
    conductivity=[(20, 52), (400, 43), (600, 38)],
    specific_heat=[(20, 450), (400, 580), (600, 700)],
    expansion=[(20, 10.5e-6), (600, 13.5e-6)],
)

# ---- Thermal analysis: mesh, loads and solution ----
m.analysis("thermal")
m.mesh_settings(0.008)
# The pads rub both faces: the heat flux decreases while the disk brakes.
flat = m.faces(normal="z")
m.heat_flux(flat, [(0, 1.5e6), (10, 0)])
m.convection(m.faces(radius=R) + m.faces(radius=r), 60.0, 20.0)
thermal = m.solve_transient(duration=10, steps=40, initial=20.0)
print(thermal.summary())

# ---- Structural analysis: mesh, supports, loads and solution ----
# This mesh is finer; the temperatures are interpolated onto it.
m.analysis("structural")
m.mesh_settings(0.006)
m.support(m.faces(normal="x") + m.faces(normal="y"), "normal")
m.support(m.points(x="max", y="min", z="min"), "uz")
m.apply_temperature(thermal, stress_free=20.0, time=5.0)
result = m.solve()
print(result.summary())
