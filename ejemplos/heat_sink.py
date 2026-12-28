"""Finned heat sink: steady-state temperature. SI units and degrees Celsius."""

from myonx import SolidModel

side, base, height = 0.05, 0.005, 0.025  # change these values and solve again
fins, thickness = 7, 0.002
power, h, ambient = 30.0, 40.0, 25.0

m = SolidModel()
sink = m.box((0, 0, 0), (side, side, base))
for i in range(fins):
    x = i * (side - thickness) / (fins - 1)
    m.unite(sink, m.box((x, 0, base), (thickness, side, height)))

m.material("aluminum", conductivity=200)
m.mesh_settings(0.004)
bottom = m.faces(z="min")
m.heat_flow(bottom, power)
m.convection(m.faces() - bottom, h, ambient)

thermal = m.solve_thermal()
print(thermal.summary())
print("Thermal resistance:", (thermal.maximum()[0] - ambient) / power, "K/W")
