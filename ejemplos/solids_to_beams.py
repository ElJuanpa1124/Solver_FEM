"""Portal frame drawn as solids and solved as beams. Units: N, mm and MPa.

The columns and the rafter are extruded from an I profile. `to_beams` finds their center lines and
sections and joins them where they touch. The result is compared with the solid model, whose bodies are
tied where they touch.
"""

from myonx import SolidModel, perfiles

height, span, load = 1500, 2500, 20e3
outline = perfiles.viga_i(h=160, b=160, tw=8, tf=13)[0]  # points (depth, width)

m = SolidModel()
m.material("steel", E=210e3, nu=0.3)
columns = [m.extrude([(x + a, b, 0) for a, b in outline], (0, 0, height)) for x in (0, span)]
rafter = m.extrude([(-80, b, height + 80 + a) for a, b in outline], (span + 160, 0, 0))

frame = m.to_beams()
for number, (x, y, z) in frame.nodes.items():
    if z == 0:
        frame.support(number, "fixed")
for number, e in frame.elements.items():
    if abs(e.R[0][0]) > 0.99 and e.L > span / 2:
        frame.distributed_load(number, (0, 0, -load / span))
        middle = number
beams = frame.solve()
print(beams.summary())

m.mesh_settings(size=60, order=2)
for c in (*columns, rafter):
    m.sweep_mesh(c, layers=20)  # much better than tetrahedra in thin profiles
for c in columns:
    m.tie(c, rafter)
m.support(m.faces(z=0), "fixed")
m.force(m.faces(rafter, z="max"), (0, 0, -load))
solid = m.solve()
d, axes = beams.diagram(middle), frame.elements[middle].R
print(f"Deflection of the rafter: beams {d['v'][10] * axes[1][2] + d['w'][10] * axes[2][2]:.3f}, solids {solid.u[:, 2].min():.3f}")
