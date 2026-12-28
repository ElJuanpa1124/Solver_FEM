"""L-shaped bracket with holes, a fillet and a refined mesh. Units: N, mm, MPa."""

from myonx import SolidModel

length, height, width, thickness = 120.0, 100.0, 60.0, 12.0  # change them and run again
radius_f, d_bolt, load = 8.0, 11.0, 2000.0

m = SolidModel("bracket")
m.material("steel", E=200e3, nu=0.3)

inner = height - thickness
profile = [(0, 0), (thickness, 0), (thickness, inner), (length, inner), (length, height), (0, height)]
part = m.extrude([(x, 0, z) for x, z in profile], (0, width, 0))
for y in (width / 4, 3 * width / 4):
    m.subtract(part, m.cylinder((-1, y, height / 4), "x", d_bolt / 2, thickness + 2))
corner = m.edges(part, direction="y", x=thickness, z=inner)
m.fillet(part, corner, radius_f)

m.mesh_settings(size=8)
m.refine(m.faces(radius=radius_f), size=2)
m.refine(m.faces(radius=d_bolt / 2), size=2.5)

m.support(m.faces(radius=d_bolt / 2), "fixed")
m.support(m.faces(x=0), "normal")
m.force(m.faces(x="max"), (0, 0, -load))

r = m.solve()
print(r.summary())
print("Mesh quality:", m.quality())
