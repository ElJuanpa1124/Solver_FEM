"""Two bonded plates of different materials, with a mapped hexahedral mesh by zones.

Units: N, m, Pa.
"""

from myonx import SolidModel

m = SolidModel("bimetal")
m.material("steel", E=200e9, nu=0.3)
m.material("aluminum", E=70e9, nu=0.33)

lower = m.box((0, 0, 0), (0.4, 0.05, 0.01))
upper = m.box((0, 0, 0.01), (0.4, 0.05, 0.02))
m.bond(lower, upper)
m.assign("steel", lower)
m.assign("aluminum", upper)

# The split isolates the region near the fixed end, which has a finer mesh.
for plate, layers in ((lower, 2), (upper, 3)):
    near, far = m.split(plate, point=(0.1, 0, 0), normal="x")
    m.mapped_mesh(near, 16, 4, layers)
    m.mapped_mesh(far, 20, 4, layers)
m.bond(lower, upper)

m.support(m.faces(x="min"), "fixed")
m.pressure(m.faces(z="max"), 20e3)

r = m.solve()
print(r.summary())
for name, plate in (("steel", lower), ("aluminum", upper)):
    print(f"Maximum von Mises stress in {name}: {r.values(plate, 'vm')[1].max() / 1e6:.1f} MPa")
