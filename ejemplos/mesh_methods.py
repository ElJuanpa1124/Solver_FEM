"""A part made of three bonded solids, each one meshed with the method that suits it.

Units: N, mm, MPa.
"""

from myonx import SolidModel

side, arm_length, tube_length = 30, 100, 60
r_bolt, r_tube, wall = 7, 12, 4

m = SolidModel("arm")
m.material("steel", E=200e3, nu=0.3)

arm = m.box((0, 0, 0), (arm_length, side, side))
joint = m.box((arm_length, 0, 0), (side, side, side))
m.subtract(joint, m.cylinder((arm_length + side / 2, side / 2, -1), "z", r_bolt, side + 2))
tube = m.cylinder((arm_length + side, side / 2, side / 2), "x", r_tube, tube_length)
m.subtract(tube, m.cylinder((arm_length + side - 1, side / 2, side / 2), "x", r_tube - wall, tube_length + 2))
m.bond(arm, joint, tube)

m.analysis("structural")
m.mesh_settings(5)
# The arm is a block: mapped mesh, with the elements concentrated toward the fixed end.
m.mapped_mesh(arm, 16, 6, 6, ratio=(1.15, 1, 1))
# The tube repeats the same section from end to end: sweep.
m.sweep_mesh(tube, layers=12)
# The joint admits neither: tetrahedra, with inflation layers on the wall of the hole.
# Where it touches the arm, pyramids connect its tetrahedra to the hexahedra.
m.tetrahedra(joint, algorithm="frontal")
m.inflation(m.faces(radius=r_bolt), thickness=0.8, n=3, growth=1.3)

# The joint is meshed first; the others use its nodes on the shared faces.
m.generate_mesh(joint)
m.generate_mesh()
m.quality()

m.support(m.faces(x="min"), "fixed")
m.force(m.faces(x="max"), (0, 0, -1000))

r = m.solve()
print(r.summary())
print(f"Maximum von Mises stress on the wall of the hole: {r.values(m.faces(radius=r_bolt), 'vm')[1].max():.1f} MPa")
