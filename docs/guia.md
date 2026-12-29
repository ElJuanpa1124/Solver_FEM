# User guide

## Installation

1. Run `Myon-X-setup.exe`. It replaces the previous version. It installs for your user and does not ask for administrator rights.
2. Windows may warn that it does not recognize the program, because it is not signed. Choose **More info** and then **Run anyway**.
3. Open **Myon-X** from the Start menu.

## The window

![Main window](ventana.png)

There are three tabs at the top. Each one shows only its own commands, mesh, loads and results:

- **Geometry**: create and modify bodies, define materials and assign them. Both analyses share the geometry and the materials.
- **Thermal**: thermal mesh, thermal loads and temperature solution.
- **Structural**: structural mesh, supports, loads, temperature mapping and stress solution.

The rest of the window:

- **Commands** (left): the forms of the tab. Leave the cursor on a button, a command or a field for half a second to read what it does.
- **Model**: bodies, materials and loads. Click one to highlight it. Right-click a material to edit it.
- **Parameters**: the named numbers of the script. Change one and the model is rebuilt.
- **3D view** (center): drag to rotate, use the wheel to zoom, and Shift + drag to pan.
- **Script** (right): the complete model. Each command adds one line, and you can also type here.
- **Messages** (bottom): the console, in real time. It shows each command of the script with ✓ and its time, or with ✗ if it failed, what Gmsh does to mesh, the progress of the solution and what you select. The line with an error is marked in red in the script.

| Key | Action |
|---|---|
| F5 | Draw the geometry |
| F6 | Generate the mesh of the analysis in the tab |
| F7 | Solve the analysis in the tab; in Geometry, the whole script |
| F8 | Open the Temperature mapping section |
| Right-click on a solid | Mesh only that solid, change its method or its element size |
| Esc | Stop the calculation |

## First model: a cantilever beam

The program has no units of its own: always use a consistent set, for example N, mm and MPa.

1. **Create > Box**. Dimensions `1000, 50, 100`.
2. **Materials > Define or edit a material**. Young's modulus `200e3`, Poisson's ratio `0.3`.
3. Go to the **Structural** tab. **Supports and loads > Support**. Click the face at one end and choose `"fixed"`.
4. **Supports and loads > Total force**. Click the face at the other end and type `0, 0, -1000`.
5. **Mesh method > Mapped hexahedra**. Divisions `40`, `2` and `4`.
6. **Solve > Structural analysis**.

The vertical displacement must be close to 0.4 mm, the value of beam theory: F L³ / (3 E I).

## Selecting bodies, faces, edges and points

The **Select** list above the view decides what a click takes: bodies, faces, edges or points. You can also choose a body by its name in the **Model** panel: it is highlighted in orange and the others become transparent. Ctrl adds more.

To find bodies, type part of the name or of the material in the filter of the **Model** panel. **Select all** takes those left in the list. The chosen bodies are written in the open command, and Messages reports what enters and leaves the selection.

Click in the view and the selection appears in the command. Another click on the same item removes it. The program prefers filters that stay valid if you change the dimensions:

```python
m.faces(x="max")                    # the farthest face along x
m.faces(radius=5)                   # cylindrical or spherical faces with radius 5
m.edges(x="max", z="max")           # the top edge at that end
m.faces(part, normal="z")           # planar faces of a body, perpendicular to z
m.faces() - m.faces(z="min")        # all but the bottom one
```

If only `near=((x, y, z), distance)` is left, the selection depends on fixed coordinates. Check it if you change dimensions.

## Modifying the geometry

- `split` cuts a body with a plane. Use it to mesh with hexahedra or to load only part of a face.
- `unite` merges bodies into one. `bond` joins them and each one keeps its material: this simulates a bonded contact.
- Two touching bodies are **not** bonded until you use `bond`. There is no contact with separation or friction.
- `import_cad` reads STEP, IGES and BREP files. If the file has faces that do not form a solid, they are shown in sand color: join them with **Repair > Stitch**.

### Preparing the geometry

The **Prepare** group looks for what usually has to be fixed before meshing. Every tool works in the same way:

1. Choose the tool and press **Find**. The bodies become transparent and what was found is shown in pink.
2. Click what you want, in the view or in the list. It turns green; another click leaves it out.
3. Press the confirmation button, for example **Bond (2)**. Only then is the model changed, with new lines in the script. **Cancel** leaves everything as it was.

| Tool | What it finds | What it does when you confirm |
|---|---|---|
| Bond contacts | Bodies that touch and are not bonded | Bonds them; each one keeps its material |
| Imprint contacts | The same contacts | Marks the outline of each body on the other, without bonding them |
| Interference | Bodies that occupy the same space | The larger one loses the common volume; of two identical ones, one is deleted |
| Clearance | Bodies closer than a maximum gap | The largest stays in place and the others move until a face rests on it; bonded bodies move together |
| Volume extract | Space enclosed by one body or several that touch: the inside of a tube, holes and closed voids | Creates a body that fills it, for example the fluid. Openings are closed flush with their face |
| Fill holes | Round holes: through, blind, stepped or countersunk | Closes them. The list says which ones cannot be filled |
| Show bonded bodies | Bodies already bonded | Nothing: it only shows them |

**Remove faces** is for other details, such as a boss or a slot: select all their faces yourself. It cannot remove fillets. Fill holes and remove faces before splitting or bonding the body.

In a script, the searches return a list and do not change the model:

```python
for c in m.find_contacts():
    print(c.text)
    m.bond(*c.bodies)
for g in m.find_gaps(max_gap=0.1):
    m.close_gap(*g.bodies)          # the second one moves
for h in m.find_holes(max_radius=2):
    m.remove_faces(h.bodies[0], h.faces)
m.imprint(plate, block)
```

### Joining bodies that keep their own mesh

`bond` makes both bodies share nodes, so they have to touch exactly. The **Joints** group joins them without that, and also across a gap. The bodies move together at the joint and conduct heat through it without resistance.

| Tool | What it finds | What it does when you confirm |
|---|---|---|
| Force share | Bodies not joined that touch or are closer than a maximum gap | Joins the faces that face each other |
| Spot welds | Places for rows of spots between flat faces that face each other | Joins the bodies only at those circles |
| Fillet weld | Straight or circular edges that rest on a flat face of another body | Adds a bead, a new body joined to both, with the material of the first |

**Join selected faces or edges** is for what the search does not find: click the first field and select in the view, then click the second one and select again.

```python
m.tie(lid, box, max_gap=0.5)
m.tie(m.edges(rib, z="min"), m.faces(plate, z="max"))
for s in m.find_spot_welds(lower, upper, diameter=5, spacing=25):
    print(s.point)
m.spot_weld(lower, upper, [(20, 10, 2), (45, 10, 2)], 5)
bead = m.weld(m.edges(tube, z="min", radius=20), plate, 4)
fluid = m.extract_volume(tube, inside=(0, 0, 50))
```

- The stresses next to a joint are approximate, within about one element: read them farther away, or use `bond` there.
- Two parts of a face already joined to another one follow a single partner: the first joint in the script wins.
- Join the bodies after cutting them. If you move welded bodies later, move them together with their beads.
- A support or a temperature on one side of a joint also reaches the other body. If the meshes do not allow it, the solution stops and says what to change.
- The rest of the faces stays free, without contact: under compression, welded bodies can overlap a little.

### Repairing the geometry

The **Repair** group works in the same way: find, choose and confirm. What is too small to see is marked with a dot. Repair a body before splitting it or bonding it.

First, for files whose faces do not form a solid, in this order. If Messages says that the new body cannot be meshed yet, continue with **Short edges** and repeat **Inexact edges**:

| Tool | What it finds | What it does when you confirm |
|---|---|---|
| Duplicate faces | Faces that are in the file twice | Deletes the extra one |
| Stitch | Faces whose edges coincide | Joins them; when they close a volume, it becomes a body. Bodies that touch are separated, and a closed shell inside another is a void |
| Gaps between surfaces | Edges that almost coincide | Joins the faces across the gap |
| Inexact edges | Edges that are not at the intersection of their faces, as after closing a gap | Computes them again |

Then, for any body:

| Tool | What it finds | What it does when you confirm |
|---|---|---|
| Bad faces | Faces with geometric errors | Corrects them, or builds them again on their outline |
| Short edges | Edges that force tiny elements | Turns each one into a point |
| Small faces | Tiny or sliver faces | Removes them and joins the ones around them |
| Split edges | Edges divided by points that are not needed | Makes them one edge |
| Extra edges | Edges between faces of the same surface | Removes them. It also undoes an imprint |
| Merge faces | Faces that meet almost without an edge | Replaces them by a single one, so the mesh does not follow the line between them |

Removing short edges and small faces moves the faces around them by about the size of the detail. **Merge faces** is an approximation when the faces are on different surfaces: Messages reports how far the new face is, at most 0.5% of the body size. It leaves out fillets; to choose the faces yourself, use **Merge selected faces**.

```python
m.import_cad("cover.step")
m.stitch(m.surfaces[0])                      # returns the bodies that become closed
for g in m.find_surface_gaps(max_gap=0.1):
    print(g.text)
solid = m.stitch(m.surfaces[0], tolerance=0.1)[0]
for f in m.find_small_faces(solid):
    print(f.text, f.problem)
```

As the model is a script, you can use loops and formulas:

```python
for i in range(6):
    m.subtract(plate, m.cylinder((20 + 30 * i, 25, -1), "z", radius, thickness + 2))
```

## Materials

Materials are defined and assigned once, in the **Geometry** tab, and serve every analysis. With a single material you do not need to assign it. To change one, choose its name in **Define or edit a material**, or right-click it in the **Model** panel.

The form lists the properties. Press **Edit...** next to one to define it in its own window. When it is ready, the list marks it with ✓; ⚠ means that its file or its table cannot be used, and the tooltip says why. Leave undefined the properties you do not use. Then press **Add to model**.

A property can be given in three ways:

- **Constant**: one value for every temperature. A variable or a formula of the script is also valid.
- **Table**: temperature and value, typed in the window.
- **From file**: the values at several temperatures, read from a text file.

Between two points the program interpolates linearly; outside them it uses the value at the end. The window shows the curve as the solver reads it: move the cursor over the plot to read values.

The file starts with the name of the property and the units, followed by one point per line:

```
# MYONX_PROPERTY: YOUNGS_MODULUS
# UNITS: degC, Pa
20, 200e9
200, 190e9
400, 170e9
```

| Property | Header name | In the script |
|---|---|---|
| Young's modulus | `YOUNGS_MODULUS` | `E` |
| Poisson's ratio | `POISSON_RATIO` | `nu` |
| Density | `DENSITY` | `density` |
| Thermal conductivity | `THERMAL_CONDUCTIVITY` | `conductivity` |
| Specific heat | `SPECIFIC_HEAT` | `specific_heat` |
| Thermal expansion | `THERMAL_EXPANSION` | `expansion` |

- **Template...** saves an example file with the right header, ready to edit.
- The units are only a label: the program does not convert them. Use the same units as in the rest of the model.
- If the file is in the folder of the script, or below it, the path is relative: you can move the whole folder.

In the script, a table is a list of points:

```python
m.material("steel", E="properties/E.csv", nu=0.3, expansion=[(20, 11.5e-6), (400, 13.5e-6)])
```

## Controlling the mesh

- `mesh_settings(size=5)` sets the general size. Order 2 (the default) gives better stresses than order 1.
- `refine(region, size=1)` uses smaller elements on a face, edge, point or body.
- `divide_edges(edges, 12, ratio=1.3)` places 12 elements on each edge, each one 1.3 times larger than the previous one away from the ends. With `toward="center"` or `toward=m.faces(x=0)` they concentrate elsewhere.
- `inflation(faces, thickness=0.1, n=4, growth=1.3)` places thin elements next to a surface, inward. Use it for sudden heating or for stresses that change quickly near a wall.
- `face_mesh(faces, "quadrilaterals")` chooses triangles or quadrilaterals on faces.

### Method of each solid

By default, solids are meshed with tetrahedra. **Mesh method** sets another one for each solid:

| Method | When to use it | In the script |
|---|---|---|
| Automatic | You want hexahedra where possible and tetrahedra elsewhere | `automatic_mesh()` |
| Mapped hexahedra | Bodies with six four-sided faces | `mapped_mesh(body, 20, 4, 4, ratio=(1.2, 1, 1))` |
| Sweep | A face that repeats up to the opposite one, straight or revolved: plates with holes, tubes, disks | `sweep_mesh(body, layers=10)` |
| Tetrahedra | Any shape. `"delaunay"` is the most robust, `"frontal"` gives more regular elements and `"hxt"` is the fastest for large meshes | `tetrahedra(body, algorithm="hxt")` |
| Hexahedra in any shape | Advanced: splits each tetrahedron into four distorted hexahedra. Keeping the tetrahedra is usually better | `split_into_hexahedra(body)` |

Where a hexahedral solid is bonded to a tetrahedral one, the program places pyramids in the tetrahedral one so that all the nodes match.

### Meshing a single solid

In **Thermal** or **Structural**, right-click a solid, in the view or in the **Model** panel, and choose **Mesh only this solid**. If several are selected, all of them are meshed.

- The other solids do not change: they keep their mesh, or look transparent if they have none yet.
- On a face bonded to a solid already meshed, its nodes are used. So the order matters: mesh the most important one first.
- A setting added later does not change solids already meshed this way. To apply it, mesh the solid again. The exception is the element order, which is the same in the whole model.
- Two bonded solids go together (select both) if both are split into hexahedra, if both are mapped with tetrahedra, or if inflation layers go from one to the other.
- **Remove mesh** deletes it without changing the others. **Mesh** (F6) and **Solve** (F7) complete the missing solids.

Each step stays in the script as `m.generate_mesh(body)` or `m.clear_mesh(body)`, in the order you did it. If you mesh a solid again and see two equal lines, do not delete the first one: its neighbors use those nodes. The example `Mesh methods`, in **File > Examples**, uses several methods in one part.

### When the mesh is generated again

**Solve** uses the mesh you already generated. It is made again only when something that defines it changes: the geometry or a mesh setting. Changing loads, supports or materials keeps it, and **Messages** says "using the one already generated". The program keeps these meshes while it is open: the first time you solve after opening it, the mesh is generated once.

### Is the mesh fine enough?

Halve the element size and solve again. If the result changes little, it is enough. At a reentrant corner without a fillet, the stress grows without limit as you refine: add the real fillet.

## Thermal analysis and its effect on the structure

1. In **Geometry**, define the material with everything you will use: thermal conductivity, Young's modulus, Poisson's ratio and thermal expansion. For a transient analysis add density and specific heat.
2. In **Thermal**, set its mesh and add temperatures, convection, heat flux or heat generation. A face without loads is insulated.
3. Use **Solve > Steady-state thermal** or **Transient thermal**.
4. In **Structural**, set its mesh and define the supports.
5. Open **Temperature mapping** and choose where the temperatures come from. Press **Interpolate**: the view shows them on the structural mesh.
6. Use **Solve > Structural analysis**.

**Temperature mapping** accepts:

- **From a thermal result of this model**: the result of the Thermal tab. In a transient analysis, choose the time point.
- **From a thermal results file (.myx)**: the result of another Myon-X model, saved in its results folder. It must have the same geometry, in the same position and units; the mesh can be different.
- **Uniform temperature or function**: a number or a function `T(x, y, z)`.

The **stress-free temperature** is the one at which the solid has no thermal strain.

Computed temperatures are kept while the program is open. If you only change the structural part, they are not computed again.

In the script, each part starts with `m.analysis("thermal")` or `m.analysis("structural")`. The mesh settings after that line apply only to that analysis:

```python
m.analysis("thermal")
m.mesh_settings(8)
thermal = m.solve_thermal()
m.analysis("structural")
m.mesh_settings(5)
m.apply_temperature(thermal, stress_free=20)
r = m.solve()
```

To use a file: `m.apply_temperature("other_results/thermal_thermal.myx", stress_free=20)`.

The film coefficient can change with time or temperature. In natural convection it depends on the difference between the surface and the fluid:

```python
m.convection(m.faces(z="max"), [(0, 0), (20, 6), (100, 9)], 20, varies_with="difference")
```

There is a complete example: `Brake disk`, in **File > Examples**.

## Beams and trusses

**File > New frame model** changes the forms. Nodes and elements are numbered from 1. For beams, give the direction of the depth: `0, 0, 1` for a horizontal beam and `1, 0, 0` for a column.

**Profiles** has the cross sections. **Standard profile** is a catalog of 1551 commercial steel profiles, American (W, S, HP, C, MC, L, HSS, pipe) and European (IPE, HE, IPN, UPE, UPN, L), with a drawing and the properties of each one. Choose the length unit of your model. There are also I, channel, angle, tee and rectangular tube sections with your own dimensions, and **Section from an outline** for any other shape.

**Real sections**, above the view, draws each beam with the shape of its section instead of a line, also in the results.

In the results you can see the deformed shape and the diagrams of axial force, shear, torsion and bending moment.

- Angles bend about their inclined principal axes, so a vertical load also moves them sideways.
- Loads and supports act at the centroid of the section. In channels, angles and tees, the torsion caused by the distance to the shear center is not included.

### From solids to beams

In a solid model, **Beams > Convert to beams** finds the straight bodies with a constant section, at least three times longer than wide. Choose them and press **Convert**. The program writes `frame = m.to_beams(...)` and shows the structure: its supports and loads are separate from those of the solids. Use the **Show** list to go back to the geometry.

- Assign a material to the bodies first.
- The section is exact, whatever its shape. **Change the section of beams** replaces it, for example with a standard profile. The local y axis of a converted beam is the direction in which the solid is stiffest: for angles and tees, give the depth direction and check it with **Real sections**.
- Beams of bodies that touch share a node, at the intersection of their axes. If the axes do not intersect, a short beam joins them, and Messages says so. Bodies that touch along their length are not connected, and Messages warns about it: unite them first.
- To include bodies that you add later, delete the line from the script and convert again.

The example `Solids to beams` compares both models of a portal frame.

## Results

- Click the part to read the value at a node.
- **Deformed shape** scales the displacements so that they can be seen. The number is the scale factor; empty, the program chooses it.
- **Section** shows the interior.
- In a transient analysis, move the time with the slider.

### Output files

When you solve a saved script, Myon-X creates a folder next to it. For `bracket.py` it is `bracket_results`:

| File | Content |
|---|---|
| `thermal.out`, `structural.out` | Everything the console showed in that analysis; `solve.out` if you solved the whole script |
| `thermal_<name>.myx`, `structural_<name>.myx` | Complete result, with its mesh. The thermal one can be used in **Temperature mapping** |
| `*.vtk` | Mesh and result, to open them in ParaView |
| `*.csv` | Values at every node, to open them in a spreadsheet |

`<name>` is the variable of the result in the script. Solving again replaces the files of that analysis; files you add to the folder are not touched. `files.json` is the list of those written by the program. **Solve > Open results folder** opens it. If the script has not been saved, these files are not written.

## Running without the window

`myonx.exe` runs a model in a console. It is in the installation folder:

```
"%LOCALAPPDATA%\Programs\Myon-X\myonx.exe" model.py
```

If you updated from an early version, the folder may still be called `Analisis estructural`. With `--validate --detail` instead of the model, it repeats the comparison with known solutions.

## What it does not do

- Only linear static structural analysis: no plasticity, large displacements, buckling or vibrations.
- No contact with separation or friction.
- No radiation.
- It does not read thermal results from other programs, or scripts with the Spanish commands of version 0.5 and earlier.
- If the conductivity or the film coefficient change enormously within a few degrees, the solution stops with an error.

Always check the reactions and the order of magnitude with a hand calculation before using a result.
