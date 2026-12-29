"""Comandos que la ventana ofrece como formularios. Cada uno escribe una línea del script."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..errores import ModelError
from .guion import TERMICOS, cuantos


@dataclass(frozen=True)
class Campo:
    """tipo: numero, expresion, vector, texto, cuerpo, cuerpos, caras, aristas, puntos, zona,
    archivo, resultados (un archivo .myx), termico (un resultado del script), nombre_material, propiedad,
    perfil (del catálogo), material u opcion. Con `clave` se escribe clave=valor; vacío, se omite."""

    etiqueta: str
    tipo: str = "numero"
    defecto: str = ""
    clave: str = ""
    opciones: tuple = ()
    opcional: bool = False
    ayuda: str = ""  # lo que se lee al dejar el cursor sobre el campo
    al_confirmar: bool = False  # de una búsqueda: solo lo usa la operación que se confirma


@dataclass(frozen=True)
class Comando:
    grupo: str
    titulo: str
    metodo: str
    campos: tuple = ()
    base: str = ""  # nombre de la variable que recibe el resultado
    lugar: str = "model"
    nota: str = ""
    zonas: tuple = field(default=("faces",))
    accion: str = ""  # de una búsqueda: qué se hace con lo encontrado (ver revisor.py), o "ver"
    confirma: str = ""  # texto del botón que confirma esa operación

    @property
    def apartados(self):
        """En qué pestañas de la ventana se ofrece."""
        if self.metodo in TERMICOS:
            return ("thermal",)
        return GRUPOS.get(self.grupo, ("structural",))


GRUPOS = {
    "Create": ("geometria",),
    "Modify": ("geometria",),
    "Prepare": ("geometria",),
    "Repair": ("geometria",),
    "Joints": ("geometria",),
    "Beams": ("geometria",),
    "Materials": ("geometria",),
    "Mesh": ("thermal", "structural"),
    "Mesh method": ("thermal", "structural"),
    "Temperature mapping": ("structural",),
    "Thermal loads": ("thermal",),
}
AYUDA_GRUPOS = {
    "Create": "Create primitives, extrusions and revolutions, or import CAD geometry.",
    "Modify": "Boolean operations, splits, bonded contacts, fillets and rigid transformations.",
    "Prepare": "Find contacts, overlaps, gaps and small details, choose which ones to fix and confirm.",
    "Repair": "Find defects of imported geometry and details too small for the mesh, choose which ones to fix and confirm.",
    "Joints": "Join bodies that keep their own mesh: at facing faces, with spot welds or with weld beads.",
    "Beams": "Turn slender bodies into a frame model, which solves in an instant.",
    "Materials": "Define materials once, for the thermal and the structural analysis, and assign them to bodies.",
    "Mesh": "Element size, order and local refinement of the mesh of this analysis.",
    "Mesh method": "Choose how each body is meshed: mapped, swept, tetrahedral or automatic.",
    "Temperature mapping": "Interpolate a temperature field onto the structural mesh, from this or another model.",
    "Supports and loads": "Boundary conditions of the structural analysis.",
    "Thermal loads": "Boundary conditions of the thermal analysis.",
    "Solve": "Run the analysis and show its results.",
    "Properties": "Materials and cross sections of the frame model.",
    "Profiles": "Cross sections from the catalog of standard profiles, or with your own dimensions.",
    "Structure": "Nodes, beams and truss members.",
}
ACOPLAR = "Temperature mapping"

C = Campo
_eje = C("Axis", "opcion", '"z"', opciones=('"x"', '"y"', '"z"'), ayuda="Direction of the axis of revolution.")
_tiempo = "Accepts a number, a table [(time, value), ...] or a function of time."
_propiedad = "A constant value, or the property at several temperatures, from a table or a file."
_libre = C("Stress-free temperature", defecto="20", clave="stress_free",
           ayuda="Reference temperature at which the solid has no thermal strain.")
_instante = C("Time point", clave="time", opcional=True,
              ayuda="Time of a transient result. Empty: the last time point.")


_holgura = C("Maximum gap", clave="max_gap", opcional=True, ayuda="Bodies farther apart are ignored. Empty: 1% of the model size.")


def _nombre(defecto):
    return C("Name", "texto", defecto, ayuda="Name used to refer to it in the script.")


SOLIDO = [
    Comando(
        "Create", "Box", "box",
        (C("Corner", "vector", "0, 0, 0", ayuda="Coordinates x, y, z of the corner with the lowest values."),
         C("Dimensions", "vector", "1, 1, 1", ayuda="Lengths along x, y and z.")),
        "box", nota="Rectangular block aligned with the global axes.",
    ),
    Comando(
        "Create", "Cylinder", "cylinder",
        (C("Base center", "vector", "0, 0, 0"), _eje, C("Radius", defecto="0.5"), C("Height", defecto="1"),
         C("Angle", defecto="360", clave="angle", ayuda="Sweep angle in degrees; less than 360 gives a sector.")),
        "cylinder", nota="Solid cylinder, or a cylindrical sector if the angle is less than 360 degrees.",
    ),
    Comando(
        "Create", "Cone", "cone",
        (C("Base center", "vector", "0, 0, 0"),
         C("Axis vector", "vector", "0, 0, 1", ayuda="Direction of the axis; its length is the height of the cone."),
         C("Base radius", defecto="0.5"), C("Top radius", defecto="0", ayuda="Zero gives a pointed cone.")),
        "cone", nota="Cone or truncated cone.",
    ),
    Comando("Create", "Sphere", "sphere", (C("Center", "vector", "0, 0, 0"), C("Radius", defecto="0.5")), "sphere",
            nota="Solid sphere."),
    Comando(
        "Create", "Torus", "torus",
        (C("Center", "vector", "0, 0, 0"), C("Radius", defecto="1", ayuda="From the center to the axis of the tube."),
         C("Tube radius", defecto="0.2")),
        "torus", nota="Solid ring around the z axis.",
    ),
    Comando(
        "Create", "Extrude a profile", "extrude",
        (C("Profile points", "expresion", "[(0, 0, 0), (1, 0, 0), (0, 1, 0)]"),
         C("Vector", "vector", "0, 0, 1", ayuda="Direction and length of the extrusion.")),
        "extrusion", nota="Sweeps a closed planar profile along a vector. The points go in order and lie on one plane.",
    ),
    Comando(
        "Create", "Revolve a profile", "revolve",
        (C("Profile points", "expresion", "[(1, 0, 0), (2, 0, 0), (2, 0, 1), (1, 0, 1)]"),
         C("Axis point", "vector", "0, 0, 0"), _eje, C("Angle", defecto="360", ayuda="In degrees.")),
        "revolution", nota="Rotates a closed planar profile about an axis.",
    ),
    Comando("Create", "Import STEP, IGES or BREP", "import_cad", (C("File", "file"),), "part",
            nota="Imports CAD geometry. If the file contains several bodies, they are kept together in one variable."),
    Comando("Modify", "Unite into one body", "unite", (C("Bodies", "bodies"),), "union",
            nota="Boolean union: the bodies become a single one, without internal faces."),
    Comando("Modify", "Subtract", "subtract",
            (C("Body", "body", ayuda="Body that is cut."), C("Tools", "bodies", ayuda="Bodies removed from it.")),
            nota="Boolean difference: removes the tool bodies from the first body."),
    Comando("Modify", "Intersect", "intersect", (C("Body", "body"), C("With", "bodies")),
            nota="Boolean intersection: keeps only the common volume."),
    Comando(
        "Modify", "Split with a plane", "split",
        (C("Body", "body"), C("Plane point", "vector", "0, 0, 0"),
         C("Normal", "opcion", '"x"', opciones=('"x"', '"y"', '"z"')),
         C("Keep the parts bonded", "opcion", "True", "bonded", ("True", "False"),
           ayuda="True: the parts share the nodes of the cut. False: they are independent bodies.")),
        "parts", nota="Cuts a body in two with a plane.",
    ),
    Comando("Modify", "Bond touching bodies", "bond", (C("Bodies", "bodies"),),
            nota="Simulates a bonded contact: the bodies share the nodes of their common faces and each one keeps its "
            "material."),
    Comando("Modify", "Fillet edges", "fillet",
            (C("Body", "body"), C("Edges", "edges"), C("Radius", defecto="0.1")),
            nota="Rounds the selected edges with a constant radius."),
    Comando("Modify", "Chamfer edges", "chamfer",
            (C("Body", "body"), C("Edges", "edges"), C("Distance", defecto="0.1")),
            nota="Bevels the selected edges."),
    Comando("Modify", "Move", "move", (C("Bodies", "bodies"), C("Vector", "vector", "1, 0, 0", "vector")),
            nota="Translates the bodies."),
    Comando(
        "Modify", "Rotate", "rotate",
        (C("Bodies", "bodies"), C("Axis point", "vector", "0, 0, 0", "point"),
         C("Axis", "opcion", '"z"', "axis", ('"x"', '"y"', '"z"')), C("Angle in degrees", defecto="90", clave="angle")),
        nota="Rotates the bodies about an axis.",
    ),
    Comando("Modify", "Copy", "copy", (C("Body", "body"), C("Vector", "vector", "1, 0, 0")), "duplicate",
            nota="Creates a translated copy with the same material."),
    Comando("Modify", "Delete", "delete", (C("Bodies", "bodies"),), nota="Removes the bodies from the model."),
    Comando("Prepare", "Bond contacts", "find_contacts", accion="bond", confirma="Bond",
            nota="Finds the bodies that touch and are not bonded. The ones you confirm share the nodes of their common faces."),
    Comando("Prepare", "Imprint contacts", "find_contacts", accion="imprint", confirma="Imprint",
            nota="Finds the bodies that touch and marks on each one the outline of the other, without bonding them. The "
            "marked region is a separate face, where you can apply loads or refine the mesh."),
    Comando("Prepare", "Interference", "find_interference", accion="subtract", confirma="Remove overlap",
            nota="Finds bodies that occupy the same space. The larger body loses the common volume; of two identical bodies, "
            "one is deleted."),
    Comando("Prepare", "Clearance", "find_gaps",
            (C("Maximum gap", clave="max_gap", opcional=True, ayuda="Larger gaps are ignored. Empty: 1% of the model size."),),
            accion="close", confirma="Close gap",
            nota="Finds bodies that almost touch. The largest stays in place and the others move until a face rests on it."),
    Comando("Prepare", "Fill holes", "find_holes",
            (C("Maximum radius", clave="max_radius", opcional=True, ayuda="Larger holes are ignored. Empty: all of them."),),
            accion="fill", confirma="Fill",
            nota="Finds round holes, through, blind or stepped, and closes the ones you confirm."),
    Comando("Prepare", "Volume extract", "find_cavities", accion="extract_volume", confirma="Create volume",
            nota="Finds the space enclosed by one body or by several that touch, such as the inside of a tube, a hole or a closed "
            "void, and creates a body that fills it, for example the fluid. Openings are closed flush with the face where they are."),
    Comando("Prepare", "Remove faces", "remove_faces", (C("Body", "body"), C("Faces", "faces")),
            nota="Removes a detail, such as a boss or a slot, and closes the body. Select all its faces."),
    Comando("Prepare", "Show bonded bodies", "find_connections", accion="ver",
            nota="Shows which bodies are bonded and the faces they share. It does not change the model."),
    Comando("Joints", "Force share", "find_ties", (_holgura,), accion="tie", confirma="Join",
            nota="Finds bodies that touch or almost touch and are not joined. The ones you confirm move together and conduct heat at "
            "the faces that face each other, across the gap and without changing the geometry or matching the meshes."),
    Comando("Joints", "Join selected faces or edges", "tie",
            (C("Faces or edges", "region", ayuda="One side, for example the edges of a plate."),
             C("Join to", "region", ayuda="The other side: click here first, and then its faces in the 3D view."),
             C("Maximum gap", clave="max_gap", opcional=True, ayuda="Parts farther apart stay free. Empty: any distance.")),
            nota="Joins two sides that the search did not find. Click in a field and then select in the 3D view."),
    Comando("Joints", "Spot welds", "find_spot_welds",
            (C("Diameter", defecto="5", clave="diameter"),
             C("Spacing", clave="spacing", opcional=True, ayuda="Between centers. Empty: 5 diameters."),
             C("Distance to the edges", clave="edge_distance", opcional=True, ayuda="From the centers. Empty: 1.5 diameters."),
             _holgura),
            accion="spot_weld", confirma="Weld",
            nota="Proposes rows of spots between flat faces that face each other. The ones you confirm join both bodies only at "
            "those circles."),
    Comando("Joints", "Fillet weld", "find_welds",
            (C("Bead size", defecto="5", clave="size", al_confirmar=True, ayuda="Leg of the bead, equal on both bodies."), _holgura),
            accion="weld", confirma="Weld",
            nota="Finds straight or circular edges that rest on a flat face of another body. Each one you confirm gets a bead, which is "
            "a new body joined to both, with the material of the first."),
    Comando("Beams", "Convert to beams", "find_beams", accion="to_beams", confirma="Convert",
            nota="Finds straight bodies of constant section and builds a frame model with their center lines and exact sections. Beams "
            "of bodies that touch share a node. The solids stay as they were; the new model has its own supports and loads."),
    Comando("Repair", "Stitch", "find_stitches",
            (C("Tolerance", clave="tolerance", opcional=True, ayuda="Largest distance between two edges that are the same one. "
               "Empty: 1e-5 of the size of the surfaces."),),
            accion="stitch", confirma="Stitch",
            nota="Finds imported faces that do not form a solid and whose edges coincide, and joins them. When they close a "
            "volume, it becomes a body."),
    Comando("Repair", "Gaps between surfaces", "find_surface_gaps",
            (C("Maximum gap", clave="max_gap", opcional=True, ayuda="Larger gaps are ignored. Empty: 1% of the size of the surfaces."),),
            accion="stitch", confirma="Close gap",
            nota="Finds edges of imported faces that almost coincide and joins the faces across the gap."),
    Comando("Repair", "Duplicate faces", "find_duplicate_faces", accion="remove_surfaces", confirma="Delete",
            nota="Finds imported faces that are in the file twice and deletes the extra one."),
    Comando("Repair", "Bad faces", "find_bad_faces", accion="repair_faces", confirma="Repair",
            nota="Finds faces with geometric errors and corrects them, or builds them again on their outline."),
    Comando("Repair", "Inexact edges", "find_inexact_edges",
            (C("Minimum error", clave="min_error", opcional=True, ayuda="Smaller errors are ignored. Empty: 1e-6 of the model size."),),
            accion="refine_edges", confirma="Recompute",
            nota="Finds edges that are not at the exact intersection of their faces, as after closing a gap, and computes them again."),
    Comando("Repair", "Short edges", "find_short_edges",
            (C("Maximum length", clave="max_length", opcional=True,
               ayuda="Longer edges are ignored. Empty: 1% of the model size, or 10% of the thickness of the body if it is less."),),
            accion="collapse_edges", confirma="Remove",
            nota="Finds edges so short that they force tiny elements, and turns each one into a point."),
    Comando("Repair", "Small faces", "find_small_faces",
            (C("Maximum width", clave="max_width", opcional=True,
               ayuda="Wider faces are ignored. Empty: 1% of the model size, or 10% of the thickness of the body if it is less."),),
            accion="remove_small_faces", confirma="Remove",
            nota="Finds tiny or sliver faces, removes them and joins the faces around them."),
    Comando("Repair", "Split edges", "find_split_edges", accion="merge_edges", confirma="Merge",
            nota="Finds edges divided by points that are not needed, and makes them one edge."),
    Comando("Repair", "Extra edges", "find_extra_edges", accion="remove_edges", confirma="Remove",
            nota="Finds edges between faces of the same surface and removes them. It also undoes an imprint."),
    Comando("Repair", "Merge selected faces", "merge_faces",
            (C("Body", "body"), C("Faces", "faces"),
             C("Maximum deviation", clave="max_deviation", opcional=True,
               ayuda="Largest distance between the new face and the original ones. Empty: 0.5% of the body size.")),
            nota="Replaces the neighboring faces you select by a single one. Messages reports how far it is from the original ones."),
    Comando("Repair", "Merge faces", "find_smooth_faces",
            (C("Maximum angle", defecto="5", clave="max_angle", ayuda="In degrees, between two neighboring faces."),),
            accion="merge_faces", confirma="Merge",
            nota="Finds neighboring faces that meet almost without an edge and replaces them by a single one, so the mesh does not "
            "follow the line between them. Messages reports how far the new face is from the original ones."),
    Comando(
        "Materials", "Define or edit a material", "material",
        (C("Name", "nombre_material", "steel", ayuda="Choose an existing material to edit it, or type a new name."),
         C("Young's modulus E", "propiedad", "", "E", opcional=True, ayuda=_propiedad),
         C("Poisson's ratio", "propiedad", "", "nu", opcional=True, ayuda=_propiedad),
         C("Density", "propiedad", "", "density", opcional=True, ayuda=_propiedad),
         C("Thermal conductivity", "propiedad", "", "conductivity", opcional=True, ayuda=_propiedad),
         C("Specific heat", "propiedad", "", "specific_heat", opcional=True, ayuda=_propiedad),
         C("Thermal expansion", "propiedad", "", "expansion", opcional=True, ayuda=_propiedad),
         C("Expansion reference T", defecto="", clave="T_expansion", opcional=True,
           ayuda="Temperature from which the secant expansion coefficient was measured. Empty: the stress-free "
           "temperature.")),
        lugar="material",
        nota="Press Edit... to define each property: a value, a table or a file with temperature-value points. ✓ marks the "
        "ones that are ready; leave the others undefined. The same material serves the thermal and the structural analysis.",
    ),
    Comando("Materials", "Assign to bodies", "assign", (C("Material", "material"), C("Bodies", "bodies")),
            nota="Assigns a material to bodies for every analysis. With a single material this is not needed."),
    Comando(
        "Mesh", "General settings", "mesh_settings",
        (C("Element size", defecto="", clave="size", opcional=True, ayuda="Maximum element edge. Empty: automatic."),
         C("Order", "opcion", "2", "order", ("2", "1"), ayuda="2: quadratic elements, more accurate. 1: linear, faster."),
         C("Elements per turn on curves", defecto="12", clave="curvature", opcional=True,
           ayuda="Number of elements along a full circle; it refines curved faces.")),
        nota="Element size and order of the mesh of this analysis.",
    ),
    Comando(
        "Mesh", "Refine a region", "refine",
        (C("Region", "region", ayuda="Faces, edges, points or a body."), C("Size", defecto="0.05"),
         C("Transition distance", clave="transition", opcional=True,
           ayuda="Distance over which the size grows back to the general one.")),
        nota="Smaller elements in and around a region, for example near a stress concentration.",
    ),
    Comando(
        "Mesh", "Edge divisions", "divide_edges",
        (C("Edges", "edges"), C("Divisions", defecto="10"),
         C("Growth ratio", clave="ratio", opcional=True, ayuda="Size ratio between consecutive elements."),
         C("Concentrate toward", "opcion", '"ends"', "toward", ('"ends"', '"center"'), True)),
        nota="Sets the number of elements along edges. With a ratio greater than 1, for example 1.3, the elements grow "
        "away from the ends, the center or a selection that you type, such as m.faces(x=0).",
    ),
    Comando(
        "Mesh", "Inflation layers", "inflation",
        (C("Faces", "faces"), C("First layer thickness", defecto="0.01"), C("Layers", defecto="4", clave="n"),
         C("Growth ratio", defecto="1.3", clave="growth", ayuda="Thickness ratio between consecutive layers."),
         C("Body", "body", "", "body", opcional=True, ayuda="Only needed if two bodies share the face.")),
        nota="Thin element layers next to faces, inward from the body, to capture steep gradients.",
    ),
    Comando(
        "Mesh", "Triangles or quadrilaterals", "face_mesh",
        (C("Faces", "faces"),
         C("Shape", "opcion", '"quadrilaterals"', opciones=('"quadrilaterals"', '"triangles"')),
         C("Algorithm", "opcion", "None", "algorithm", ("None", '"delaunay"', '"frontal"', '"meshadapt"', '"packing"'))),
        nota="Element shape on faces. A tetrahedral body connects to quadrilaterals with pyramids.",
    ),
    Comando(
        "Mesh method", "Automatic: hexahedra where possible", "automatic_mesh",
        (C("Bodies", "bodies", opcional=True),
         C("Try sweeping as well", "opcion", "True", "sweep", ("True", "False"))),
        nota="Mapped mesh if the body has six four-sided faces, sweep if a face can be extruded or revolved, and "
        "tetrahedra otherwise. Without selected bodies it applies to all of them.",
    ),
    Comando(
        "Mesh method", "Mapped hexahedra", "mapped_mesh",
        (C("Body", "body"), C("Divisions in x", defecto="10"), C("Divisions in y", defecto="4"),
         C("Divisions in z", defecto="4"),
         C("Growth ratio x, y, z", "vector", "", "ratio", opcional=True,
           ayuda="1.3, 1, 1 concentrates the elements toward the lowest x."),
         C("From both ends in", "opcion", '""', "ends", ('""', '"x"', '"y"', '"z"', '"xy"', '"xz"', '"yz"', '"xyz"'))),
        nota="Structured mesh for a body with six four-sided faces.",
    ),
    Comando(
        "Mesh method", "Sweep", "sweep_mesh",
        (C("Body", "body"), C("Layers", clave="layers", opcional=True, ayuda="Divisions along the sweep. Empty: automatic."),
         C("Source face", "faces", clave="source", opcional=True), C("Growth ratio", clave="ratio", opcional=True),
         C("Elements", "opcion", '"hexahedra"', "elements", ('"hexahedra"', '"prisms"'))),
        nota="Repeats the mesh of a face up to the opposite one, straight or revolved: plates with holes, tubes, disks.",
    ),
    Comando(
        "Mesh method", "Tetrahedra", "tetrahedra",
        (C("Bodies", "bodies", opcional=True),
         C("Algorithm", "opcion", '"delaunay"', "algorithm", ('"delaunay"', '"frontal"', '"hxt"'))),
        nota="For any shape. Delaunay is the most robust, Frontal gives more regular elements and HXT is the fastest for "
        "large meshes.",
    ),
    Comando(
        "Mesh method", "Hexahedra in any shape", "split_into_hexahedra", (C("Bodies", "bodies", opcional=True),),
        nota="Advanced: splits each tetrahedron into four hexahedra. They are distorted; use it only if you need "
        "hexahedra and the other methods do not work.",
    ),
    Comando(
        ACOPLAR, "From a thermal result of this model", "apply_temperature",
        (C("Thermal result", "termico"), _instante, _libre), lugar="acoplar",
        nota="Interpolates the temperatures of the thermal mesh onto the structural mesh with the shape functions of the "
        "elements.",
    ),
    Comando(
        ACOPLAR, "From a thermal results file (.myx)", "apply_temperature",
        (C("Results file", "resultados", ayuda="File thermal_....myx in the results folder of another script."),
         _instante, _libre),
        lugar="acoplar",
        nota="Uses the thermal result of another Myon-X model. It must have the same geometry, in the same position and "
        "units; the mesh can be different.",
    ),
    Comando(
        ACOPLAR, "Uniform temperature or function", "apply_temperature",
        (C("Temperature", "expresion", "100", ayuda="A number or a function T(x, y, z)."), _libre), lugar="acoplar",
        nota="Prescribed temperature of the whole solid, without a thermal analysis.",
    ),
    Comando(
        "Supports and loads", "Support", "support",
        (C("Region", "region"),
         C("Type", "opcion", '"fixed"', opciones=('"fixed"', '"normal"', '"ux"', '"uy"', '"uz"', '"ux uy"', '"ux uz"',
                                                  '"uy uz"'))),
        nota='Restrains displacements. "normal" only prevents motion perpendicular to the face: use it for symmetry '
        "planes.",
    ),
    Comando(
        "Supports and loads", "Prescribed displacement", "support",
        (C("Region", "region"), C("ux", clave="ux", opcional=True), C("uy", clave="uy", opcional=True),
         C("uz", clave="uz", opcional=True)),
        nota="Imposes displacement values; the empty components stay free.",
    ),
    Comando("Supports and loads", "Pressure", "pressure", (C("Faces", "faces"), C("Pressure", "expresion", "1e6")),
            nota="Force per unit area normal to the face. Positive pushes into the body."),
    Comando("Supports and loads", "Total force", "force",
            (C("Faces or points", "region"), C("Force", "vector", "0, 0, -1000")),
            nota="Resultant force distributed uniformly over the faces, or shared among the points."),
    Comando("Supports and loads", "Surface traction", "traction",
            (C("Faces", "faces"), C("Traction", "vector", "0, 0, -1e6")),
            nota="Force per unit area in global axes."),
    Comando("Supports and loads", "Moment", "moment", (C("Faces", "faces"), C("Moment", "vector", "0, 0, 100")),
            nota="Total moment about the centroid of the faces, without net force."),
    Comando("Supports and loads", "Gravity", "gravity", (C("Acceleration", "vector", "0, 0, -9.81"),),
            nota="Body force of the self-weight. It needs the density of the materials."),
    Comando("Thermal loads", "Prescribed temperature", "temperature",
            (C("Region", "region"), C("Temperature", "expresion", "100")), nota="Fixes the temperature. " + _tiempo),
    Comando(
        "Thermal loads", "Convection", "convection",
        (C("Faces", "faces"), C("Film coefficient h", "expresion", "10"), C("Fluid temperature", "expresion", "20"),
         C("h varies with", "opcion", '"time"', "varies_with", ('"time"', '"surface"', '"film"', '"difference"'))),
        nota=_tiempo + ' With "surface", "film" (mean of surface and fluid) or "difference" (between both), the table of '
        "h is given by temperature.",
    ),
    Comando("Thermal loads", "Heat flux", "heat_flux", (C("Faces", "faces"), C("Flux", "expresion", "1000")),
            nota="Heat per unit area; positive enters the solid. " + _tiempo),
    Comando("Thermal loads", "Total heat flow", "heat_flow", (C("Faces", "faces"), C("Heat flow", "expresion", "100")),
            nota="Total heat per unit time distributed over the faces; positive enters the solid. " + _tiempo),
    Comando("Thermal loads", "Heat generation", "heat_generation",
            (C("Body", "body"), C("Heat per unit volume", "expresion", "1e5")), nota="Internal heat source. " + _tiempo),
    Comando(
        "Solve", "Structural analysis", "solve",
        (C("Linear hexahedra", "opcion", '"enhanced"', "formulation", ('"enhanced"', '"bbar"', '"full"'),
           ayuda="enhanced: no shear locking. bbar: nearly incompressible materials. full: standard integration."),),
        "result", "final", nota="Linear static solution: displacements, reactions and stresses.",
    ),
    Comando("Solve", "Steady-state thermal", "solve_thermal", (), "thermal", "final",
            nota="Temperature field in thermal equilibrium."),
    Comando(
        "Solve", "Transient thermal", "solve_transient",
        (C("Duration", defecto="10"), C("Steps", defecto="20", ayuda="Number of equal time steps."),
         C("Initial temperature", defecto="20", clave="initial"),
         C("Method", "opcion", '"euler"', "method", ('"euler"', '"crank-nicolson"'),
           ayuda="euler: robust. crank-nicolson: more accurate, but it can oscillate after sudden changes.")),
        "thermal", "final", nota="Temperature field over time. It needs the density and the specific heat.",
    ),
]  # fmt: skip

_NODOS = (C("Start node", "expresion", "1"), C("End node", "expresion", "2"), C("Material", "material"),
          C("Section", "section"))

_radio = C("Fillet radius", clave="r", opcional=True, ayuda="Between the web and the flanges.")
_cortante = C("Shear deformation", "opcion", "False", "shear", ("False", "True"),
              ayuda="True: adds the deflection due to shear, which matters in short beams.")


def _medidas(*pares):
    return tuple(C(n, defecto=str(v)) for n, v in pares)


BARRAS = [
    Comando(
        "Properties", "Material", "material",
        (_nombre("steel"), C("Young's modulus E", defecto="200e9"), C("Poisson's ratio", defecto="0.3", clave="nu")),
        nota="Linear elastic isotropic material.",
    ),
    Comando(
        "Profiles", "Standard profile", "standard_section",
        (C("Profile", "perfil", "W12X26"), C("Name", "texto", clave="name", opcional=True, ayuda="Empty: the designation of the profile."),
         C("Length unit of the model", "opcion", '"m"', "units", ('"m"', '"cm"', '"mm"', '"in"', '"ft"')), _cortante),
        nota="Commercial steel profile, American or European, with its real shape. The depth follows the local y axis.",
    ),
    Comando(
        "Profiles", "I section", "i_section",
        (_nombre("I"), *_medidas(("Depth h", 0.3), ("Flange width b", 0.15), ("Web thickness", 0.007), ("Flange thickness", 0.011)),
         _radio, _cortante),
        nota="The depth follows the local y axis.",
    ),
    Comando(
        "Profiles", "Channel", "channel_section",
        (_nombre("channel"), *_medidas(("Depth h", 0.2), ("Flange width b", 0.075), ("Web thickness", 0.0085), ("Flange thickness", 0.0115)),
         _radio, _cortante),
        nota="The flanges point to the local z axis. Loads act on the centroid: the torsion of loads outside the shear center is not "
        "included.",
    ),
    Comando(
        "Profiles", "Angle", "angle_section",
        (_nombre("angle"), *_medidas(("Leg along y", 0.1), ("Leg along z", 0.1), ("Thickness", 0.01)), _radio, _cortante),
        nota="It bends about its principal axes, which are inclined, so a vertical load also moves it sideways. It needs a space model.",
    ),
    Comando(
        "Profiles", "Tee", "tee_section",
        (_nombre("tee"), *_medidas(("Depth h", 0.15), ("Flange width b", 0.15), ("Web thickness", 0.007), ("Flange thickness", 0.011)),
         _radio, _cortante),
        nota="The flange is on the side of the local y axis.",
    ),
    Comando(
        "Profiles", "Rectangular tube", "box_section",
        (_nombre("box"), *_medidas(("Depth h", 0.2), ("Width b", 0.1), ("Wall thickness", 0.006)),
         C("Outer corner radius", clave="r", opcional=True), _cortante),
        nota="The depth follows the local y axis.",
    ),
    Comando(
        "Profiles", "Section from an outline", "outline_section",
        (_nombre("outline"), C("Outline", "expresion", "[(0, 0), (0.1, 0), (0.1, 0.02), (0, 0.04)]", ayuda="Points (y, z) in order."),
         C("Holes", "expresion", clave="holes", opcional=True, ayuda="List of outlines, such as [[(0.02, 0.01), ...]]."), _cortante),
        nota="Any shape. Its torsion constant and shear areas come from a finite element solution of the section.",
    ),
    Comando(
        "Profiles", "Change the section of beams", "change_section",
        (C("Section", "section"), C("Elements", "elementos", ayuda="Numbers separated by commas, such as 1, 2, 5."),
         C("Depth direction", "vector", clave="y_axis", opcional=True,
           ayuda="Direction of the depth of the new section, such as 0, 0, 1. Empty: the axes of the beam are kept.")),
        nota="Gives another section to beams that already exist, for example a standard profile to beams converted from solids. In "
        "those, the local y axis is the direction in which the solid is stiffest: with angles and tees, give the depth direction "
        "and check it with Real sections.",
    ),
    Comando(
        "Properties", "Rectangular section", "rectangular_section",
        (_nombre("beam"), C("Width b", defecto="0.2"), C("Depth h", defecto="0.4")),
        nota="Solid rectangle; the depth h follows the local y axis.",
    ),
    Comando(
        "Properties", "Circular section or tube", "circular_section",
        (_nombre("tube"), C("Diameter", defecto="0.1"), C("Inner diameter", defecto="0")),
        nota="Solid circle, or a tube if the inner diameter is not zero.",
    ),
    Comando(
        "Properties", "General section", "section",
        (_nombre("profile"), C("A", defecto="0.01", ayuda="Area."),
         C("Iy", defecto="1e-5", clave="Iy", ayuda="Second moment of area about local y."),
         C("Iz", defecto="1e-4", clave="Iz", ayuda="Second moment of area about local z."),
         C("J", defecto="1e-6", clave="J", ayuda="Torsion constant."),
         C("cy", clave="cy", opcional=True, ayuda="Distance to the extreme fiber along local y."),
         C("cz", clave="cz", opcional=True, ayuda="Distance to the extreme fiber along local z.")),
        nota="Section defined by its geometric properties.",
    ),
    Comando("Structure", "Node", "node", (C("x", defecto="0"), C("y", defecto="0"), C("z", defecto="0")), "n",
            nota="Adds a node; nodes are numbered from 1."),
    Comando(
        "Structure", "Beam", "beam",
        (*_NODOS,
         C("Depth direction", "vector", "0, 0, 1", "y_axis", opcional=True,
           ayuda="The depth h follows this direction. For columns use 1, 0, 0. In a plane model leave it empty."),
         C("Hinged at", "opcion", "None", "hinged", ("None", '"i"', '"j"', '"both"'),
           ayuda="Releases the bending moment at the start (i), the end (j) or both.")),
        nota="Beam or column: axial force, shear, bending and torsion.",
    ),
    Comando("Structure", "Truss member", "truss", _NODOS, nota="Member that only carries axial force."),
    Comando(
        "Supports and loads", "Support", "support",
        (C("Node", "expresion", "1"),
         C("Type", "opcion", '"fixed"', opciones=('"fixed"', '"pinned"', '"ux"', '"uy"', '"uz"', '"uy uz"'))),
        nota="Restrains degrees of freedom of a node.",
    ),
    Comando(
        "Supports and loads", "Nodal load", "load",
        (C("Node", "expresion", "2"), *(C(g, clave=g, opcional=True) for g in ("fx", "fy", "fz", "mx", "my", "mz"))),
        nota="Forces and moments in global axes.",
    ),
    Comando(
        "Supports and loads", "Distributed load", "distributed_load",
        (C("Element", "expresion", "1"), C("Force per unit length", "vector", "0, 0, -1000")),
        nota="Uniform load along a member, in global axes.",
    ),
    Comando("Solve", "Structural analysis", "solve", (), "result", "final",
            nota="Linear static solution: displacements, reactions and internal forces."),
]  # fmt: skip


def entre_comillas(v):
    return f'"{v}"' if v.isprintable() and not set("\"'\\") & set(v) else repr(v)


def escribir(comando, valores, modelo, variable=""):
    """La línea de script de un comando con el texto de cada campo."""
    partes = [f"{c.clave}={v}" if c.clave else v for c, v in argumentos(comando, valores) if not c.al_confirmar]
    orden = f"{modelo}.{comando.metodo}({', '.join(partes)})"
    return f"{variable} = {orden}" if variable else orden


def argumentos(comando, valores):
    """[(campo, valor como se escribe en el script)] de los campos que no están vacíos."""
    r = []
    for c, v in zip(comando.campos, valores):
        v = v.strip()
        if not v:
            if c.opcional:
                continue
            raise ModelError(f"missing: {c.etiqueta}")
        if c.tipo in ("texto", "file", "resultados", "nombre_material", "perfil"):
            v = entre_comillas(v)
        elif c.tipo == "vector" and cuantos(v) > 1:
            v = f"({v})"
        if cuantos(v) != 1 and not (c.tipo in ("bodies", "elementos") and cuantos(v)):
            raise ModelError(f"{c.etiqueta}: cannot interpret {v!r}")
        r.append((c, v))
    return r
