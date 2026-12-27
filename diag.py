import sys
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QOpenGLContext, QOffscreenSurface, QSurfaceFormat
import pyvistaqt
app = QApplication([])
print(app.platformName(), flush=True)
if sys.argv[1] == "contexto":
    c = QOpenGLContext(); c.setFormat(QSurfaceFormat.defaultFormat()); print("create", c.create())
    f = c.format(); print(f.majorVersion(), f.minorVersion(), f.profile(), f.renderableType())
    s = QOffscreenSurface(); s.setFormat(c.format()); s.create(); print("current", c.makeCurrent(s))
    g = c.functions(); print([g.glGetString(x) for x in (0x1F00, 0x1F01, 0x1F02)], flush=True)
else:
    w = pyvistaqt.QtInteractor(auto_update=False); w.resize(400, 300); w.show()
    for _ in range(20): app.processEvents()
    import pyvista as pv
    w.add_mesh(pv.Sphere()); w.render(); app.processEvents(); w.screenshot("x.png"); print("vista bien", flush=True)
    import os; os._exit(0)
