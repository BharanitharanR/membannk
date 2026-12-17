import os, sys, tempfile, types
os.environ["MEMBANNK_DATA_DIR"] = tempfile.mkdtemp(prefix="membannk-test-")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
# Stub PySide6 so app imports headlessly (no Qt in CI)
for name in ["PySide6", "PySide6.QtCore", "PySide6.QtWidgets"]:
    sys.modules.setdefault(name, types.ModuleType(name))
sys.modules["PySide6.QtCore"].QThread = object
sys.modules["PySide6.QtCore"].Signal = lambda *a, **k: None
for w in ["QApplication","QMainWindow","QWidget","QVBoxLayout","QHBoxLayout",
          "QTextBrowser","QLineEdit","QPushButton","QFileDialog","QLabel"]:
    setattr(sys.modules["PySide6.QtWidgets"], w, object)
