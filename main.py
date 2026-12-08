import multiprocessing
import sys
from pathlib import Path
from config import APP_VERSION

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from PySide6.QtWidgets import QApplication
from ui.main_window import VoiceCloneMainWindow


def main() -> None:
    multiprocessing.freeze_support()

    app = QApplication(sys.argv)
    app.setApplicationName(f"VoiceClone Studio {APP_VERSION}")
    window = VoiceCloneMainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()