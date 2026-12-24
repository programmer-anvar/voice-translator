import html
import os
import queue
import signal
import sys
from collections import deque
from pathlib import Path

import pyaudiowpatch as pa
from dotenv import load_dotenv
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from audio_engine import AudioTranslatorEngine, LANGUAGE_CODES


PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env")

HISTORY_SIZE = 50


class TranslatorWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.output_queue = queue.Queue()
        self.status_queue = queue.Queue()
        self.running = False
        self.history = deque(maxlen=HISTORY_SIZE)
        self.settings = {
            "source_language": os.getenv("SOURCE_LANGUAGE", "English"),
            "target_language": os.getenv("TARGET_LANGUAGE", "O'zbekcha"),
            "model_size": os.getenv("WHISPER_MODEL", "small"),
            "device": os.getenv("WHISPER_DEVICE", "cpu"),
            "compute_type": os.getenv("WHISPER_COMPUTE_TYPE", "int8"),
            "loopback_index": None,
        }

        self.setWindowTitle("Jonli tarjimon")
        self.setWindowFlags(
            Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.FramelessWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.resize(760, 280)
        self.setWindowOpacity(0.94)

        root = QWidget()
        root.setObjectName("root")
        root.setStyleSheet(
            """
            #root {
                background-color: rgba(20, 24, 33, 238);
                border: 1px solid rgba(255, 255, 255, 45);
                border-radius: 14px;
            }
            QLabel, QComboBox {
                color: #eef3ff;
                background: transparent;
                font-size: 14px;
            }
            QComboBox {
                border: 1px solid rgba(255,255,255,55);
                border-radius: 7px;
                padding: 5px 8px;
                background-color: rgba(255,255,255,12);
            }
            QComboBox QAbstractItemView {
                color: #111827;
                background: white;
                selection-background-color: #2563eb;
            }
            QTextEdit {
                color: #ffffff;
                background: rgba(255,255,255,10);
                border: none;
                border-radius: 8px;
                padding: 10px;
                font-size: 17px;
            }
            QPushButton {
                color: white;
                background: #2563eb;
                border: none;
                border-radius: 8px;
                padding: 7px 14px;
                font-weight: 600;
            }
            QPushButton:disabled { background: #4b5563; }
            """
        )

        header_row = QHBoxLayout()
        title_label = QLabel("Jonli tarjimon")
        title_label.setStyleSheet("font-size: 15px; font-weight: 600;")
        header_row.addWidget(title_label)
        header_row.addStretch(1)

        self.close_button = QPushButton("Yopish")
        self.close_button.setFixedWidth(76)
        self.close_button.setStyleSheet(
            "QPushButton { background: #4b5563; }"
            "QPushButton:hover { background: #dc2626; }"
        )
        self.close_button.clicked.connect(self.close)
        header_row.addWidget(self.close_button)
        self.exit_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self.exit_shortcut.setContext(Qt.ShortcutContext.ApplicationShortcut)
        self.exit_shortcut.activated.connect(self.close)

        source_row = QHBoxLayout()
        source_row.addWidget(QLabel("Manba"))
        self.source_combo = QComboBox()
        self.source_combo.addItems(LANGUAGE_CODES.keys())
        self.source_combo.setCurrentText(self.settings["source_language"])
        self.source_combo.setFixedWidth(105)
        source_row.addWidget(self.source_combo)

        source_row.addWidget(QLabel("Tarjima"))
        self.target_combo = QComboBox()
        self.target_combo.addItems(LANGUAGE_CODES.keys())
        self.target_combo.setCurrentText(self.settings["target_language"])
        self.target_combo.setFixedWidth(105)
        source_row.addWidget(self.target_combo)

        source_row.addWidget(QLabel("Ovoz"))
        self.loopback_combo = QComboBox()
        self.loopback_combo.setFixedWidth(250)
        self._load_loopback_devices()
        source_row.addWidget(self.loopback_combo, 1)

        self.start_button = QPushButton("Boshlash")
        self.start_button.clicked.connect(self.toggle_engine)
        source_row.addWidget(self.start_button)

        self.subtitle = QTextEdit()
        self.subtitle.setReadOnly(True)
        self.subtitle.setPlaceholderText("Bu yerda tarjima paydo bo‘ladi...")

        self.status_label = QLabel("Tayyor")
        self.latency_label = QLabel("Kechikish: -- s")
        footer = QHBoxLayout()
        footer.addWidget(self.status_label, 1)
        footer.addWidget(self.latency_label)

        layout = QVBoxLayout(root)
        layout.addLayout(header_row)
        layout.addLayout(source_row)
        layout.addWidget(self.subtitle, 1)
        layout.addLayout(footer)
        layout.setContentsMargins(12, 12, 12, 12)
        self.setCentralWidget(root)

        self.source_combo.currentTextChanged.connect(self._update_settings)
        self.target_combo.currentTextChanged.connect(self._update_settings)
        self.loopback_combo.currentIndexChanged.connect(self._update_settings)

        self.engine = AudioTranslatorEngine(
            self.output_queue,
            self.status_queue,
            self.settings,
        )

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll_queues)
        self.timer.start(50)

    def _load_loopback_devices(self):
        self.loopback_combo.clear()
        audio = pa.PyAudio()
        try:
            found = False
            for index in range(audio.get_device_count()):
                device = audio.get_device_info_by_index(index)
                if device.get("isLoopbackDevice"):
                    self.loopback_combo.addItem(device["name"], index)
                    found = True
            if not found:
                self.loopback_combo.addItem("Loopback topilmadi", None)
        finally:
            audio.terminate()

    def _update_settings(self):
        self.settings["source_language"] = self.source_combo.currentText()
        self.settings["target_language"] = self.target_combo.currentText()
        index = self.loopback_combo.currentData()
        self.settings["loopback_index"] = index
        self.engine.set_settings(self.settings)

    def toggle_engine(self):
        if self.running:
            self.running = False
            self.start_button.setText("Boshlash")
            self.engine.stop()
        else:
            self._update_settings()
            self.running = True
            self.start_button.setText("To‘xtatish")
            self.engine.start()

    def _render_history(self):
        scrollbar = self.subtitle.verticalScrollBar()
        position = scrollbar.value()
        # Foydalanuvchi yuqoriga o'qiyotgan bo'lsa, uni pastga tortmaymiz.
        at_bottom = position >= scrollbar.maximum() - 10
        blocks = []
        for translated, original in self.history:
            block = f'<p style="margin:0 0 8px 0">{html.escape(translated)}'
            if original != translated:
                block += (
                    '<br><span style="color:#9ca3af; font-size:13px">'
                    f"{html.escape(original)}</span>"
                )
            blocks.append(block + "</p>")
        self.subtitle.setHtml("".join(blocks))
        scrollbar.setValue(scrollbar.maximum() if at_bottom else position)

    def _poll_queues(self):
        try:
            while True:
                item = self.output_queue.get_nowait()
                self.history.append((item["translated"], item["original"]))
                self._render_history()
                self.latency_label.setText(
                    f"Kechikish: {item['latency']:.2f} s"
                )
        except queue.Empty:
            pass

        try:
            while True:
                status = self.status_queue.get_nowait()
                if status["kind"] == "finished":
                    self.running = False
                    self.start_button.setText("Boshlash")
                    continue
                self.status_label.setText(status["message"])
                if status["kind"] == "error":
                    self.status_label.setStyleSheet("color: #ffb4b4")
                elif status["kind"] == "idle":
                    self.status_label.setStyleSheet("color: #d1d5db")
                else:
                    self.status_label.setStyleSheet("color: #cfe0ff")
        except queue.Empty:
            pass

    def closeEvent(self, event):
        if self.running:
            self.engine.stop()
        event.accept()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.close()
            return
        super().keyPressEvent(event)


def main():
    app = QApplication(sys.argv)
    window = TranslatorWindow()
    signal.signal(signal.SIGINT, lambda *_: window.close())
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
