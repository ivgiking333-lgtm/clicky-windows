"""A small always-visible dot that shows the tutor is ON.

It sits in the top-right corner of the primary screen while the tutor can hear
and see, and disappears the moment it is switched off. Clicks pass through it,
and it is excluded from screen capture so Claude never sees it.
"""
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QPainter, QFont
from PyQt6.QtWidgets import QApplication, QWidget


class TutorIndicator(QWidget):
    WIDTH, HEIGHT = 92, 26

    def __init__(self):
        super().__init__(None, Qt.WindowType.FramelessWindowHint
                         | Qt.WindowType.WindowStaysOnTopHint
                         | Qt.WindowType.Tool
                         | Qt.WindowType.WindowTransparentForInput)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setFixedSize(self.WIDTH, self.HEIGHT)

    def place(self):
        screen = QApplication.primaryScreen().availableGeometry()
        self.move(screen.right() - self.WIDTH - 12, screen.top() + 12)

    def set_on(self, on: bool):
        if on:
            self.place()
            self.show()
            self.raise_()
        else:
            self.hide()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(20, 20, 26, 200))
        p.drawRoundedRect(0, 0, self.WIDTH, self.HEIGHT, 13, 13)
        p.setBrush(QColor(60, 210, 110))
        p.drawEllipse(9, 8, 10, 10)
        p.setPen(QColor(230, 230, 236))
        font = QFont()
        font.setPointSize(9)
        font.setBold(True)
        p.setFont(font)
        p.drawText(26, 0, self.WIDTH - 30, self.HEIGHT,
                   Qt.AlignmentFlag.AlignVCenter, "TUTOR ON")
        p.end()
