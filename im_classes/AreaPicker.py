'''Selecting a rectangle with the mouse on a QLabel that shows a camera frame.'''
from PyQt5 import QtCore, QtWidgets


class AreaPicker(QtCore.QObject):
    '''start(callback) -> the next rectangle drawn on any of the added labels
    is given to callback((x0, y0, x1, y1)) in pixels of the frame. The label
    must show the whole frame, scaled with the aspect ratio kept and centred.
    '''

    def __init__(self, frame_shape, parent=None):
        super().__init__(parent)
        self.frame_shape = frame_shape      # callable: (h, w) of the shown frame or None
        self.labels = []
        self._callback = None
        self._start = None
        self._band = None

    def add(self, label):
        self.labels.append(label)
        label.installEventFilter(self)

    @property
    def active(self):
        return self._callback is not None

    def start(self, callback):
        self._callback = callback
        for lab in self.labels:
            lab.setCursor(QtCore.Qt.CrossCursor)

    def cancel(self):
        self._callback = None
        self._start = None
        if self._band is not None:
            self._band.hide()
            self._band.deleteLater()
            self._band = None
        for lab in self.labels:
            lab.unsetCursor()

    @staticmethod
    def _picture(label):
        '''Rectangle of the label taken by the picture.'''
        size = label.pixmap().size()
        r = label.contentsRect()
        return QtCore.QRect(r.x() + (r.width() - size.width()) // 2,
                            r.y() + (r.height() - size.height()) // 2, size.width(), size.height())

    def _to_frame(self, label, rect):
        pic, (h, w) = self._picture(label), self.frame_shape()
        kx, ky = w / pic.width(), h / pic.height()
        return ((rect.left() - pic.x()) * kx, (rect.top() - pic.y()) * ky,
                (rect.left() + rect.width() - pic.x()) * kx, (rect.top() + rect.height() - pic.y()) * ky)

    def eventFilter(self, label, event):
        if self._callback is None or label.pixmap() is None or label.pixmap().isNull() \
                or self.frame_shape() is None:
            return False
        kind = event.type()
        if kind == QtCore.QEvent.MouseButtonPress and event.button() == QtCore.Qt.LeftButton:
            self._start = event.pos()
            self._band = QtWidgets.QRubberBand(QtWidgets.QRubberBand.Rectangle, label)
            self._band.setGeometry(QtCore.QRect(self._start, QtCore.QSize()))
            self._band.show()
            return True
        if self._start is None:
            return False
        rect = QtCore.QRect(self._start, event.pos()).normalized() & self._picture(label) \
            if kind in (QtCore.QEvent.MouseMove, QtCore.QEvent.MouseButtonRelease) else None
        if kind == QtCore.QEvent.MouseMove:
            self._band.setGeometry(rect)
            return True
        if kind == QtCore.QEvent.MouseButtonRelease and event.button() == QtCore.Qt.LeftButton:
            callback, area = self._callback, self._to_frame(label, rect)
            self.cancel()
            callback(area)
            return True
        return False
