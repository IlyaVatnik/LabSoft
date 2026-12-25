'''Saving / loading the input fields of a window (needs PyQt5; skipped without it).'''
import os
import sys

import pytest

QtWidgets = pytest.importorskip('PyQt5.QtWidgets')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import AppSettings  # noqa: E402

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def window():
    w = QtWidgets.QMainWindow()
    c = QtWidgets.QWidget(w)
    w.setCentralWidget(c)
    lay = QtWidgets.QVBoxLayout(c)
    for cls, name in ((QtWidgets.QSpinBox, 'openSpinBox'), (QtWidgets.QDoubleSpinBox, 'powerSpinBox'),
                      (QtWidgets.QCheckBox, 'manualConnectionBox'), (QtWidgets.QLineEdit, 'laserPortLineEdit'),
                      (QtWidgets.QLineEdit, 'fileEdit'), (QtWidgets.QRadioButton, 'radiusButton'),
                      (QtWidgets.QRadioButton, 'shotsButton')):
        x = cls(c)
        x.setObjectName(name)
        lay.addWidget(x)
    cb = QtWidgets.QComboBox(c)
    cb.setObjectName('comboBox_proccesing_type')
    cb.addItems(['shots', 'anneal'])
    lay.addWidget(cb)
    w.findChild(QtWidgets.QDoubleSpinBox, 'powerSpinBox').setMaximum(100)
    w.findChild(QtWidgets.QRadioButton, 'radiusButton').setChecked(True)
    return w


def test_roundtrip(tmp_path):
    a = window()
    a.findChild(QtWidgets.QSpinBox, 'openSpinBox').setValue(42)
    a.findChild(QtWidgets.QDoubleSpinBox, 'powerSpinBox').setValue(19.5)
    a.findChild(QtWidgets.QCheckBox, 'manualConnectionBox').setChecked(True)
    a.findChild(QtWidgets.QLineEdit, 'laserPortLineEdit').setText('COM6')
    a.findChild(QtWidgets.QRadioButton, 'shotsButton').setChecked(True)
    a.findChild(QtWidgets.QComboBox, 'comboBox_proccesing_type').setCurrentText('anneal')
    path = str(tmp_path / 's.json')
    n = AppSettings.save(a, path, extra={'filedir': 'x'})
    assert n == 7          # fileEdit excluded, no inner editors of spin/combo boxes
    b = window()
    n2, missing, extra = AppSettings.load(b, path)
    assert n2 == 7 and not missing and extra == {'filedir': 'x'}
    assert b.findChild(QtWidgets.QSpinBox, 'openSpinBox').value() == 42
    assert b.findChild(QtWidgets.QDoubleSpinBox, 'powerSpinBox').value() == 19.5
    assert b.findChild(QtWidgets.QCheckBox, 'manualConnectionBox').isChecked()
    assert b.findChild(QtWidgets.QLineEdit, 'laserPortLineEdit').text() == 'COM6'
    assert b.findChild(QtWidgets.QRadioButton, 'shotsButton').isChecked()
    assert b.findChild(QtWidgets.QComboBox, 'comboBox_proccesing_type').currentText() == 'anneal'
