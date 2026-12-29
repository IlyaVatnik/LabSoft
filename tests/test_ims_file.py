'''.ims file: the anneal settings are saved and loaded with the shot table.'''
from pathlib import Path

import pytest

from test_laser_stage_view import ImpulseMaker, window  # noqa: F401 (fixture)

from PyQt5.QtWidgets import QFileDialog, QTableWidgetItem  # noqa: E402

SAVES = Path(__file__).resolve().parent.parent / 'saves'


def anneal(w):
    return (w.annealPowerBox.value(), w.annealSpeedBox.value(), w.annealStartPos.value(),
            w.annealStopPos.value(), w.Anneal_number.value())


def set_anneal(w, power, speed, start, stop, n):
    w.annealPowerBox.setValue(power)
    w.annealSpeedBox.setValue(speed)
    w.annealStartPos.setValue(start)
    w.annealStopPos.setValue(stop)
    w.Anneal_number.setValue(n)


def use_file(monkeypatch, path):
    for name in ('getOpenFileName', 'getSaveFileName'):
        monkeypatch.setattr(QFileDialog, name, lambda *a, **k: (str(path), ''))


def test_round_trip(window, monkeypatch, tmp_path):  # noqa: F811
    w = window
    use_file(monkeypatch, tmp_path / 'a.ims')
    w.tableWidget.setRowCount(2)
    for i, (x, n) in enumerate((('60.5', '3'), ('60.6', '7'))):
        w.tableWidget.setItem(i, 0, QTableWidgetItem(x))
        w.tableWidget.setItem(i, 1, QTableWidgetItem(n))
    w.codeBowser.setPlainText('f = 1\nf = f + x')
    set_anneal(w, 19.5, 0.35, 71.3, 74.8, 4)
    w.saveConfig()

    set_anneal(w, 1, 1, 20, 30, 1)
    w.tableWidget.setRowCount(0)
    w.codeBowser.setPlainText('')
    w.fileClicked()
    assert anneal(w) == (19.5, 0.35, 71.3, 74.8, 4)
    assert [w.tableWidget.item(1, c).text() for c in (0, 1)] == ['60.6', '7']
    assert w.codeBowser.toPlainText() == 'f = 1\nf = f + x'
    assert 'старый формат' not in w.LogField.toPlainText()


def test_old_file(window, monkeypatch):  # noqa: F811
    w = window
    use_file(monkeypatch, SAVES / 'test.ims')
    set_anneal(w, 19.5, 0.35, 71.3, 74.8, 4)
    w.fileClicked()
    assert anneal(w) == (0, 5, 71.3, 74.8, 4)       # only the power and the velocity are in the file
    log = w.LogField.toPlainText()
    assert 'Successfully loaded' in log and 'старый формат' in log
