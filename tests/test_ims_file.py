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


@pytest.mark.parametrize('mode', ['Point by point', 'Slice by slice'])
def test_correction_tab_reads_current_file(window, monkeypatch, tmp_path, mode):  # noqa: F811
    w = window
    use_file(monkeypatch, tmp_path / 'a.ims')
    w.comboBox_proccesing_type.setCurrentText(mode)
    shots = [(60 + 0.1 * i, 5 + i % 3) for i in range(10)]
    w.tableWidget.setRowCount(len(shots))
    for i, (x, n) in enumerate(shots):
        w.tableWidget.setItem(i, 0, QTableWidgetItem('%.1f' % x))
        w.tableWidget.setItem(i, 1, QTableWidgetItem(str(n)))
    w.saveConfig()
    w.corLoadIMS()
    assert w.loadShotsFromIms(w.inputIMSEdit.text()) == pytest.approx(shots_array(shots))

    # and the whole correction with an ERV scan (x in slider steps, 2.5 um)
    erv = tmp_path / 'erv.txt'
    erv.write_text('\n'.join('%d %f' % (x, 1549.9 + 0.2 * (100 <= x <= 460)) for x in range(0, 600, 4)))
    use_file(monkeypatch, erv)
    w.corLoadERV()
    w.x0Box.setValue(100)
    result = w.corrRecalc()
    assert result is not None and len(result[1]) == len(shots)
    # nothing but the save message: every error of the tab goes to the log
    assert w.LogField.toPlainText().count('>') == 1, w.LogField.toPlainText()


def shots_array(shots):
    import numpy as np
    return np.array(shots, dtype=float)


def test_correction_tab_reads_old_file(window):  # noqa: F811
    shots = window.loadShotsFromIms(str(SAVES / '1.ims'))
    assert len(shots) == 6 and list(shots[0]) == [30, 2]
