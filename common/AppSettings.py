'''Save / load the values of all input fields of a main window to a JSON file.

The fields are found by type (spin boxes, check boxes, radio buttons, combo
boxes, line edits) and stored by their objectName, so new fields in the .ui
are picked up without changes here. Fields with no name, and those listed in
EXCLUDE, are skipped. Setting a value fires the field's usual signal, so the
program reacts as if the user had typed it.
'''
import json
import os
import time

from PyQt5 import QtWidgets

DEFAULT_FILE = 'ImpulseMaker_settings.json'

# display-only fields and things that are not settings
EXCLUDE = {
    'fileEdit',          # name of the last .ims file, shown only
}

_TYPES = (QtWidgets.QSpinBox, QtWidgets.QDoubleSpinBox, QtWidgets.QCheckBox,
          QtWidgets.QRadioButton, QtWidgets.QComboBox, QtWidgets.QLineEdit)


def _fields(window):
    out = {}
    for w in window.findChildren(QtWidgets.QWidget):
        name = w.objectName()
        if not name or name in EXCLUDE or name.startswith('qt_') or not isinstance(w, _TYPES):
            continue
        if isinstance(w, QtWidgets.QLineEdit) and isinstance(w.parent(), (QtWidgets.QAbstractSpinBox,
                                                                          QtWidgets.QComboBox)):
            continue     # the editor inside a spin box / combo box
        out[name] = w
    return out


def _get(w):
    if isinstance(w, (QtWidgets.QSpinBox, QtWidgets.QDoubleSpinBox)):
        return w.value()
    if isinstance(w, (QtWidgets.QCheckBox, QtWidgets.QRadioButton)):
        return w.isChecked()
    if isinstance(w, QtWidgets.QComboBox):
        return w.currentText()
    return w.text()


def _set(w, v):
    if isinstance(w, QtWidgets.QSpinBox):
        w.setValue(int(v))
    elif isinstance(w, QtWidgets.QDoubleSpinBox):
        w.setValue(float(v))
    elif isinstance(w, (QtWidgets.QCheckBox, QtWidgets.QRadioButton)):
        if bool(v):          # a radio button is switched off by its partner
            w.setChecked(True)
        elif isinstance(w, QtWidgets.QCheckBox):
            w.setChecked(False)
    elif isinstance(w, QtWidgets.QComboBox):
        i = w.findText(str(v))
        if i >= 0:
            w.setCurrentIndex(i)
    else:
        w.setText(str(v))


def collect(window, extra=None):
    data = {'saved': time.strftime('%Y-%m-%d %H:%M:%S'),
            'fields': {name: _get(w) for name, w in sorted(_fields(window).items())}}
    if extra:
        data['extra'] = extra
    return data


def save(window, path=DEFAULT_FILE, extra=None):
    data = collect(window, extra)
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)
    return len(data['fields'])


def load(window, path=DEFAULT_FILE):
    '''Apply the file to the window. Returns (n applied, names missing in the
    window, extra dict). Values that do not fit a field are skipped.'''
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    fields = _fields(window)
    applied, missing = 0, []
    values = data.get('fields', {})
    # radio buttons last: the checked one must win
    order = sorted(values, key=lambda n: isinstance(fields.get(n), QtWidgets.QRadioButton))
    for name in order:
        w = fields.get(name)
        if w is None:
            missing.append(name)
            continue
        try:
            _set(w, values[name])
            applied += 1
        except (TypeError, ValueError):
            missing.append(name)
    return applied, missing, data.get('extra', {})
