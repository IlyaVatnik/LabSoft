"""Compatibility shim for Python 3.13+, where the stdlib ``xdrlib`` was removed.

``instrumentkit`` pulls in the ``vxi11`` package, which still does
``import xdrlib``. Re-export the same API from the ``xdrlib3`` backport so that
the SC10 serial shutter can be imported on Python 3.13.
"""

from xdrlib3 import *  # noqa: F401,F403
from xdrlib3 import Packer, Unpacker, Error, ConversionError  # noqa: F401
