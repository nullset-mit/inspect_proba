"""The native method: models that answer typed questions themselves, such as Jev.

asking.py hands the questions over, reading.py takes the answers back, and
processing.py runs the call and provides the solver. The provider side is in
providers/ (Jev: typesafe_api.py).
"""

from inspect_proba.methods.native.processing import ask_native, native

__all__ = ["ask_native", "native"]
