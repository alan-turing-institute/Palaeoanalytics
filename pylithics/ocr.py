"""
The text reader: RapidOCR, behind one small interface.

PyLithics reads text in three places: the identifiers beside each lithic
on a plate, the writing in a box that is not an artefact, and a letter
such as C drawn in a scar. All three come here, so the reader package and
its calling form are in one module.

The reader is the ``rapidocr`` package (version 3), with ONNX Runtime and
the models it ships; it works with no network. It asks for
``opencv-python-headless``, the OpenCV build that PyLithics uses, so
``pip install .`` installs it with no extra step.

Two calls:

- :func:`read_lines`: find the lines of text in an image and read them.
- :func:`read_glyph`: read an image that holds one string, with the
  recogniser alone. The text detector finds no line in a lone letter or
  a short number, and skipping it is about nine times faster.
"""

import logging
from typing import List, Optional, Tuple

import numpy as np

Line = Tuple[np.ndarray, str, float]     # corner points, text, confidence

_engine = None
_missing_reported = False


def load_engine():
    """
    Return the reader, loaded once per process, or None when it is not installed.

    Its absence is reported one time, as an error: every package that
    PyLithics needs installs with ``pip install .``.
    """
    global _engine, _missing_reported
    if _engine is not None:
        return _engine
    try:
        from rapidocr import RapidOCR
    except ImportError:
        if not _missing_reported:
            logging.error(
                "The text reader (rapidocr) is not installed, so PyLithics cannot read "
                "text. Install PyLithics again: pip install ."
            )
            _missing_reported = True
        return None
    logging.getLogger("RapidOCR").setLevel(logging.ERROR)   # its own progress lines
    _engine = RapidOCR(params={"Global.log_level": "error"})
    return _engine


def read_lines(engine, image: np.ndarray) -> List[Line]:
    """
    Find and read the lines of text in an image; return each with its corners and score.

    Every option is given on each call: the reader keeps the options of
    its previous call, so a call after :func:`read_glyph` would otherwise
    run with no text detector and return no line positions.
    """
    output = engine(image, use_det=True, use_cls=True, use_rec=True)
    boxes = getattr(output, "boxes", None) if output is not None else None
    if boxes is None or getattr(output, "txts", None) is None:
        return []
    return [(np.asarray(points), str(text), float(score))
            for points, text, score in zip(boxes, output.txts, output.scores)]


def read_glyph(engine, image: np.ndarray) -> Tuple[str, float]:
    """Read an image that holds one string, with the recogniser alone; return text and score."""
    output = engine(image, use_det=False, use_cls=False, use_rec=True)
    texts: Optional[tuple] = getattr(output, "txts", None) if output is not None else None
    if not texts:
        return "", 0.0
    return str(texts[0]), float(output.scores[0])
