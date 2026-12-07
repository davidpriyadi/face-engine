"""dlib backend for the shared Face API.

HTTP, services and value objects live in ``core``. This package owns dlib
HOG/CNN detection, the 68-point shape predictor, the 128-dim descriptor model
and its ``DlibSettings``. It never imports the insightface backend.
"""

__version__ = "0.1.0"
