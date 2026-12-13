"""Task pipelines: thin orchestration between data, models, training and evaluation.

The CLI only parses arguments and calls these functions (ADR-0021).
"""

from . import captioning, colorization

__all__ = ["captioning", "colorization"]
