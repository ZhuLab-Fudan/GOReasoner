"""GOReasoner core package."""

from .prompt_template import PromptTemplate
from .propagation import GOPropagator
from .data_processor import ProteinDataProcessor

__all__ = [
    "PromptTemplate",
    "GOPropagator",
    "ProteinDataProcessor",
]
