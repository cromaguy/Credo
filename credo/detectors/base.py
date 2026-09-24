"""Abstract Base Class for all Credo Forensic Detectors."""

from abc import ABC, abstractmethod
from typing import Any

from credo.schemas import IngestionResult, PreprocessedFeatures


class BaseDetector(ABC):
    """Base forensic detector interface."""

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}

    @abstractmethod
    def analyze(self, ingestion: IngestionResult, features: PreprocessedFeatures) -> Any:
        """Executes forensic analysis and returns a typed detector result."""
