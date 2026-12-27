"""Detection with an optional appearance embedding and pose of each detection, the models running concurrently."""

from .configuration import JointDetectionConfig
from .detector import JointDetector
from .execution import ExecutionMode, ExecutionSettings, PipelinedParameters, SequentialParameters
from .extra import Extra
from .outputs import JointOutputs
from .results import AlignedRows, JointDetectionBatch, JointDetectionResult, JointDetectionTensors
from .settings import EmbeddingSettings, PoseBackend, PoseSettings, SourceSettings

__all__ = [
    "AlignedRows",
    "EmbeddingSettings",
    "ExecutionMode",
    "ExecutionSettings",
    "Extra",
    "JointDetectionBatch",
    "JointDetectionConfig",
    "JointDetectionResult",
    "JointDetectionTensors",
    "JointDetector",
    "JointOutputs",
    "PipelinedParameters",
    "PoseBackend",
    "PoseSettings",
    "SequentialParameters",
    "SourceSettings",
]
