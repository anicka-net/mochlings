"""Frozen-ancestor sensorimotor grounding package for Project Mochi."""

from mochi.grounding.baselines import SimpleMLPController
from mochi.grounding.closed_loop import ClosedLoopEvaluator
from mochi.grounding.dataset import (
    GroundingSample,
    ProceduralDatasetGenerator,
    compute_dataset_statistics,
)
from mochi.grounding.evaluation import GroundingEvaluator
from mochi.grounding.teacher import InformationLimitedTeacher
from mochi.grounding.trainer import SensorimotorTrainer

__all__ = [
    "InformationLimitedTeacher",
    "GroundingSample",
    "ProceduralDatasetGenerator",
    "compute_dataset_statistics",
    "SimpleMLPController",
    "SensorimotorTrainer",
    "GroundingEvaluator",
    "ClosedLoopEvaluator",
]
