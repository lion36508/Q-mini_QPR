# SPDX-License-Identifier: Apache-2.0
"""Optional PyTorch training system for QZ1 models.

Dependency direction is one-way:
    qz1_training -> qz1
The model/runtime package never imports this training package.
"""

from .alu_traces import (
    VerifiedALUEvent,
    VerifiedCognitiveTrace,
    read_verified_cognitive_jsonl,
    verify_cognitive_trace_record,
)
from .checkpoints import export_model_weights
from .cognitive import (
    CognitiveTraceTrainMetrics,
    QZ1CognitiveTraceTrainer,
)
from .conversation_data import collate_conversations, iter_conversation_jsonl
from .conversation_training import (
    ConversationTrainerConfig,
    ConversationTrainStep,
    ConversationValidationMetrics,
    QZ1ConversationTrainer,
    evaluate_conversations,
    load_initial_checkpoint,
)
from .inference import load_trained_qz1_model
from .rejection_sampling import (
    RejectionCandidate,
    RejectionSamplingReport,
    bounded_verified_rejection_sample,
)
from .sleep_consolidation import (
    QZ1SleepConsolidator,
    SleepConsolidationReport,
)

__all__ = [
    "VerifiedALUEvent",
    "VerifiedCognitiveTrace",
    "read_verified_cognitive_jsonl",
    "verify_cognitive_trace_record",
    "CognitiveTraceTrainMetrics",
    "QZ1CognitiveTraceTrainer",
    "collate_conversations",
    "iter_conversation_jsonl",
    "ConversationTrainerConfig",
    "ConversationTrainStep",
    "ConversationValidationMetrics",
    "QZ1ConversationTrainer",
    "evaluate_conversations",
    "load_initial_checkpoint",
    "export_model_weights",
    "load_trained_qz1_model",
    "RejectionCandidate",
    "RejectionSamplingReport",
    "bounded_verified_rejection_sample",
    "QZ1SleepConsolidator",
    "SleepConsolidationReport",
]
