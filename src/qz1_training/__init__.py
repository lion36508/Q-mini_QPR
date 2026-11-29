# SPDX-License-Identifier: Apache-2.0
"""Optional PyTorch training system for QZ1 models.

Dependency direction is one-way:
    qz1_training -> qz1
The model/runtime package never imports this training package.
"""

from .conversation_data import collate_conversations, iter_conversation_jsonl
from .checkpoints import export_model_weights
from .inference import load_trained_qz1_model
from .conversation_training import (
    ConversationTrainerConfig,
    ConversationTrainStep,
    ConversationValidationMetrics,
    QZ1ConversationTrainer,
    evaluate_conversations,
    load_initial_checkpoint,
)

__all__ = [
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
]
