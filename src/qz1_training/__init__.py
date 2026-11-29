# SPDX-License-Identifier: Apache-2.0
"""Optional PyTorch training system for QZ1 models.

Imports are lazy so pure-Python data verification and rejection sampling remain
usable without installing PyTorch. Dependency direction is one-way:
qz1_training -> qz1; the model/runtime package never imports this package.
"""

from importlib import import_module


_EXPORTS = {
    "VerifiedALUEvent": ("alu_traces", "VerifiedALUEvent"),
    "VerifiedCognitiveTrace": ("alu_traces", "VerifiedCognitiveTrace"),
    "read_verified_cognitive_jsonl": ("alu_traces", "read_verified_cognitive_jsonl"),
    "verify_cognitive_trace_record": ("alu_traces", "verify_cognitive_trace_record"),
    "CognitiveTraceTrainMetrics": ("cognitive", "CognitiveTraceTrainMetrics"),
    "QZ1CognitiveTraceTrainer": ("cognitive", "QZ1CognitiveTraceTrainer"),
    "collate_conversations": ("conversation_data", "collate_conversations"),
    "iter_conversation_jsonl": ("conversation_data", "iter_conversation_jsonl"),
    "ConversationTrainerConfig": ("conversation_training", "ConversationTrainerConfig"),
    "ConversationTrainStep": ("conversation_training", "ConversationTrainStep"),
    "ConversationValidationMetrics": ("conversation_training", "ConversationValidationMetrics"),
    "QZ1ConversationTrainer": ("conversation_training", "QZ1ConversationTrainer"),
    "evaluate_conversations": ("conversation_training", "evaluate_conversations"),
    "load_initial_checkpoint": ("conversation_training", "load_initial_checkpoint"),
    "export_model_weights": ("checkpoints", "export_model_weights"),
    "load_trained_qz1_model": ("inference", "load_trained_qz1_model"),
    "RejectionCandidate": ("rejection_sampling", "RejectionCandidate"),
    "RejectionSamplingReport": ("rejection_sampling", "RejectionSamplingReport"),
    "bounded_verified_rejection_sample": ("rejection_sampling", "bounded_verified_rejection_sample"),
    "QZ1SleepConsolidator": ("sleep_consolidation", "QZ1SleepConsolidator"),
    "SleepConsolidationReport": ("sleep_consolidation", "SleepConsolidationReport"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    try:
        module_name, attribute_name = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    module = import_module(f".{module_name}", __name__)
    value = getattr(module, attribute_name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
