# SPDX-License-Identifier: Apache-2.0
"""Syntax checks for every advanced QZ1 training and migration entry point."""
from __future__ import annotations

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = (
    "prepare_qz1_english_pretraining.py",
    "train_qz1_advanced_language.py",
    "run_qz1_advanced_language_pipeline.py",
    "train_qz1_advanced_cognitive_traces.py",
    "train_qz1_advanced_gridworld.py",
    "consolidate_qz1_advanced_replay.py",
    "chat_qz1_agent.py",
    "upgrade_qz1_40m_advanced_package.py",
    "promote_qz1_advanced_checkpoint.py",
)


class QZ1AdvancedScriptSyntaxTests(unittest.TestCase):
    def test_all_advanced_scripts_compile(self):
        for relative in SCRIPTS:
            path = ROOT / "scripts" / relative
            source = path.read_text(encoding="utf-8")
            compile(source, str(path), "exec")

    def test_legacy_stage1_not_used_by_advanced_training_docs(self):
        documentation = (ROOT / "docs" / "QZ1_ADVANCED_BRAIN_UPGRADE.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("train_qz1_advanced_language.py", documentation)
        self.assertIn("promote_qz1_advanced_checkpoint.py", documentation)
        self.assertIn("run_qz1_advanced_language_pipeline.py", documentation)
        self.assertIn("run_qz1_advanced_language_pipeline.py", documentation)
        self.assertIn("initialized, not trained", documentation)

    def test_all_held_out_validation_uses_a_cpu_evaluator_copy(self):
        for name in (
            "train_qz1_advanced_language.py",
            "train_qz1_advanced_cognitive_traces.py",
            "train_qz1_advanced_gridworld.py",
            "consolidate_qz1_advanced_replay.py",
        ):
            source = (ROOT / "scripts" / name).read_text(encoding="utf-8")
            self.assertIn("_sync_cpu_evaluator", source, name)
            self.assertIn('device=torch.device("cpu")', source, name)

    def test_advanced_neural_update_scripts_support_cpu_and_cuda(self):
        for name in (
            "train_qz1_advanced_language.py",
            "run_qz1_advanced_language_pipeline.py",
            "train_qz1_advanced_cognitive_traces.py",
            "train_qz1_advanced_gridworld.py",
            "consolidate_qz1_advanced_replay.py",
        ):
            source = (ROOT / "scripts" / name).read_text(encoding="utf-8")
            self.assertIn('choices=("auto", "cuda", "cpu")', source, name)
            self.assertIn("cpu", source, name)
            self.assertIn("torch_xla", source, name)




if __name__ == "__main__":
    unittest.main()
