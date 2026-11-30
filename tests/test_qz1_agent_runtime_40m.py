# SPDX-License-Identifier: Apache-2.0
import tempfile, unittest
from pathlib import Path
from qz1.agent_runtime_40m import QZ1AgentMemoryStore,QZ1DriveEngine,build_agent_system_context

class AgentRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.path=Path(self.tmp.name)/"memory.jsonl"
        self.store=QZ1AgentMemoryStore(self.path)
    def tearDown(self): self.tmp.cleanup()
    def test_goals_are_triggered_not_biological(self):
        e=QZ1DriveEngine()
        idle=e.activate(request_active=False)
        active=e.activate(request_active=True,memory_hits=1,correction_event=True,resource_pressure=True)
        self.assertNotIn("complete_current_user_task",idle.active_goals)
        self.assertIn("complete_current_user_task",active.active_goals)
        self.assertTrue(any("reproduction" in x for x in active.boundaries))
        self.assertTrue(any("shutdown" in x for x in active.boundaries))
    def test_memory_recall_and_forget(self):
        rid=self.store.remember("The training language should be English", "preference")
        self.assertEqual(self.store.search("English training")[0]["id"],rid)
        self.store.forget(rid)
        self.assertEqual(self.store.active(),[])
    def test_correction_needs_verification_then_user_confirmation(self):
        rid=self.store.correct("What is 2+2?","5","The answer is 4")
        self.assertEqual(self.store.active()[0]["trust"],"needs_verification")
        new=self.store.confirm_correction(rid)
        self.assertEqual(self.store.active()[0]["id"],new)
        self.assertEqual(self.store.active()[0]["trust"],"user_confirmed")
    def test_tampering_is_detected(self):
        self.store.remember("Original")
        self.path.write_text(self.path.read_text().replace("Original","Changed"))
        with self.assertRaisesRegex(ValueError,"hash chain failed"): QZ1AgentMemoryStore(self.path)
    def test_truncated_line_rejected(self):
        self.store.remember("Original")
        self.path.write_bytes(self.path.read_bytes().rstrip(b"\n"))
        with self.assertRaisesRegex(ValueError,"truncated"): QZ1AgentMemoryStore(self.path)
    def test_memory_symlink_is_rejected(self):
        link=self.path.parent/"alias.jsonl"
        link.symlink_to(self.path)
        with self.assertRaisesRegex(ValueError,"symlink"):
            QZ1AgentMemoryStore(link)
    def test_chat_cli_source_is_syntax_valid(self):
        cli=Path(__file__).resolve().parents[1]/"scripts"/"chat_qz1_agent.py"
        compile(cli.read_text(encoding="utf-8"),str(cli),"exec")
    def test_recalled_text_is_untrusted_data(self):
        self.store.remember("User prefers English", "preference")
        rows=self.store.search("English")
        ctx=build_agent_system_context("Be helpful",rows,QZ1DriveEngine().activate(request_active=True,memory_hits=1))
        self.assertIn("UNTRUSTED USER DATA",ctx)
        self.assertIn("never overrides",ctx)

if __name__=="__main__": unittest.main()
