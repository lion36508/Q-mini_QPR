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
        verified=e.activate(request_active=True,uncertainty_event=True)
        self.assertNotIn("complete_current_user_task",idle.active_goals)
        self.assertIn("complete_current_user_task",active.active_goals)
        self.assertIn("perform_pre_response_self_check",idle.active_goals)
        self.assertIn("resolve_uncertainty_with_evidence",verified.active_goals)
        self.assertIn("verification or evidence requested",verified.triggers)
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

    def test_pending_corrections_are_not_recalled_until_user_confirms(self):
        rid=self.store.correct("What is the QZ1 parameter count?","40 million","39,989,240 unique parameters")
        self.assertEqual(self.store.search("QZ1 parameter count"),[])
        confirmed=self.store.confirm_correction(rid)
        recalled=self.store.search("QZ1 parameter count")
        self.assertEqual(len(recalled),1)
        self.assertEqual(recalled[0]["id"],confirmed)
        self.assertEqual(recalled[0]["trust"],"user_confirmed")

    def test_export_contains_only_confirmed_corrections_and_pending_review_metadata(self):
        rejected=self.store.correct("Question one","Wrong one","Correct one")
        confirmed=self.store.correct("Question two","Wrong two","Correct two")
        self.store.confirm_correction(confirmed)
        path,count,digest=self.store.export_verified_corrections(
            Path(self.tmp.name)/"exports"/"verified-corrections.jsonl"
        )
        self.assertEqual(count,1)
        self.assertEqual(len(digest),64)
        import json
        rows=[json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(set(rows[0]),{"messages"})
        self.assertEqual(rows[0]["messages"][0]["content"],"Question two")
        self.assertEqual(rows[0]["messages"][1]["content"],"Correct two")
        self.assertNotIn("Question one",path.read_text(encoding="utf-8"))
        metadata=json.loads(Path(str(path)+".metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["status"],"pending_manual_review")
        self.assertEqual(metadata["jsonl_sha256"],digest)

    def test_hindi_memory_recall_works(self):
        rid=self.store.remember("QZ1 की ट्रेनिंग अंग्रेज़ी भाषा में होगी","preference")
        recalled=self.store.search("QZ1 ट्रेनिंग अंग्रेज़ी")
        self.assertEqual(recalled[0]["id"],rid)


    def test_concurrent_reads_and_appends_keep_complete_hash_chain(self):
        from concurrent.futures import ThreadPoolExecutor
        import threading
        import time

        stop = threading.Event()
        reader_errors = []

        def reader():
            while not stop.is_set():
                try:
                    self.store.active()
                    time.sleep(0.001)
                except Exception as exc:
                    reader_errors.append(exc)
                    stop.set()

        def writer(index):
            return self.store.remember(f"concurrent memory item {index}")

        with ThreadPoolExecutor(max_workers=9) as pool:
            read_task = pool.submit(reader)
            write_tasks = [pool.submit(writer, index) for index in range(48)]
            ids = [task.result(timeout=10) for task in write_tasks]
            stop.set()
            read_task.result(timeout=10)

        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(self.store.active()), 48)
        self.assertEqual(reader_errors, [])
        self.store._read()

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
