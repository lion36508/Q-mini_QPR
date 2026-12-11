# SPDX-License-Identifier: Apache-2.0
import unittest
from qz1_v2.agent.episodic_store import SQLiteEpisodicStore


class EpisodicStoreTests(unittest.TestCase):
    def test_exact_retrieval_and_surprise_selection(self):
        with SQLiteEpisodicStore() as s:
            s.add([1,0,0],[1,0,0,0],action="a",outcome="ok",prediction_error=.1)
            s.add([0,1,0],[0,1,0,0],action="b",outcome="bad",prediction_error=.95)
            s.add([.9,.1,0],[.9,.1,0,0],action="c",outcome="ok",prediction_error=.2)
            hits=s.retrieve([1,0,0],top_k=2)
            self.assertEqual(hits[0].record.action,"a")
            surprise=s.select_surprising(top_fraction=.34)
            self.assertEqual(surprise[0].action,"b")
            self.assertEqual(len(surprise),2)

    def test_bad_vectors_and_negative_prediction_error_fail_closed(self):
        with SQLiteEpisodicStore() as s:
            with self.assertRaises(ValueError):
                s.add([float("nan")],[1],action="x",outcome="y",prediction_error=.2)
            with self.assertRaises(ValueError):
                s.add([1],[1],action="x",outcome="y",prediction_error=-1)


if __name__=="__main__": unittest.main()
