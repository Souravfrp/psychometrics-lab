import unittest
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analyze import score_responses, cronbach_alpha, clustered_group_gap, fit_2pl
from generate_demo import generate


class AnalysisTests(unittest.TestCase):
    def test_scoring(self):
        data = pd.DataFrame({"student_id":["s1","s2"], "item_01":["A","NA"], "item_02":["B","C"]})
        key = pd.DataFrame({"item":["item_01","item_02"], "key":["A","C"]})
        self.assertEqual(score_responses(data,key).values.tolist(), [[1,0],[0,1]])

    def test_alpha(self):
        scored=pd.DataFrame([[0,0],[1,1],[0,0],[1,1]])
        self.assertAlmostEqual(cronbach_alpha(scored),1)

    def test_gap(self):
        gap=clustered_group_gap([20,30,25,35],["B","G","B","G"],["S1","S1","S2","S2"])
        self.assertAlmostEqual(gap["group_G_minus_B_pp"],10)

    def test_synthetic_fit(self):
        with TemporaryDirectory() as temp:
            p=Path(temp)
            generate(p,n_students=400,n_items=8)
            data=pd.read_csv(p/"responses.csv",dtype=str,keep_default_na=False)
            key=pd.read_csv(p/"answer_key.csv",dtype=str)
            a,d,ll=fit_2pl(score_responses(data,key),31)
            self.assertEqual(len(a),8)
            self.assertTrue(np.isfinite(ll))
            self.assertGreater(a.mean(),0)

if __name__=="__main__":
    unittest.main()
