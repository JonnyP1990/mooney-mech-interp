"""CPU-only checks for correct-category behavioural contrasts."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy import stats

from analysis_utils import (prepare_dataframe, behavioral_fie_summary,
                            clustered_fie_test, print_behavioral_fie)


class BehavioralAnalysisTests(unittest.TestCase):
    def dataset(self, face_gray, object_gray, face_mooney, object_mooney):
        rows = []
        for face, gray, mooney in [(True, face_gray, face_mooney),
                                    (False, object_gray, object_mooney)]:
            for i, (gc, mc) in enumerate(zip(gray, mooney)):
                for kind, cost in [('greyscale', gc), ('mooney', mc)]:
                    for flipped in [False, True]:
                        correct = .85 - (cost if flipped else 0)
                        pface = correct if face else 1 - correct
                        rows.append(dict(base_name=f'{face}_{i}',
                            source_dir='faces' if face else 'objects',
                            image_type=kind, is_flipped=flipped,
                            is_warped=False, is_scrambled=False,
                            prob_face_total=.7 * pface,
                            prob_object_total=.7 * (1 - pface),
                            predicted_class='face' if pface > .5 else 'object'))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'metadata.csv'
            pd.DataFrame(rows).to_csv(path, index=False)
            return prepare_dataframe(path)

    def test_equal_performance_costs_do_not_imply_fie(self):
        costs = [.02, .04, .08, .10]
        df = self.dataset(costs, costs, costs, costs)
        r = behavioral_fie_summary(df)['overall']
        self.assertAlmostEqual(r['effect'], 0)
        self.assertAlmostEqual(r['p'], 1)
        # The former response-axis test spuriously calls these equal costs an FIE.
        self.assertGreater(clustered_fie_test(df, 'p_face_norm')['effect'], .1)
        np.testing.assert_allclose(df.p_correct,
            np.where(df.is_face_stimulus, df.p_face_norm, 1 - df.p_face_norm))

    def test_amplification_preserves_within_image_pairing(self):
        fg = np.array([.01, .04, .08, .12])
        og = np.array([.02, .03, .06, .10])
        fm = fg + np.array([.04, .07, .03, .06])
        om = og + np.array([-.01, .01, .02, 0])
        df = self.dataset(fg, og, fm, om)
        report = behavioral_fie_summary(df)
        r = report['amplification']
        expected = stats.ttest_ind(fm - fg, om - og, equal_var=False)
        self.assertAlmostEqual(r['t'], expected.statistic)
        self.assertAlmostEqual(r['p'], expected.pvalue)
        self.assertEqual((r['n1'], r['n2']), (4, 4))
        self.assertAlmostEqual(r['effect'],
            report['mooney']['effect'] - report['gray']['effect'])
        self.assertAlmostEqual(report['overall']['effect'],
            (report['gray']['effect'] + report['mooney']['effect']) / 2)
        self.assertLess(r['ci_low'], r['effect'])
        self.assertGreater(r['ci_high'], r['effect'])

    def test_duplicate_variants_do_not_inflate_sample_size(self):
        df = self.dataset([.01, .04, .08], [.02, .03, .06],
                          [.08, .09, .14], [.01, .03, .04])
        original = behavioral_fie_summary(df)
        repeated = behavioral_fie_summary(pd.concat([df] * 3, ignore_index=True))
        for key in original:
            for statistic in ['effect', 'se', 't', 'p', 'd', 'df', 'n1', 'n2']:
                self.assertAlmostEqual(original[key][statistic], repeated[key][statistic])
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            print_behavioral_fie(original)
        self.assertIn('amplification:', stream.getvalue())
        self.assertIn('P(correct)', stream.getvalue())
        self.assertIn('95% CI', stream.getvalue())


if __name__ == '__main__':
    unittest.main()
