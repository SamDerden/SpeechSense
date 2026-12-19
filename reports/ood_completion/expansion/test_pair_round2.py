from pathlib import Path
import unittest

import numpy as np

from . import run_expansion as common
from .run_pair_round2 import BoundaryFeatures, csv_rows, overlap_indices, verify_train_pairs

FIXTURE_DIR=Path(__file__).parent

class PairProtocolTests(unittest.TestCase):
    def test_authored_corpus(self):
        rows=csv_rows(FIXTURE_DIR/'pairs_round2_train.tsv')
        verify_train_pairs(rows)
        self.assertEqual(len(rows),99)
        self.assertEqual(sum(len(r['review_text'])<=30 for r in rows),98)
        self.assertEqual(sum(len(r['ood_text'])<=30 for r in rows),99)

    def test_ambiguous_never_in_binary_train(self):
        manual=csv_rows(FIXTURE_DIR/'pairs_round2_train.tsv')
        ambiguity=csv_rows(FIXTURE_DIR/'pairs_round2_context_required.tsv')
        self.assertEqual({r['annotation'] for r in ambiguity},{'context_required'})
        self.assertFalse({common.key(a['text']) for a in ambiguity} &
                         {common.key(p[k]) for p in manual for k in ('review_text','ood_text')})

    def test_semantically_shared_contrasts(self):
        cue=BoundaryFeatures()
        strings=['Чек принесли на кассу','Чек отправь мне на почту']
        cue.fit(strings)
        channels=cue.transform(strings).toarray()
        self.assertGreater(channels[0,cue.vec_.vocabulary_['experience']],channels[1,cue.vec_.vocabulary_['experience']])
        self.assertGreater(channels[1,cue.vec_.vocabulary_['request_verbs']],channels[0,cue.vec_.vocabulary_['request_verbs']])
        self.assertTrue(np.all(channels[:,cue.vec_.vocabulary_['commerce']]==1))

    def test_pair_audit_drops_both_members(self):
        training=[common.Case('Экран мигает на солнце',0,'a')]
        prepared=[dict(anchor='стакан',review_text='Стакан треснул',ood_text='Стакан убери в шкаф')]
        audit=[dict(anchor='экран',review='Экран мигает на солнце',everyday='Принеси экран'),
               dict(anchor='стакан',review='Стакан красивый',everyday='Возьми стакан в дорогу'),
               dict(anchor='фляга',review='У фляги течёт пробка',everyday='Флягу положи в рюкзак')]
        retained,reasons=overlap_indices(audit,training,prepared)
        self.assertEqual([r['anchor'] for r in retained],['фляга'])
        self.assertEqual(reasons,{'exact_text':1,'shared_anchor':1})
