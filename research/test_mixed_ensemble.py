import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import mixed_ensemble as m

class TestMixed(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.ids=np.arange(30)
        self.y=self.ids%3
        self.groups=self.ids//3
        orig=pd.DataFrame({'row_id':self.ids,'label':self.y,'group_id':self.groups})
        orig.to_csv(self.root/'index.csv',index=False)
        self.pred=orig[['row_id','label']].copy()
        self.pred[['p0','p1','p2']]=np.eye(3)[self.y]*0.97+0.01
        self.manifest={'split':'validation','split_sha256':m.V2_SPLIT_SHA,'class_order':m.CLASSES,
          'validation_index': self.spec('index.csv'),'models':{}}
        for family in m.FAMILIES: self.fill(family,self.pred.sample(frac=1,random_state=42))
        for key,val in {'V2_VALIDATION_SIZE':30,'V2_CLASS_COUNTS':(10,10,10),
                        'V2_VAL_IDS_SHA':hashlib.sha256('\n'.join(map(str,self.ids)).encode()).hexdigest()}.items():
            patcher=patch.object(m,key,val); patcher.start(); self.addCleanup(patcher.stop)
    def spec(self,name):
        return {'path':name,'sha256':m.sha(self.root/name),'model_id':name,'source':'synthetic fixture'}
    def fill(self,name,frame):
        path=name+'.csv'; frame.to_csv(self.root/path,index=False)
        self.manifest['models'][name]=self.spec(path)
    def load(self):
        path=self.root/'manifest.json'
        path.write_text(json.dumps(self.manifest))
        return m.load_bundle(path)
    def test_alignment_and_cross_fitting(self):
        _,y,p,groups=self.load()
        ans=m.run(y,p,groups)
        self.assertAlmostEqual(ans['tuned_cross_fit']['macro_f1'],1)
        self.assertEqual(sum(fold['holdout_n'] for fold in ans['fold_results']),len(y))
        self.assertAlmostEqual(sum(ans['recommended_fixed_weights'].values()),1)
    def test_reject_other_split_pre_io(self):
        self.manifest['split']='test'
        with self.assertRaisesRegex(ValueError,'Only frozen'): self.load()
    def test_reject_changed_bytes(self):
        with (self.root/'classical.csv').open('a') as f: f.write('\n')
        with self.assertRaisesRegex(ValueError,'SHA-256 mismatch'): self.load()
    def test_reject_label_drift(self):
        d=self.pred.copy(); d.loc[0,'label']=1; self.fill('neural',d)
        with self.assertRaisesRegex(ValueError,'rows or labels'): self.load()
    def test_reject_duplicate_ids(self):
        d=self.pred.copy(); d.loc[0,'row_id']=1; self.fill('transformer',d)
        with self.assertRaisesRegex(ValueError,'duplicate'): self.load()
    def test_reject_bad_probabilities(self):
        d=self.pred.copy(); d.loc[0,'p0']=0.2; self.fill('classical',d)
        with self.assertRaisesRegex(ValueError,'invalid probabilities'): self.load()

if __name__=="__main__": unittest.main()
