import unittest

import numpy as np

from . import run_short_rescue as rescue


class ShortRescueTests(unittest.TestCase):
    def test_short_overlay_does_not_change_long(self):
        base=np.array([.5,.5,.1,.1])
        new=np.array([.02,.02,.99,.99])
        sh=np.array([True,False,True,False])
        d,rm,gm=rescue.apply(base,new,sh,.275,.05,.6,.95)
        self.assertEqual(d.tolist(),[False,True,True,False])
        self.assertEqual(rm.tolist(),[True,False,False,False])
        self.assertEqual(gm.tolist(),[False,False,True,False])

    def test_preserve_each_ood_on_calibration(self):
        # Both first cases look like reviews to the residual model but only the first is ID.
        base=np.r_[.4,.4,np.full(100,.05),np.full(70,.9)]
        new=np.r_[.023,.022,np.full(100,.06),np.full(70,.94)]
        y=np.r_[0,1,np.zeros(100),np.ones(70)].astype(int)
        sh=np.ones(len(y),dtype=bool)
        config=rescue.calibrate(base,new,y,sh,.275)
        self.assertEqual(config['cal_saved_reviews'],0)
        self.assertIsNone(config['rescue_p_ood_lte'])

    def test_higher_precision_candidate_can_save_one(self):
        base=np.r_[.4,.4,np.full(100,.05),np.full(70,.9)]
        new=np.r_[.022,.027,np.full(100,.06),np.full(70,.94)]
        y=np.r_[0,1,np.zeros(100),np.ones(70)].astype(int)
        sh=np.ones(len(y),dtype=bool)
        config=rescue.calibrate(base,new,y,sh,.275)
        self.assertEqual(config['cal_saved_reviews'],1)
        self.assertEqual(config['rescue_p_ood_lte'],.025)

    def test_partition_is_group_stable(self):
        row=rescue.common.Case
        rows=[row('a',0,'v2:3','v2:train:0'),row('b',0,'v2:5','v2:train:2')]
        tr,dev=rescue.split_rows(rows,{'3':'same','5':'same'})
        self.assertIn((len(tr),len(dev)),{(2,0),(0,2)})
