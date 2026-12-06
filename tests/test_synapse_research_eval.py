"""Synthetic CPU checks for Synapse evaluation and single-pass cache."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from research_diagnostics import Confidence, case_matrices, counts_from_matrix, pooled_author_metrics, Report
from utils.synapse_candidate_selection import candidate_checkpoint_name


class SynapseResearchTests(unittest.TestCase):
    def test_filename(self):
        self.assertEqual(candidate_checkpoint_name(300,.85,12.3,[.8]*8,"last"),
            "last_epoch_300_dice85.00_hd9512.30_Aorta80.00_GB80.00_KL80.00_KR80.00_Liver80.00_PC80.00_SP80.00_SM80.00.pth")
        self.assertEqual(candidate_checkpoint_name(1,.85,1,[.1,.2,.3,.4,.5,.6,.7,.8]).split("_")[-8:],
            ["Aorta10.00","GB20.00","KL30.00","KR40.00","Liver50.00","PC60.00","SP70.00","SM80.00.pth"])

    def test_matrix_confidence_surface(self):
        p=np.zeros((3,8,8),dtype=np.uint8);g=p.copy()
        p[1,2:5,2:5]=1;g[1,3:6,2:5]=1
        m=case_matrices(p,g,9);counts=counts_from_matrix(m[0],1)
        self.assertEqual(counts,(6,180,3,3))
        c=Confidence(9)
        for a,b in zip(p,g):c.add(a,b,np.full(a.shape,.95))
        self.assertEqual(c.fields(1)["high_confidence_fp_count"],3)
        self.assertEqual(c.fields(1)["high_confidence_fn_count"],3)
        v,extra=pooled_author_metrics(p==1,g==1,counts)
        self.assertAlmostEqual(v[0],2/3)
        self.assertIn("nsd_boundary_voxel",extra)
        with tempfile.TemporaryDirectory() as d:
            report=Report(d,"Synapse",["background"]+["C"+str(i) for i in range(1,9)])
            rows=[dict(dice=v[0],hd95=v[1],surface_diagnostics=extra)]+[dict(dice=0,hd95=0)]*7
            report.add_case("case",p,g,rows,m,c);report.finish()
            self.assertTrue((Path(d)/"research_diagnostics"/"per_case_organ.csv").is_file())

    def test_medpy_parity(self):
        from medpy import metric
        rng=np.random.default_rng(123)
        for _ in range(10):
            p=rng.random((5,7,9))>.8;g=rng.random(p.shape)>.8
            counts=counts_from_matrix(case_matrices(p,g,2)[0],1)
            v,_=pooled_author_metrics(p,g,counts)
            self.assertAlmostEqual(v[0],metric.binary.dc(p,g))
            self.assertAlmostEqual(v[1],metric.binary.hd95(p,g))
            self.assertAlmostEqual(v[2],metric.binary.jc(p,g))
            self.assertAlmostEqual(v[3],metric.binary.assd(p,g))

    def test_prediction_cache_no_second_forward(self):
        import torch
        from utils.synapse_evaluation import predict_case,case_dice,cache_case,evaluate_cached
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__();self.weight=torch.nn.Parameter(torch.zeros(1));self.calls=0
            def forward(self,x):
                self.calls+=1
                z=torch.cat([1-x,x]+[torch.zeros_like(x)-5 for _ in range(7)],dim=1)
                return [z]
        model=Model()
        g=torch.zeros((1,3,8,8));g[:,:,2:5,2:5]=1
        sample=dict(image=g.clone(),label=g.clone(),case_name=["case"])
        case,image,p,gt,m,c=predict_case(sample,model,9,8)
        self.assertEqual(model.calls,3)
        d=case_dice(m,9)
        self.assertEqual(d[0],1.)
        with tempfile.TemporaryDirectory() as tmp:
            path=cache_case(tmp,0,case,p,gt,m,c,d)
            metrics=evaluate_cached([path],9,Path(tmp)/"report")
            self.assertAlmostEqual(metrics["mean_dice"],float(d.mean()))
            self.assertEqual(model.calls,3)


if __name__=="__main__":
    unittest.main()
