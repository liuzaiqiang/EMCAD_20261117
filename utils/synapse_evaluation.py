"""Synapse-only prediction, cache, metrics and bounded-memory export."""
import logging
import time
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import zoom
from lib.benchmarking import synchronize
from research_diagnostics import Confidence, Report, case_matrices, counts_from_matrix, pooled_author_metrics

ORGAN_NAMES=("aorta","gallbladder","left kidney","right kidney","liver","pancreas","spleen","stomach")
NAMES_14=("spleen","right kidney","left kidney","gallbladder","esophagus","liver","stomach","aorta","inferior vena cava","portal vein and splenic vein","pancreas","right adrenal gland","left adrenal gland")

def organ_names(n):
    return ORGAN_NAMES if n==9 else NAMES_14 if n==14 else tuple("class{}".format(i) for i in range(1,n))

def legacy_dice(counts):
    tp,tn,fp,fn=counts
    if tp+fp and tp+fn:
        return 2.*tp/(2*tp+fp+fn)
    return 1. if tp+fp and not tp+fn else 0.

def predict_case(sample,model,n,size,benchmark=None):
    """One final-head forward per slice; original cubic/nearest resize."""
    image=sample["image"].squeeze(0).cpu().numpy()
    gt=sample["label"].squeeze(0).cpu().numpy()
    case=sample["case_name"][0]
    if image.shape!=gt.shape or image.ndim not in (2,3) or not 2<=n<=256:
        raise ValueError("Unexpected Synapse grid: "+case)
    p=np.empty(gt.shape,np.uint8)
    conf=Confidence(n)
    planes=image if image.ndim==3 else image[None]
    gplanes=gt if gt.ndim==3 else gt[None]
    pplanes=p if p.ndim==3 else p[None]
    device=next(model.parameters()).device
    model.eval()
    logging.info("SYNAPSE_CASE_START %s slices=%d",case,len(planes))
    with torch.no_grad():
        for i,plane in enumerate(planes):
            if benchmark is not None:
                synchronize(device);start=time.perf_counter()
            h,w=plane.shape
            resized=zoom(plane,(size/h,size/w),order=3) if image.ndim==3 and (h,w)!=(size,size) else plane
            x=torch.from_numpy(resized).unsqueeze(0).unsqueeze(0).float().to(device)
            if benchmark is not None:
                if benchmark.first_forward_input is None:benchmark.first_forward_input=x
                synchronize(device);fstart=time.perf_counter()
            outputs=model(x)[-1]
            if benchmark is not None:
                synchronize(device);benchmark.forward_seconds+=time.perf_counter()-fstart;benchmark.forward_units+=1
            prob=torch.softmax(outputs,dim=1)
            c,pred=prob.max(dim=1)
            pred=pred[0].cpu().numpy().astype(np.uint8)
            c=c[0].cpu().numpy()
            if pred.shape!=(h,w):
                factors=(h/pred.shape[0],w/pred.shape[1])
                pred=zoom(pred,factors,order=0);c=zoom(c,factors,order=0)
            pplanes[i]=pred
            if benchmark is not None:
                synchronize(device);benchmark.prediction_seconds+=time.perf_counter()-start
            conf.add(pred,gplanes[i],c)
            if i and i%50==0:logging.info("SYNAPSE_CASE_PROGRESS case=%s slices=%d/%d",case,i,len(planes))
    if benchmark is not None:benchmark.prediction_samples+=1
    matrices=case_matrices(p,gt,n)
    return case,image,p,gt.astype(np.uint8,copy=False),matrices,conf

def case_dice(matrices,n):
    return np.asarray([legacy_dice(counts_from_matrix(matrices[0],k)) for k in range(1,n)],dtype=np.float64)

def cache_case(directory,index,case,p,g,matrices,conf,dice):
    path=Path(directory)/("{:04d}.npz".format(index))
    np.savez_compressed(path,case=case,p=p,g=g,matrix=matrices[0],
        slices=matrices[1] if matrices[1] is not None else np.empty(0),
        sums=conf.sums,counts=conf.counts,high=conf.high,dice=dice)
    return path

def full_case(case,p,g,matrices,conf,dice,report):
    values=[];rows=[]
    for k,d in enumerate(dice,1):
        logging.info("SYNAPSE_CASE_METRIC_ORGAN case=%s label=%d",case,k)
        v,extra=pooled_author_metrics(p==k,g==k,counts_from_matrix(matrices[0],k),known_dice=d)
        values.append(v);rows.append(dict(dice=v[0],hd95=v[1],iou=v[2],assd=v[3],surface_diagnostics=extra))
    report.add_case(case,p,g,rows,matrices,conf)
    return np.asarray(values,dtype=np.float64)

def case_row(case,values):
    return dict(case=case,mean_metrics=values.mean(axis=0).tolist(),per_class=values.tolist())

def summarize(rows):
    if not rows:raise ValueError("Empty Synapse evaluation")
    per_class=np.asarray([x["per_class"] for x in rows],dtype=np.float64).mean(axis=0)
    mean=per_class.mean(axis=0)
    if not np.isfinite(mean).all():raise ValueError("Non-finite Synapse metrics")
    return dict(zip(("mean_dice","mean_hd95","mean_iou","mean_asd"),map(float,mean)),
        per_class=per_class.tolist(),per_case=rows,cases=len(rows))

def evaluate_cached(paths,n,output):
    report=Report(output,"Synapse",["background",*organ_names(n)])
    rows=[]
    for path in paths:
        with np.load(path,allow_pickle=False) as z:
            case=str(z["case"].item());p,g=z["p"],z["g"];slices=z["slices"]
            matrices=(z["matrix"],slices if slices.size else None)
            conf=Confidence(n);conf.sums,conf.counts,conf.high=z["sums"],z["counts"],z["high"]
            values=full_case(case,p,g,matrices,conf,z["dice"],report)
            rows.append(case_row(case,values))
            del p,g,slices,matrices,conf
    report.finish()
    return summarize(rows)

def export_case(case,image,p,g,directory,names,save_png=True,z_spacing=1):
    """Original color ordering, alpha and DPI; always release figures and ITK images."""
    if directory is None:return
    import SimpleITK as sitk
    path=Path(directory);path.mkdir(parents=True,exist_ok=True)
    spacing=(1,1,z_spacing) if image.ndim==3 else (1,1)
    logging.info("SYNAPSE_CASE_PHASE case=%s phase=nifti",case)
    for suffix,volume in (("pred",p),("img",image),("gt",g)):
        itk=sitk.GetImageFromArray(volume.astype(np.float32,copy=False))
        itk.SetSpacing(spacing);sitk.WriteImage(itk,str(path/("{}_{}.nii.gz".format(case,suffix))))
        del itk
    if not save_png or image.ndim!=3:return
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    from segmentation_mask_overlay import overlay_masks
    colors=['red','darkorange','yellow','forestgreen','blue','purple','magenta','cyan','deeppink','chocolate','olive','deepskyblue','darkviolet']
    cmap={k:mcolors.CSS4_COLORS[k] for k in sorted(mcolors.CSS4_COLORS) if k in colors[:len(names)]}
    logging.info("SYNAPSE_CASE_PHASE case=%s phase=png",case)
    for i,plane in enumerate(image):
        for suffix,labels in (("gt",g[i]),("pred",p[i])):
            fig=None
            try:
                fig=overlay_masks(plane,[labels==k for k in range(1,len(names)+1)],
                    labels=list(names),colors=cmap.copy(),mask_alpha=.5)
                fig.savefig(str(path/("{}_{}_{}.png".format(case,i,suffix))),bbox_inches="tight",dpi=300)
            finally:
                if fig is not None:plt.close(fig)
                else:plt.close("all")
        if i and i%25==0:logging.info("SYNAPSE_CASE_PNG_PROGRESS case=%s slices=%d/%d",case,i,len(image))
