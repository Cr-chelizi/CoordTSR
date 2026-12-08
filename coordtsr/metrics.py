"""Internal benchmark metrics on the evaluation grid."""
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def binary_metrics(probability,truth,tolerance=2.):
    probability=np.asarray(probability);truth=np.asarray(truth)>.5
    assert probability.shape==truth.shape and probability.ndim==2 and np.isfinite(probability).all()
    assert probability.min()>=0 and probability.max()<=1 and tolerance==2.
    prediction=probability>=.5
    p=int(prediction.sum());g=int(truth.sum());intersection=int((prediction&truth).sum());union=p+g-intersection
    result=dict(dice=2*intersection/(p+g) if p+g else 1.,iou=intersection/union if union else 1.,
                gt_pixels=g,predicted_pixels=p,negative_case=g==0,negative_false_positive=bool(g==0 and p>0),
                predicted_fraction=p/prediction.size,boundary_tolerance_pixels=tolerance)
    if p==0 or g==0:
        result.update(boundary_f1=1. if p==g else 0.,hd95_pixels=0. if p==g else None,
                      hd95_status='both_empty' if p==g else 'one_empty_undefined')
        return result
    pb=prediction&~binary_erosion(prediction,border_value=0)
    gb=truth&~binary_erosion(truth,border_value=0)
    p_dist=distance_transform_edt(~gb)[pb];g_dist=distance_transform_edt(~pb)[gb]
    precision=float((p_dist<=tolerance).mean());recall=float((g_dist<=tolerance).mean())
    result.update(boundary_f1=2*precision*recall/(precision+recall) if precision+recall else 0.,
                  hd95_pixels=float(np.percentile(np.concatenate([p_dist,g_dist]),95)),hd95_status='finite')
    return result
