import torch

EPS = 1e-8

def calc_tp_fn_fp_tn(tp, fn, fp, tn, eps=1e-5):
    dice_sim = 2*tp / (2*tp + fp + fn + eps)
    sensitivity = tp / (tp + fn + eps)
    precision = tp / (tp + fp + eps)
    fpr = fp / (fp + tn + eps)
    return [dice_sim, sensitivity, precision, fpr]

def voxelwise_measure(label, pred, include_background=False):
    if include_background == False:
        label = label[:, 1:] # label : B * cls * H* W* D
        pred = pred[:, 1:] # pred : B * cls * H * W * D
    tp = (label & pred).sum(dim=(2,3,4))
    fn = (label & (~pred)).sum(dim=(2,3,4))
    fp = ((~label) & pred).sum(dim=(2,3,4))
    tn = ((~label) & (~pred)).sum(dim=(2,3,4))
    metric = calc_tp_fn_fp_tn(tp, fn, fp, tn)
    return torch.stack(metric, axis=-1) # B * cls * 4


def record_rows(fname, metric, out_df, cnt, cls_names):
    assert metric.shape[0] == 1 # Only single batch recording is implemented.
    metric = metric.squeeze(0) # Cls * N_measure

    for cls_name, stat_row in zip(cls_names, metric):
        line = [fname, cls_name] + stat_row.tolist()
        out_df.loc[cnt] = line
        cnt += 1
    line = [fname, 'AVG'] + metric.mean(dim=0).tolist()
    out_df.loc[cnt] = line
    cnt += 1
    return cnt
