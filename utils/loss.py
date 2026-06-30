import torch


def em_loss(prob_mix, pi, mu, target, label, num_cls):

    assert(pi.shape[0] == 1)
    gamma = pi.unsqueeze(1).flatten(3).softmax(-1) * (prob_mix.exp()) + 1e-10 # (B, N_pt, C, N_gmm)
    gamma = gamma / (gamma.sum(dim=3).unsqueeze(-1) + 1e-10) # (B, N_pt, C, N_gmm)

    pi_list = []
    eig_list = []

    for c_idx in range(num_cls):
        cls_gamma = gamma[label==c_idx][:,c_idx] # (N_pt, N_gmm)
        cls_target = target[label==c_idx] # (N_pt, 3)
        cls_pi = cls_gamma.mean(dim=0)
        cls_mu = mu[0,0]
        cls_eig = (cls_gamma.unsqueeze(2) * (cls_target.unsqueeze(1) - cls_mu.unsqueeze(0))** 2).sum(0) / (cls_gamma.sum(0).unsqueeze(1) + 1e-10)

        pi_list.append(cls_pi)
        eig_list.append(cls_eig)

    pi_gt = torch.stack(pi_list, dim=0).unsqueeze(0)
    eig_gt = torch.stack(eig_list, dim=0).unsqueeze(0)
    return pi_gt, eig_gt
