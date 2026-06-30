from torch import nn
import math

class GMMClassifier(nn.Module):
    def __init__(self, num_cls, classwise_phi=True):
        super().__init__()
        self.num_cls = num_cls
        self.classwise_phi = classwise_phi
        
    def forward(self, x, mu, phi, eigen, logprob=True, return_probmix=False):
        B = x.shape[0] 
        cls_phi = phi.view(B,-1).softmax(dim=1).view(B, self.num_cls,-1).sum(-1) 
        phi = phi.view(B,-1).softmax(dim=1).view(B, self.num_cls,-1) / (cls_phi.unsqueeze(-1)+1e-6) 
        
        mu = mu.view(B, 1, -1, 3) 
        eigen = eigen.view(B, 1, -1, 3) 

        m_dist = x[:, :, None,:] - mu # (B, N, num_gmm, 3)
        m_dist = m_dist.unsqueeze(2)

        m_dist = ((m_dist / eigen.unsqueeze(1)) * m_dist).sum(dim=-1)

        gmmprob_mixturewise = -0.5 * (m_dist + ((eigen).log()).sum(dim=-1).unsqueeze(1) + 3 * math.log(math.pi * 2)) 

        gmmprob = (phi.unsqueeze(1) * gmmprob_mixturewise.exp()).sum(-1)
        if logprob:
            gmmprob = (gmmprob+1e-7).log()
            if self.classwise_phi:
                gmmprob = gmmprob + cls_phi.log().unsqueeze(1)
        else:
            if self.classwise_phi:
                gmmprob = gmmprob * cls_phi.unsqueeze(1)
        if return_probmix:
            return gmmprob, gmmprob_mixturewise
        else:
            return gmmprob
