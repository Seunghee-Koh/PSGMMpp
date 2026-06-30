import torch
from torch import nn
from model.blocks import MLP, PointCloudEmbedding


class PSGMMLight(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.embed = PointCloudEmbedding(class_dim=4, emb_dim=4)

    def forward(self, x, mu_idx=None):
        z = self.encoder(self.embed(x))
        return self.decoder(z, x, mu_idx)


class GMMDecoder(nn.Module):
    def __init__(self, dim_z, num_class, n_gmm=128):
        super().__init__()
        out_dim = 3
        self.classifier = MLP((dim_z, dim_z // 2, num_class), dropout=0.1)
        self.gmm_regressor = MLP((dim_z, dim_z // 2, out_dim), dropout=0.1)


        self.num_class = num_class
        self.n_gmm = n_gmm
        self.X = self.num_class * self.n_gmm
        self.delta_mu_regressor = None

    def forward(self, z, mu, mu_idx = None):
        batch, n_pt, _, _ = z.shape

        if mu_idx is not None:
            indices = mu_idx
            X = len(mu_idx)
        else:
            indices = torch.linspace(0, n_pt-1, self.X).long()
            X = self.X
        z_selected = z[:, indices, :, :]

        cls_phi = self.classifier(z_selected).squeeze(2).permute(0,2,1).contiguous() # batch, num_class, X


        cls_eigen = self.gmm_regressor(z_selected).view(batch, X, 1, -1).permute(0,2,1,3).exp() ** 2 + 1e-7 # batch, 1, X, 3 

        cls_mu = mu[:, indices, :3].unsqueeze(2).permute(0,2,1,3)

        return cls_mu, cls_phi, cls_eigen

