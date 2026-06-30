import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self,ch: tuple, norm_class=nn.LayerNorm, dropout=0, skip=False, init_zero=False):
        super(MLP, self).__init__()
        layers = []
        for i in range(len(ch) - 1):
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            layers.append(nn.Linear(ch[i], ch[i + 1]))
            if i < len(ch) - 2:
                layers += [
                    norm_class(ch[i + 1]),
                    nn.ReLU(True)
                ]
        self.skip = skip
        self.net = nn.Sequential(*layers)

        if init_zero:
            self._initialize_weights()
    
    def _initialize_weights(self):
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.constant_(layer.weight, 0)
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0)

    def forward(self, x):
        out = self.net(x)
        if self.skip:
            out = x + out
        return out


class PointCloudEmbedding(nn.Module):
    def __init__(self, class_dim: int, emb_dim: int):
        super(PointCloudEmbedding, self).__init__()
        self.class_embedding = nn.Embedding(class_dim, emb_dim)
    
    def forward(self, pointcloud):
        coordinates = pointcloud[:, :, :3]  # Shape: [B, N, 3]
        class_info = pointcloud[:, :, 3:].long()  

        class_indices = torch.sum(class_info, dim=-1)  # Shape: [B, N]
        class_embeds = self.class_embedding(class_indices)  # Shape: [B, N, emb_dim]

        output = torch.cat([coordinates, class_embeds], dim=-1)  # Shape: [B, N, 3 + emb_dim]
        return output
