import torch
from torch import nn
import torch.nn.functional as F


def knn(x, k):
    inner = -2*torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x**2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)
 
    idx = pairwise_distance.topk(k=k, dim=-1)[1]   # (batch_size, num_points, k)
    return idx


def get_graph_feature(x, k=20, idx=None, dim9=False):
    batch_size = x.size(0)
    num_points = x.size(2)
    x = x.view(batch_size, -1, num_points)
    if idx is None:
        if dim9 == False:
            idx = knn(x, k=k)   # (batch_size, num_points, k)
        else:
            idx = knn(x[:, 6:], k=k)
    device = torch.device('cuda')

    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1)*num_points
    idx = idx + idx_base
    idx = idx.view(-1)
 
    _, num_dims, _ = x.size()

    x = x.transpose(2, 1).contiguous()
    feature = x.view(batch_size*num_points, -1)[idx, :]
    feature = feature.view(batch_size, num_points, k, num_dims) 
    x = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)
    
    feature = torch.cat((feature-x, x), dim=3).permute(0, 3, 1, 2).contiguous()
  
    return feature


class DGCNN(nn.Module):
    def __init__(self, args, inc=3):
        super(DGCNN, self).__init__()
        self.k = args.knn_neighbor
        self.dim_feat = args.dim_feat
        self.dim_z = args.dim_z
        self.num_class = args.num_class
        self.num_blocks = args.num_blocks
        self.inc = 2 * inc
        self.norm = args.norm

        self._build_blocks()

        if args.norm == 'batch':
            self.conv_last = nn.Sequential(
                        nn.Conv1d(self.dense_feat, self.dim_feat, kernel_size=1, bias=False),
                        nn.BatchNorm1d(self.dim_feat),
                        nn.LeakyReLU(negative_slope=0.2)
                    )
        elif args.norm == 'group':
            self.conv_last = nn.Sequential(
                            nn.Conv1d(self.dense_feat, self.dim_feat, kernel_size=1, bias=False),
                            nn.GroupNorm(128, self.dim_feat),
                            nn.LeakyReLU(negative_slope=0.2)
                        )

        self.linear1 = nn.Linear(2 * args.dim_feat, args.dim_z, bias=False)


    def _build_blocks(self):
        self.conv_layers = nn.ModuleList()
        in_channels = self.inc
        out_channels = 64
        self.dense_feat = 0
        if self.norm == 'batch':
            norm_layer = nn.BatchNorm2d
        elif self.norm == 'group':
            norm_layer = lambda num_channels: nn.GroupNorm(4, num_channels)
        else:
            norm_layer = None

        for i in range(self.num_blocks-1):
            if i == 0:
                self.conv_layers.append(
                    nn.Sequential(
                        nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                        norm_layer(out_channels) if norm_layer is not None else nn.Identity(),
                        nn.LeakyReLU(negative_slope=0.2)
                    )
                )
            elif i == 1:
                self.conv_layers.append(
                    nn.Sequential(
                        nn.Conv2d(out_channels*2, out_channels, kernel_size=1, bias=False),
                        norm_layer(out_channels) if norm_layer is not None else nn.Identity(),
                        nn.LeakyReLU(negative_slope=0.2)
                    )
                )
            else:
                out_channels = out_channels * 2
                self.conv_layers.append(
                    nn.Sequential(
                        nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
                        norm_layer(out_channels) if norm_layer is not None else nn.Identity(),
                        nn.LeakyReLU(negative_slope=0.2)
                    )
                )
            self.dense_feat += out_channels


    def forward(self, x):
        x = x.transpose(2, 1)
        batch_size = x.size(0)
        n_pts = x.shape[-1]
        for i, _layer in enumerate(self.conv_layers):
            x = get_graph_feature(x, k=self.k)
            x = _layer(x)
            x = x.max(dim=-1, keepdim=False)[0]
            if i == 0:
                dense_x = x
            else:
                dense_x = torch.cat((dense_x, x), dim=1)
        x = self.conv_last(dense_x)
        max_x = F.adaptive_max_pool1d(x, 1).view(batch_size, -1, 1).repeat(1, 1, n_pts)
        x = torch.concatenate([x, max_x], dim=1).permute(0,2,1).unsqueeze(2)
        x = self.linear1(x)
        return x
