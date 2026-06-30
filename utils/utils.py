import torch

def check_overlap_location(location, orig_shape):
    x, y, z = location[:, 0].long(), location[:, 1].long(), location[:, 2].long()


    flattened_idx = x * orig_shape[1] * orig_shape[2] + y * orig_shape[2] + z

    _, counts = torch.unique(flattened_idx, return_counts=True)

    if not torch.all(counts==1):
        breakpoint()
    return torch.all(counts == 1)


def make_pc_to_volume(pc_out, location, orig_shape):
    assert(len(pc_out.shape) == 2)  # (N, C)
    assert check_overlap_location(location, orig_shape), "Duplicate indices found in location coordinates"
    num_class = pc_out.shape[-1]
    arr = torch.zeros(num_class+1, *orig_shape).cuda()  # C+1, H, W, D (Including background)

    x, y, z = location[:, 0].long(), location[:, 1].long(), location[:, 2].long()

    arr[1:, x, y, z] = pc_out.t() 
    return arr 