import glob
import os, pickle
from skimage.morphology import skeletonize
import numpy as np
import argparse
from natsort import natsorted
import time
import concurrent.futures as cf
from itertools import repeat

from utils.tree_detection import tree_detection
from monai.transforms import KeepLargestConnectedComponent as LCC

import torch
import sys

def farthest_point_sample(xyz, npoint):
    """
    Input:
        xyz: pointcloud data, [B, N, 3]
        npoint: number of samples
    Return:
        centroids: sampled pointcloud index, [B, npoint]
    """
    device = xyz.device
    B, N, C = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long).to(device)
    distance = torch.ones(B, N).to(device) * 1e10
    farthest = torch.randint(0, N, (B,), dtype=torch.long).to(device)
    batch_indices = torch.arange(B, dtype=torch.long).to(device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, -1)[1]
    return centroids

def extract_tree_structure(data_path, save_dir,lcc, n_gmm, n_class):
    fname = os.path.splitext(os.path.basename(data_path))[0]
    voxel_arr = np.load(data_path)
    lcc_arr = lcc(voxel_arr[np.newaxis]).squeeze(0)
    lcc_skel = skeletonize(lcc_arr)

    connection_dict = tree_detection(lcc_skel, search_range=2, base_count=0)

    dict = {}
    dict['skel_pc'] = np.array([connection_dict[i]['loc'] for i in range(len(connection_dict))])
    dict['arr_size'] = voxel_arr.shape
    dict['fps'] = farthest_point_sample(torch.tensor(dict['skel_pc']).to(torch.float).unsqueeze(0), n_gmm * n_class).squeeze(0).tolist()


    with open(os.path.join(save_dir, f"{fname}.pkl"), "wb") as f:
        pickle.dump(dict, f)
    

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Crop and save as npy.')
    parser.add_argument('--data_root', type=str, default='')
    parser.add_argument('--save_root', type=str, default='')
    parser.add_argument('--num_proc', default=10, type=int)
    parser.add_argument("-n_gmm", default=0, type=int)

    sys.setrecursionlimit(5000) # recursion error

    args = parser.parse_args()
    save_dir = args.save_root
    lcc = LCC(is_onehot=False, connectivity=3)


    for lobe, n_class in zip(["LLL", "LUL", "RUL", "RML", "RLL"], [4, 4, 3, 2, 5]):
        for cls_name in ["Artery", "Bronchus"]:
            save_dir = os.path.join(args.save_root, lobe, "all", cls_name)

            os.makedirs(save_dir, exist_ok=True)
            
            path_list = natsorted(glob.glob(os.path.join(args.data_root, lobe, 'all', cls_name,"*.npy")))
            start = time.time()
            how_many = args.num_proc


            print(f"# --- # Start!! # --- #")
            for _ in range (0, len(path_list), how_many):
                with cf.ProcessPoolExecutor(max_workers=how_many) as executor:
                    executor.map(extract_tree_structure,
                                path_list[:how_many],
                                repeat(save_dir),
                                repeat(lcc),
                                repeat(args.n_gmm),
                                repeat(n_class)
                                )
                path_list = path_list[how_many:]
            print(f"Total Time --- {time.time() - start}")
