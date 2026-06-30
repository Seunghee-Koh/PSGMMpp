from torch.utils.data import Dataset
import numpy as np
import torch
from torch.utils.data.distributed import DistributedSampler
import os
from torch.utils.data.dataloader import DataLoader


import pickle
import json
import numpy as np


class _RepeatSampler(object):
    """ Sampler that repeats forever.

    Args:
        sampler (Sampler)
    """

    def __init__(self, sampler):
        self.sampler = sampler

    def __iter__(self):
        while True:
            yield from iter(self.sampler)

class MultiEpochDataLoader(torch.utils.data.dataloader.DataLoader):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        object.__setattr__(self, 'batch_sampler', _RepeatSampler(self.batch_sampler))
        self.iterator = super().__iter__()

    def __len__(self):
        return len(self.batch_sampler.sampler)

    def __iter__(self):
        for i in range(len(self)):
            yield next(self.iterator)


class PointCloudDataset(Dataset):
    def __init__(self, data_dir, cls_names, cloud_name=('Bronchus','Artery'), trainvaltest='train',
    num_samples=-1, classwise_sample=True, num_cloud_samples=-1, skel_dir=None, json_file_name=None,
    transform=None, fps_mu=False
                 ):

        self.trainvaltest = trainvaltest
        self.data_dir = data_dir
        self.skel_dir = skel_dir
        self.json_file_name = json_file_name
        self.fps_mu = fps_mu


        with open(os.path.join(self.data_dir,f"{self.json_file_name}.json"), 'r') as f:
            self.file_names = json.load(f)[self.trainvaltest]

        self.cloud_name = cloud_name
        self.cls_names = cls_names
        self.num_samples=num_samples
        self.num_cloud_samples=num_cloud_samples
        self.classwise_sample = classwise_sample
        self.transform = transform
        
        self._load_data_to_array = self._load_data_from_npy_to_array
        self.skel_data = self._prepare_skel_mu_idx() if self.fps_mu else None


    def __len__(self):
        return len(self.file_names)

    def _prepare_skel_mu_idx(self):
        if not self.fps_mu:
            return {}
        skel_data = {}

        for fname in self.file_names:
            data = {}
            data['mu_loc'] = {}
            basename = os.path.splitext(fname)[0]
            for c_name in self.cloud_name:
                path = os.path.join(self.skel_dir, "all", c_name, f"{basename}.pkl")
                with open(path, "rb") as f:
                    skel_dict = pickle.load(f)
                    input_arr = skel_dict['skel_pc'] / skel_dict['arr_size'] - 0.5
                    data[c_name] = input_arr
                    mu_list = []
                    if self.fps_mu:
                        mu_list = mu_list + skel_dict['fps']
                    data['mu_loc'][c_name] = np.array(list(set(mu_list)))
            skel_data[fname] = data

        return skel_data

    @staticmethod
    def voxel_to_pc(arr, unnorm=False):
        pc_input = np.nonzero(arr)
        unnorm_pc_input = np.stack(pc_input, axis=1)
        norm_pc_input = [idx/length-0.5 for idx, length in zip(pc_input, arr.shape)] # Normalize
        if unnorm:
            return np.stack(norm_pc_input, axis=1), unnorm_pc_input
        return np.stack(norm_pc_input, axis=1)
    

    def __getitem__(self, idx):
        data = {}
        fname = self.file_names[idx]
        data["fname"]=fname

        if self.fps_mu:
            data['mu_loc'] = {}
            if self.skel_data is not None:
                data.update(self.skel_data[fname])
       
        for c_name in self.cloud_name:
            if (self.skel_data is None):
                basename = os.path.splitext(fname)[0]
                path = os.path.join(self.skel_dir, "all", c_name, f"{basename}.pkl")
                with open(path, "rb") as f:
                    skel_dict = pickle.load(f)
                    input_arr = skel_dict['skel_pc'] / skel_dict['arr_size'] - 0.5
                    data[c_name] = input_arr
                    if self.fps_mu:
                        mu_list = skel_dict['fps']
                        data['mu_loc'][c_name] = list(set(mu_list))

        
        cls_phi_list = []
        min_box = np.array([+0.5, +0.5, +0.5])
        max_box = np.array([-0.5, -0.5, -0.5])

        for lbl_idx, multi_tags in enumerate(self.cls_names):
            lbl = self._load_data_to_array(multi_tags, fname)
            assert (lbl.max() <= 1.0)
            lbl = self.voxel_to_pc(lbl)

            min_box = np.min(np.stack([lbl.min(axis=0), min_box], axis=-1), axis=-1)
            max_box = np.max(np.stack([lbl.max(axis=0), max_box], axis=-1), axis=-1)
            
            cls_phi_list.append(len(lbl))
            if self.classwise_sample and self.num_samples > 0:
                lbl_idx = np.random.choice(len(lbl), self.num_samples, replace=False)
                lbl = lbl[lbl_idx]
            data[multi_tags] = lbl
        data['cls_phi'] = np.array(cls_phi_list) / sum(cls_phi_list)


        target = np.concatenate([data[tag] for tag in self.cls_names], axis=0)
        label = np.concatenate([np.ones(len(data[tag]))*idx for idx, tag in enumerate(self.cls_names)], axis=0)

        if self.num_samples > 0 and (not self.classwise_sample):
            selected_indices = np.random.choice(len(target), self.num_samples, replace=False)
            data['target'] = target[selected_indices]
            data['label'] = label[selected_indices]
        else:
            data['target'] = target
            data['label'] = label
        
        if self.transform is not None:
            data = self.transform(data)

        return data

    def _check_data_existence(self):
        for filename in self.file_names:
            for tag in [*self.cls_names]:
                root = self.data_dir
                lbl_path = os.path.join(root, tag, filename)
                if not os.path.isfile(lbl_path):
                    raise ValueError(f"Invalid path: {lbl_path}")

    def _load_data_from_npy_to_array(self, tag, fname):
        root = self.data_dir 
        data_path = os.path.join(root, 'all',tag, fname)
        return np.load(data_path).astype(np.float32) # TODO: check overflow for 'img'


    @staticmethod
    def get_dataloader(dataset, batch_size, shuffle=False, num_workers=0, ddp=False, ddp_train=False, multi_iter=True, collate_fn=None):
        if ddp:
            drop_last = ddp_train
            sampler = DistributedSampler(dataset, shuffle=shuffle, drop_last=drop_last)
            shuffle=False
        else:
            sampler = None
            if ddp_train:
                raise ValueError("No ddp_train mode without activating ddp")

        if not multi_iter:
            return DataLoader(dataset, batch_size, shuffle, \
                num_workers=num_workers, \
                sampler=sampler,
                persistent_workers=False,
                prefetch_factor=2,
                collate_fn=collate_fn
                )
        else:
            return MultiEpochDataLoader(dataset, batch_size, shuffle, \
                num_workers=num_workers, \
                sampler=sampler,
                persistent_workers=False, 
                prefetch_factor=2,
                collate_fn=collate_fn
                )


class PointCloudInferDataset(PointCloudDataset):
    def __getitem__(self, idx):
        # assert (not self.classwise_sample)
        assert(self.num_samples <= 0)
        data = {}
        fname = self.file_names[idx]

        if self.fps_mu:
            data['mu_loc'] = {}

        for c_name in self.cloud_name:
            basename = os.path.splitext(fname)[0]
            path = os.path.join(self.skel_dir, "all", c_name, f"{basename}.pkl")
            with open(path, "rb") as f:
                skel_dict = pickle.load(f)
                input_arr = skel_dict['skel_pc'] / skel_dict['arr_size'] - 0.5
                data[c_name] = input_arr
                if self.fps_mu:
                    mu_list = skel_dict['fps']
                    data['mu_loc'][c_name] = np.array(list(set(mu_list)))

        tgt = None
        lbl_unnorm_list = []


        cls_phi_list = []
        min_box = np.array([+0.5, +0.5, +0.5])
        max_box = np.array([-0.5, -0.5, -0.5])

        for lbl_idx, multi_tags in enumerate(self.cls_names):
            lbl = self._load_data_to_array(multi_tags, fname)
            if tgt is None:
                tgt = np.zeros_like(lbl)
            lbl = lbl * (tgt==0)
            tgt = tgt + lbl * (lbl_idx+1)

            assert (lbl.max() <= 1.0)
            lbl, label_unnorm = self.voxel_to_pc(lbl, unnorm=True)
            min_box = np.min(np.stack([lbl.min(axis=0), min_box], axis=-1), axis=-1)
            max_box = np.max(np.stack([lbl.max(axis=0), max_box], axis=-1), axis=-1)
            cls_phi_list.append(len(lbl))
            lbl_unnorm_list.append(label_unnorm)
            data[multi_tags] = lbl
        data['label'] = tgt
        data['label_pc'] = np.concatenate([np.ones(len(data[c])) * (i) for i, c in enumerate(self.cls_names)], axis=0)
        data['cls_phi'] = np.array(cls_phi_list) / sum(cls_phi_list)

        target = np.concatenate([data[tag] for tag in self.cls_names], axis=0)
        target_unnorm = np.concatenate(lbl_unnorm_list, axis=0)
        data['target'] = target
        data['target_unnorm'] = target_unnorm

        if self.transform is not None:
            data = self.transform(data)
        return data


class PointEvaluateDataset(Dataset):
    def __init__(self, gm_element, target, inf_batch_size):
        self.gm_element = gm_element
        self.target = target
        self.inf_batch_size = inf_batch_size

        self.pad_target = self.pad_target(target, inf_batch_size)

    def __len__(self):
        return (self.target.shape[0] + self.inf_batch_size - 1) // self.inf_batch_size

    def pad_target(self, target, inf_batch_size, pad_value = -np.inf):

        len_pad = len(self) * inf_batch_size - target.shape[0]
        pad = torch.ones(len_pad, 3) * pad_value
        pad = pad.to(torch.float32)
        pad_target = torch.cat([target, pad], dim=0)
        return pad_target


    def __getitem__(self, idx):
        start = idx*self.inf_batch_size
        end = (idx+1)*self.inf_batch_size
        target = self.pad_target[start:end]

        if idx >= len(self):
            raise IndexError("Index out of range")

        if self.gm_element is None:
            return target

        if len(self.gm_element) == 3:
            mu, phi, eigen = self.gm_element
            return target, mu, phi, eigen
        else:
            mu, p, phi, eigen = self.gm_element
            return target, mu, p, phi, eigen
