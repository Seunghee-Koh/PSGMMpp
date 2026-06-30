from scipy.spatial.transform import Rotation as R
import numpy as np

class RandomRotation:
    def __init__(self, rotation_range=(-5, 5), keys=None):
        self.rotation_range = rotation_range
        self.rotation = None
        self.keys = keys

    def __call__(self, sample):
        rotation = self._generate_rotation()

        for key in self.keys:
            sample[key] = rotation.apply(sample[key]) 

        return sample

    def _generate_rotation(self):
        rot_x = np.random.uniform(self.rotation_range[0], self.rotation_range[1])
        rot_y = np.random.uniform(self.rotation_range[0], self.rotation_range[1])
        rot_z = np.random.uniform(self.rotation_range[0], self.rotation_range[1])
        rotation = R.from_euler('xyz', [rot_x, rot_y, rot_z], degrees=True)
        return rotation

class AxisScaling:
    def __init__(self, scaling_range=(0.9, 1.1), keys=None, upper_bound=0.5):
        self.scaling_range = scaling_range
        self.keys = keys
        self.upper_bound = upper_bound

    def __call__(self, sample):
        max_scale_factor = np.zeros(3) + 1e-6
        for key in self.keys:
            max_scale_factor = np.maximum(max_scale_factor, np.abs(sample[key]).max(axis=0))
        max_scale_factor = np.minimum(np.ones(3) * self.scaling_range[1], self.upper_bound/max_scale_factor)

        scale_factor = np.random.uniform(np.ones(3)*self.scaling_range[0], max_scale_factor)

        for key in self.keys:
            sample[key] *= scale_factor

        return sample



class Normalize:
    def __init__(self, range=(-0.5, 0.5), keys=None):
        self.range = range
        self.keys = keys

    def __call__(self, sample):


        max_arr = np.ones(3) * self.range[0]
        min_arr = np.ones(3) * self.range[1]
        for key in self.keys:
            max_arr = np.maximum(max_arr, sample[key].max(axis=0))
            min_arr = np.minimum(min_arr, sample[key].min(axis=0))


        need_normalization = np.any(min_arr < self.range[0]) or np.any(max_arr > self.range[1])

        if need_normalization:
            for key in self.keys:
                sample[key] = (sample[key] - min_arr) / (max_arr - min_arr) * (self.range[1] - self.range[0]) + self.range[0]

        return sample

class EncodeModality:
    def __init__(self, keys, out_key="input"):
        self.keys = keys
        self.out_key = out_key

    def __call__(self, sample):
        input_list = []
        for i, key in enumerate(self.keys):
            orig_data = sample[key]  # shape: (N, 3)
            
            one_hot = np.zeros((orig_data.shape[0], len(self.keys)))  # shape: (N, num_keys)
            one_hot[:, i] = 1 

            combined_data = np.concatenate((orig_data, one_hot), axis=1)  # shape: (N, 3 + num_keys)

            input_list.append(combined_data)

        final_input = np.concatenate(input_list, axis=0)  # shape: (N, len(self.keys) * (3 + num_keys))

        sample[self.out_key] = final_input
        return sample


class ConcatBifurcation:
    def __init__(self, key, cls_name, out_key="mu_idx"):
        self.key = key
        self.cls_name = cls_name
        self.out_key = out_key
    
    def __call__(self, sample):
        cnt = 0
        data_list = []
        for k in self.cls_name:
            data = sample[self.key][k]
            data_list.append(data + cnt)
            cnt = cnt + len(sample[k])
        sample[self.out_key] = np.concatenate(data_list, axis=0)
        return sample

