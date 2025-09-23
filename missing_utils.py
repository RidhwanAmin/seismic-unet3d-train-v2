"""Copyright China University of Petroleum East China, Yimin Dou, Kewen Li

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License."""


import torch
import matplotlib.pyplot as plt
import numpy as np
import os
import random

np.random.seed(2022)


def continue_show_slice(curr_slice, size, show_slice):
    if show_slice is None: return False
    if show_slice < 0: show_slice = show_slice + size
    if curr_slice == show_slice:
        return True
    else:
        return False


def discrete_missing(data, proportions=(0.75, 0.75, 0.75), directions=('iline', 'xline', 'tline'),
                     mask=None, show_slices=(None, None, None), random_seed=2022):
    assert len(proportions) == len(directions) == len(show_slices)
    assert set(directions).issubset({'iline', 'xline', 'tline'})
    random.seed(random_seed)
    d_dict = dict(zip(directions, proportions))
    d_show_slice = dict(zip(directions, show_slices))
    if mask is None: mask = np.ones_like(data)
    size = data.shape
    for direction in directions:
        proportion = d_dict[direction]
        show_slice = d_show_slice[direction]
        print(f'{direction} random discrete missing proportion: {proportion * 100}%')
        if direction == 'iline':
            sample = random.sample(range(1, size[2]), int((size[2] - 1) * proportion))
            for i in sample:
                if continue_show_slice(i, size[2], show_slice): continue
                mask[:, :, i] = 0
        elif direction == 'xline':
            sample = random.sample(range(1, size[1]), int((size[1] - 1) * proportion))
            for i in sample:
                if continue_show_slice(i, size[1], show_slice): continue
                mask[:, i, :] = 0
        else:
            sample = random.sample(range(1, size[0]), int((size[0] - 1) * proportion))
            for i in sample:
                if continue_show_slice(i, size[0], show_slice): continue
                mask[i, :, :] = 0
    return mask


def continuous_missing(data, num_traces=(50, 50, 50), directions=('iline', 'xline', 'tline'),
                       start_missing=(20, 20, 20), mask=None):
    assert len(num_traces) == len(directions)
    assert len(num_traces) == len(start_missing)
    assert set(directions).issubset({'iline', 'xline', 'tline'})
    if mask == None: mask = np.ones_like(data)
    size = data.shape
    start_dict = dict(zip(directions, start_missing))
    traces_dict = dict(zip(directions, num_traces))
    for direction in directions:
        start = start_dict[direction]
        trace = traces_dict[direction]
        print(f'{direction} continuous missing traces: {trace}, missing start trace {start}')
        if direction == 'iline':
            assert start < size[2]
            mask[:, :, start:start + trace] = 0
        elif direction == 'xline':
            assert start < size[1]
            mask[:, start:start + trace, :] = 0
        else:
            assert start < size[0]
            mask[start:start + trace, :, :] = 0
    return mask


def normalization(data):
    _range = np.max(data) - np.min(data)
    return (data - np.min(data)) / _range


def normalization_tensor(data):
    _range = torch.max(data) - torch.min(data)
    return (data - torch.min(data)) / _range


def z_score_clip(data):
    z = (data - np.mean(data)) / np.std(data)
    return normalization(np.clip(z, a_min=-3.8, a_max=3.8))


def prediction(model, data, device):
    model.eval()
    data = normalization(data)
    m1, m2, m3 = data.shape
    c1 = (np.ceil(m1 / 16) * 16).astype(np.int)
    c2 = (np.ceil(m2 / 16) * 16).astype(np.int)
    c3 = (np.ceil(m3 / 16) * 16).astype(np.int)
    input_tensor = np.zeros((c1, c2, c3), dtype=np.float32) + 0.5
    input_tensor[:m1, :m2, :m3] = data
    input_tensor = torch.from_numpy(input_tensor)[None, None, :, :, :].to(device)
    if device.type == 'cpu':
        input_tensor = input_tensor.float()
    else:
        input_tensor = input_tensor.half()
    with torch.no_grad():
        result = model(input_tensor).cpu().numpy()[0, 0, :m1, :m2, :m3]
    return result.astype(np.float32)


def get_pseudo_color_img(org_slice, masked_slice, filled_slices):
    org_slice = plt.get_cmap('seismic')(org_slice)[:, :, :-1]
    masked_slice = plt.get_cmap('seismic')(masked_slice)[:, :, :-1]
    filled_slices = plt.get_cmap('seismic')(filled_slices)[:, :, :-1]
    return org_slice, masked_slice, filled_slices


def calculate_missing_ratio(mask):
    nomasked = np.sum((mask == 1).astype(np.float32))
    masked = np.sum((mask == 0).astype(np.float32))
    return masked / (nomasked + masked)


def load_mask_list(data):
    proportions = [0.1, 0.2, 0.3, 0.4]
    directions = ['iline', 'xline']
    # Squeeze the data to remove batch and channel dimensions if present
    if len(data.shape) == 5:
        data = data.squeeze()  # Remove dimensions of size 1
    elif len(data.shape) == 4:
        data = data.squeeze(0)  # Remove batch dimension
    
    # Now data should be [depth, height, width] = [1009, 64, 64]
    print(f"Data shape after squeezing: {data.shape}")
    # iline corresponds to data.shape[2] (width/crossline), xline corresponds to data.shape[1] (height/inline)
    dim_dict = {'iline': data.shape[2], 'xline': data.shape[1]}  # both should be 64
    print(f"dim_dict: {dim_dict}")

    for mask_type in ['discrete', 'continuous']:
        for direction in directions:
            for p in proportions:
                if mask_type == 'discrete':
                    if direction == 'iline':
                        show_slices = (16,)
                        proportions = (p,)
                    elif direction == 'xline':
                        show_slices = (16,)
                        proportions = (p,)
                    mask = discrete_missing(data, proportions=proportions, directions=(direction,), show_slices=show_slices)
                else:
                    num_traces = int(dim_dict[direction] * p)
                    start_missing = 2
                    mask = continuous_missing(data, num_traces=(num_traces,), directions=(direction,), start_missing=(start_missing,))
                yield mask, mask_type, direction, p


def evaluate_model_on_masks (model, test_loader, device):
    import torch
    import numpy as np
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    from sklearn.metrics import mean_squared_error

    model.eval()
    
    metrics = []

    with torch.no_grad():
        for batch_idx, (_, _, ground_truth) in enumerate(test_loader):
            masks_configs = []
            y_tensor = ground_truth.detach().to(device)
            masks_configs.extend(load_mask_list(ground_truth.detach().cpu().numpy()))
            for masks_config in masks_configs:
                mask, mask_type, direction, p = masks_config
                mask_tensor = torch.from_numpy(mask).float().to(device)
                masked_seis = y_tensor * mask_tensor
                
                model = model.to(device)
                y_pred  = model(masked_seis)  # Warm-up pass
                test_loader
                y = y_tensor.cpu().numpy().squeeze()
                y_pred = y_pred.cpu().numpy().squeeze()
                masked_seis = masked_seis.cpu().numpy().squeeze()

                mse = mean_squared_error(y.flatten(), y_pred.flatten())
                nrmse = np.sqrt(mse) / (np.max(y) - np.min(y))
                psnr = peak_signal_noise_ratio(y, y_pred, data_range=y.max() - y.min())
                ssim = structural_similarity(
                    y, y_pred, channel_axis=-1, data_range=y.max() - y.min()
                )

                result = {
                    "mask_type": mask_type, "direction": direction, "proportion": p, "MSE": mse, "NRMSE": nrmse, "PSNR": psnr, "SSIM": ssim
                }

                metrics.append(result)

                fig, axs = plt.subplots(1, 3, figsize=(15, 15))
         
                axs[0].imshow(masked_seis[:,:,16], cmap='seismic', aspect='auto')
                axs[0].set_title("Masked Image")
                axs[1].imshow(y_pred[:,:,16], cmap='seismic', aspect='auto')
                axs[1].set_title("Predicted")
                axs[2].imshow(y[:,:,16], cmap='seismic', aspect='auto')
                axs[2].set_title("Ground Truth")
                plt.show()

    
    import pandas as pd
    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(f'test_evaluation.csv')

    return metrics_df


if __name__=='__main__':
    #mask = discrete_missing(np.random.normal(size = (192, 64, 240)), proportions=(0.5,), directions=('iline',), show_slices=(-16,))
    mask = continuous_missing(np.random.normal(size = (192, 64, 240)), num_traces=(40,), directions=('iline',), start_missing=(100,))