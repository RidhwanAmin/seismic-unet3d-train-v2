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
    proportions = [0.25, 0.35, 0.45]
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
                        show_slices = (-2,)
                        prop_tuple = (p,)
                    elif direction == 'xline':
                        show_slices = (-2,)
                        prop_tuple = (p,)
                    mask = discrete_missing(data, proportions=prop_tuple, directions=(direction,), show_slices=show_slices)
                else:
                    num_traces = int(dim_dict[direction] * p)
                    start_missing = 2
                    mask = continuous_missing(data, num_traces=(num_traces,), directions=(direction,), start_missing=(start_missing,))
                yield mask, mask_type, direction, p


def evaluate_model_on_masks (model, test_loader, device, denormalize=True, verbose=True):
    import torch
    import numpy as np
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    from sklearn.metrics import mean_squared_error

    # Create output directory
    output_dir = "validation_test_plot"
    os.makedirs(output_dir, exist_ok=True)

    model.eval()
    
    metrics = []
    metrics_1 = []

    with torch.no_grad():
        # Try to find a transformer to denormalize outputs (only if denormalize=True):
        transformer = None
        if denormalize:
            # if hasattr(model, 'transformer') and getattr(model, 'transformer') is not None:
            #     transformer = model.transformer
            #     if verbose: print(f"Using transformer from model: {type(transformer)}")
            # elif hasattr(test_loader, 'dataset') and hasattr(test_loader.dataset, 'transformer'):
            transformer = test_loader.dataset.transformer
            if verbose: print(f"Using transformer from dataset: {type(transformer)}")
            # else:
            #     if verbose: print("No transformer found on model or dataset - results will remain in normalized space")
        i = 0
        for batch_idx, (_, norm_seis, gt) in enumerate(test_loader):
            i += 1
            masks_configs = []
            y_tensor = norm_seis.detach().to(device)
            gt = gt.detach().cpu().numpy()
            masks_configs.extend(load_mask_list(norm_seis.detach().cpu().numpy()))
            for masks_config in masks_configs:
                
                mask, mask_type, direction, p = masks_config
                mask_tensor = torch.from_numpy(mask).float().to(device)
                masked_seis = y_tensor * mask_tensor
                
                model = model.to(device)
                y_pred  = model(masked_seis)  # model output (torch.Tensor)

                # If a transformer is requested and available/fitted, try to denormalize tensors
                if denormalize and transformer is not None and getattr(transformer, 'scaler_fitted', False):
                    try:
                        # Optionally print normalized ranges
                        if verbose:
                            print(f"Normalized ranges before denorm - y: [{y_tensor.min():.6f}, {y_tensor.max():.6f}], pred: [{y_pred.min():.6f}, {y_pred.max():.6f}]")

                        # transformer.denormalize expects torch tensors (the transform class used in this repo supports this)
                        y_den_t = transformer.denormalize(y_tensor)
                        y_pred_den_t = transformer.denormalize(y_pred)
                        masked_den_t = transformer.denormalize(masked_seis)

                        # Optionally print denormalized ranges
                        if verbose:
                            #print(f"Denormalized ranges - y: [{y_den_t.min():.6f}, {y_den_t.max():.6f}], pred: [{y_pred_den_t.min():.6f}, {y_pred_den_t.max():.6f}]")
                            print(f" Ground truth real values , y: [{gt.min():.6f}, {gt.max():.6f}], Denormalized ranges - pred: [{y_pred_den_t.min():.6f}, {y_pred_den_t.max():.6f}]")

                        # Convert tensors to numpy for metric calculations
                        y = y_tensor.detach().cpu().numpy().squeeze()
                        y_pred = y_pred.detach().cpu().numpy().squeeze()

                        # denormalized versions
                        y_den_np = y_den_t.detach().cpu().numpy().squeeze()
                        y_pred_den_np = y_pred_den_t.detach().cpu().numpy().squeeze()
                        masked_den_np = masked_den_t.detach().cpu().numpy().squeeze()

                        # convert ground truth to numpy as well
                        gt = gt.squeeze()
                        denorm_ok = True
                    except Exception as e:
                        print(f"⚠️  Denormalization failed: {e} - falling back to normalized data for metrics")
                        y = y_tensor.cpu().numpy().squeeze()
                        y_pred = y_pred.cpu().numpy().squeeze()
                        masked_seis = masked_seis.cpu().numpy().squeeze()
                        gt = gt.squeeze()
                        denorm_ok = False
                else:
                    # No transformer available or not fitted - use normalized data
                    y = y_tensor.cpu().numpy().squeeze()
                    y_pred = y_pred.cpu().numpy().squeeze()
                    masked_seis = masked_seis.cpu().numpy().squeeze()
                    gt = gt.squeeze()
                    denorm_ok = False

                mse = mean_squared_error(y.flatten(), y_pred.flatten())
                nrmse = np.sqrt(mse) / (np.max(y) - np.min(y))
                psnr = peak_signal_noise_ratio(y, y_pred, data_range=y.max() - y.min())
                ssim = structural_similarity(
                    y, y_pred, channel_axis=-1, data_range=y.max() - y.min()
                )

                result = {
                    "mask_type": mask_type, "direction": direction, "proportion": p, "MSE": mse, "NRMSE": nrmse, "PSNR": psnr, "SSIM": ssim
                }
                
                if denorm_ok:
                    mse_1 = mean_squared_error(gt.flatten(), y_pred_den_np.flatten())
                    #nrmse_1 = np.sqrt(mse_1) / (np.max(gt) - np.min(gt))
                    psnr_1 = peak_signal_noise_ratio(gt, y_pred_den_np, data_range=np.max(gt) - np.min(gt))
                    ssim_1 = structural_similarity(
                        gt, y_pred_den_np, channel_axis=-1, data_range=np.max(gt) - np.min(gt)
                    )
                else:
                    mse_1 = np.nan
                    #nrmse_1 = np.nan
                    psnr_1 = np.nan
                    ssim_1 = np.nan

                result_1 = {
                    "mask_type": mask_type, "direction": direction, "proportion": p, "MSE": mse, "NRMSE": nrmse, "PSNR": psnr, "SSIM": ssim,
                    "MSE_1": mse_1, "PSNR_1": psnr_1, "SSIM_1": ssim_1
                }

                

                metrics.append(result)
                metrics_1.append(result_1)

                fig, axs = plt.subplots(1, 3, figsize=(15, 15))

                if direction == 'xline' : 
                    if denorm_ok:
                        axs[0].imshow(masked_den_np[:,:,0], cmap='seismic', aspect='auto')
                        axs[1].imshow(y_pred_den_np[:,:,0], cmap='seismic', aspect='auto')
                    else:
                        axs[0].imshow(masked_seis[:,:,0], cmap='seismic', aspect='auto')
                        axs[1].imshow(y_pred[:,:,0], cmap='seismic', aspect='auto')
                    axs[0].set_title("Masked Image")
                    axs[1].set_title("Predicted")
                    axs[2].imshow(gt[:,:,0], cmap='seismic', aspect='auto')
                    axs[2].set_title("Ground Truth")
                    # Save the image with a descriptive filename
                    filename = f"Visualization-{mask_type}-{direction}-{p*100}%missing_{i}.png"
                    filepath = os.path.join(output_dir, filename)
                    plt.savefig(filepath, dpi=300, bbox_inches='tight')
                if direction == 'iline' : 
                    if denorm_ok:
                        axs[0].imshow(masked_den_np[:,0,:], cmap='seismic', aspect='auto')
                        axs[1].imshow(y_pred_den_np[:,0,:], cmap='seismic', aspect='auto')
                    else:
                        axs[0].imshow(masked_seis[:,0,:], cmap='seismic', aspect='auto')
                        axs[1].imshow(y_pred[:,0,:], cmap='seismic', aspect='auto')
                    axs[0].set_title("Masked Image")
                    axs[1].set_title("Predicted")
                    axs[2].imshow(gt[:,0,:], cmap='seismic', aspect='auto')
                    axs[2].set_title("Ground Truth")
                    # Save the image with a descriptive filename
                    filename = f"Visualization-{mask_type}-{direction}-{p*100}%missing_{i}.png"
                    filepath = os.path.join(output_dir, filename)
                    plt.savefig(filepath, dpi=300, bbox_inches='tight')

                
                #plt.show()

                

                

    
    import pandas as pd
    metrics_df = pd.DataFrame(metrics)
    filepath_1 = os.path.join(output_dir, f'test_evaluation_normalized.csv')
    metrics_df.to_csv(filepath_1)

    metrics_df_1 = pd.DataFrame(metrics_1)
    filepath_2 = os.path.join(output_dir, f'test_evaluation_denormalized.csv')
    metrics_df_1.to_csv(filepath_2)

    return metrics_df, metrics_df_1


if __name__=='__main__':
    pass
    #mask = discrete_missing(np.random.normal(size = (192, 64, 240)), proportions=(0.5,), directions=('iline',), show_slices=(-16,))
    #mask = continuous_missing(np.random.normal(size = (192, 64, 240)), num_traces=(40,), directions=('iline',), start_missing=(100,))