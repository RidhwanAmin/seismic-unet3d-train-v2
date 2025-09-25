from torchvision.transforms import functional as visF
import numpy as np 
import random 
import torch
from torch.nn import functional as F

def randomCrop(data, size=(1009, 64, 64)):
    if torch.is_tensor(data):
        shape = torch.tensor(data.shape)
    else:
        shape = np.array(data.shape)
    
    size = torch.tensor(size) if torch.is_tensor(data) else np.array(size)
    lim = shape - size
    
    # Handle cases where data is smaller than crop size
    if torch.is_tensor(data):
        if (lim < 0).any():
            print(f"Warning: Data shape {data.shape} is smaller than crop size {size.tolist()}")
            return data  # Return as is if smaller
        w = random.randint(0, lim[0].item())
        h = random.randint(0, lim[1].item())
        c = random.randint(0, lim[2].item())
    else:
        if (lim < 0).any():
            print(f"Warning: Data shape {data.shape} is smaller than crop size {size}")
            return data  # Return as is if smaller
        w = random.randint(0, lim[0])
        h = random.randint(0, lim[1])
        c = random.randint(0, lim[2])
    
    return data[w:w + size[0], h:h + size[1], c:c + size[2]]



def normalization(data):
    _range = np.max(data) - np.min(data)
    return (data - np.min(data)) / (_range+0.00001)

def z_score_clip(data, clp_s):
    z = (data - np.mean(data)) / np.std(data)
    return normalization(np.clip(z, a_min=-clp_s, a_max=clp_s))


def RandomNoise(seismic):
    if random.random() < 0.15:  return seismic
    s_max, s_min = torch.max(seismic), torch.min(seismic)
    scale = random.random() * (s_max - s_min) * 0.05
    noise = torch.normal(mean=0.0, std=scale, size=seismic.shape)
    if random.randint(0, 1):
        sigma = random.randint(1, 3)
        noise = visF.gaussian_blur(noise, kernel_size=sigma * 2 + 1, sigma=sigma)
    seismic = seismic + noise
    seismic = torch.clip(seismic, min=s_min, max=s_max)
    return seismic


def RandomHorizontalFlipCoord(seismic, p=0.5):
    if random.random() < p:
        return visF.hflip(seismic)
    return seismic

def RandomVerticalFlipCoord(seismic, p=0.5):
    if random.random() < p:
        return visF.vflip(seismic)
    return seismic

def RandomRotateCoord(seismic, p=0.5):
    if random.random() < p:
        return seismic.permute((0, 1, 3, 2))
    return seismic

from sklearn.preprocessing import MinMaxScaler
import pickle

    
class transform_seis: 
    def __init__(self):
        self.train_datashape = np.array([1009, 64, 64], dtype=np.int32)
        self.scaler = MinMaxScaler()
        self.scaler_fitted = False
        
    def normalize(self, seis):
        """
        Normalize seismic data using sklearn MinMaxScaler
        Args:
            seis: PyTorch tensor of any shape
        Returns:
            normalized PyTorch tensor (values in range [0, 1])
        """
        # Convert to numpy for sklearn processing
        was_tensor = torch.is_tensor(seis)
        if was_tensor:
            device = seis.device
            dtype = seis.dtype
            seis_np = seis.detach().cpu().numpy()
        else:
            seis_np = seis
            
        # Store original shape and flatten all data
        original_shape = seis_np.shape
        # Flatten completely for MinMaxScaler - treat all values as one feature set
        seis_flattened = seis_np.flatten().reshape(-1, 1)
        
        if not self.scaler_fitted:
            # Fit the scaler on the first data sample
            self.scaler.fit(seis_flattened)
            self.scaler_fitted = True
            print(f"🔧 Initialized MinMaxScaler on seismic data:")
            print(f"   Original data range: [{seis_np.min():.3f}, {seis_np.max():.3f}]")
            print(f"   Data shape: {original_shape}")
            print(f"   Scaler will transform to range: [0.0, 1.0]")
        
        # Transform the data
        normalized_flattened = self.scaler.transform(seis_flattened)
        # Reshape back to original shape
        normalized_np = normalized_flattened.reshape(original_shape)
        
        # Convert back to PyTorch tensor if input was tensor
        if was_tensor:
            normalized = torch.from_numpy(normalized_np).to(device).to(dtype)
        else:
            normalized = normalized_np
            
        return normalized
    
    def denormalize(self, seis):
        """
        Denormalize seismic data using sklearn MinMaxScaler inverse transform
        Args:
            seis: PyTorch tensor of normalized data
        Returns:
            denormalized PyTorch tensor in original scale
        """
        if not self.scaler_fitted:
            print("Warning: Scaler not fitted. Cannot denormalize data.")
            return seis
            
        # Convert to numpy for sklearn processing
        was_tensor = torch.is_tensor(seis)
        if was_tensor:
            device = seis.device
            dtype = seis.dtype
            seis_np = seis.detach().cpu().numpy()
        else:
            seis_np = seis
            
        # Flatten the data for MinMaxScaler
        original_shape = seis_np.shape
        seis_flattened = seis_np.flatten().reshape(-1, 1)
        
        # Inverse transform
        denormalized_flattened = self.scaler.inverse_transform(seis_flattened)
        # Reshape back to original shape
        denormalized_np = denormalized_flattened.reshape(original_shape)
        
        # Convert back to PyTorch tensor if input was tensor
        if was_tensor:
            denormalized = torch.from_numpy(denormalized_np).to(device).to(dtype)
        else:
            denormalized = denormalized_np
            
        return denormalized

    def rescale(self, seis):
        if not (self.train_datashape == np.array(seis.shape)).all():
            seis_shape = np.clip(np.array(seis.shape), a_min=np.min(self.train_datashape), a_max=np.inf).astype(np.int32)
            if not (seis_shape == np.array(seis.shape)).all():
                seis = F.interpolate(seis[None, None], size=seis_shape.tolist(), mode='trilinear', align_corners=True)[
                    0, 0]
            seis = randomCrop(seis, self.train_datashape)

        if random.randint(0, 3) == 0:
            # Ensure scaled dimensions are always >= crop size
            min_scale = self.train_datashape
            scale1 = random.randint(min_scale[0], min_scale[0] + 200)  # 1000 to 1200
            scale2 = random.randint(min_scale[1], min_scale[1] + 64)   # 64 to 128
            scale3 = random.randint(min_scale[2], min_scale[2] + 64)   # 64 to 128
            seis = F.interpolate(seis[None, None], (scale1, scale2, scale3), mode='trilinear', align_corners=True)[0, 0]
            seis = randomCrop(seis, self.train_datashape)
        seis = seis[None]
        seis = RandomVerticalFlipCoord(seis)
        seis = RandomRotateCoord(seis)
        return seis