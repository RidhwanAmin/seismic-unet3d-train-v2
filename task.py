import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from random import randint
import numpy as np
from PIL import Image
import random


def center_mask(shape):
    """
    Creates strip-like masks through central areas of the seismic volume.
    
    MASK TYPE: Central Strip Patterns
    SEISMIC EFFECT: Removes horizontal or vertical strips, or cross patterns
    
    What it does:
    - Two random paths:
      Path 1: Large strips (adaptive based on shape) - moderate masking
      Path 2: Small strips (1-30 pixels) with possible cross pattern
    - Fixed return logic to be consistent (always returns mask)
    
    Visual appearance in seismic:
    - Inline/Crossline: Straight lines or cross patterns missing data
    - Depth slices: Horizontal or vertical bands removed
    - Overall: Structured, geometric gaps in seismic data
    
    Args:
        shape: [batch, depth, height, width] - seismic volume dimensions
        
    Returns:
        mask: Binary mask where 1=keep data, 0=remove data
    """
    mask = np.ones(shape)
    
    # Get actual dimensions from shape
    height = shape[2]  # 64 for your dataset
    width = shape[3]   # 64 for your dataset

    if random.randint(0, 1):
        # Path 1: Large strips - adapt to actual dimensions
        # For 64x64, use 20-40 pixel strips instead of 75-125
        ty = np.random.randint(int(height * 0.3), int(height * 0.6))  # 20-38 for 64
        tx = np.random.randint(int(width * 0.3), int(width * 0.6))    # 20-38 for 64

        tyy = height - ty - 1
        txx = width - tx - 1

        bty = np.random.randint(0, max(1, tyy))
        btx = np.random.randint(0, max(1, txx))

        if random.randint(0, 1):
            mask[:, :, btx:btx + tx, :] = 0
        else:
            mask[:, :, :, bty:bty + ty] = 0
        return mask
    else:
        # Path 2: Small strips - limit to reasonable size for 64x64
        ty = np.random.randint(1, min(30, height // 2))
        tx = np.random.randint(1, min(30, width // 2))
        
        tyy = height - ty - 1
        txx = width - tx - 1
        
        bty = np.random.randint(0, max(1, tyy))
        btx = np.random.randint(0, max(1, txx))

        rand = random.randint(0, 2)
        if rand == 0:
            mask[:, :, btx:btx + tx, :] = 0
        elif rand == 1:
            mask[:, :, :, bty:bty + ty] = 0
        else:
            mask[:, :, btx:btx + tx, :] = 0
            mask[:, :, :, bty:bty + ty] = 0
        return mask  # Fixed: consistent return (removed 1-mask)



def mid_mask(shape):

    #t = np.random.randint(0, 6)
    t = np.random.randint(0, 3)

    mask = np.ones(shape)
    size = shape

    # Random target masked ratio between 40% and 80%
    target_ratio = random.uniform(0.4, 0.8)

    D, H, W = shape[1], shape[2], shape[3]

    # Helper to compute (head_count, tail_start) for a dimension given N and per-dim masked fraction f
    def head_tail_from_fraction(N, f):
        # head_count masks the first 'count' elements; tail_start masks from 'start' to end
        count = int(round(f * N))
        count = max(1, min(count, N - 1))
        start = N - count
        start = max(1, min(start, N - 1))
        return count, start

    # Determine number of affected dimensions for each pattern

    if t in (1, 2):
        k = 1
    elif t == 0:
        k = 2
    
    # Per-dimension masked fraction so product approximates target_ratio
    f_dim = target_ratio ** (1.0 / k)

    # Randomly choose direction (mask head or tail) per call
    dir_flag = random.randint(0, 1)  # 0 => head (:-n), 1 => tail (n:)

    # Precompute per-dimension counts/starts based on f_dim
    # x_count, x_start = head_tail_from_fraction(D, f_dim)
    y_count, y_start = head_tail_from_fraction(H, f_dim)
    z_count, z_start = head_tail_from_fraction(W, f_dim)

    # Adjust counts slightly to keep product within [0.4, 0.8]
    def dim_frac(N, count, start, tail):
        # fraction masked in this dimension depending on direction
        return (N - start) / N if tail else count / N

    # Attempt small adjustments (at most a few steps) to bring product into range
    for _ in range(3):
        #fx = dim_frac(D, x_count, x_start, dir_flag)
        fy = dim_frac(H, y_count, y_start, dir_flag)
        fz = dim_frac(W, z_count, z_start, dir_flag)
        # Determine how many dims are active for this pattern
        if t == 0:
            prod = fy * fz
        elif t == 1:
            prod = fz
        else:  # t == 2:
            prod = fy

        if 0.4 <= prod <= 0.8:
            break

        # Choose a dimension to adjust that is involved in this pattern
        dims = []
        

        if t in (0, 2):
            dims.append(('y', H))
        else :
        #if t in (0, 1):
            dims.append(('z', W))

        # Adjust the dimension with the largest capacity to change
        for name, N in sorted(dims, key=lambda d: d[1], reverse=True):
            if prod < 0.4:
                if name == 'y':
                    if dir_flag:
                        if y_start > 1:
                            y_start = max(1, y_start - 1)
                            break
                    else:
                        if y_count < H - 1:
                            y_count = min(H - 1, y_count + 1)
                            break
                else: 
                #if name == 'z':
                    if dir_flag:
                        if z_start > 1:
                            z_start = max(1, z_start - 1)
                            break
                    else:
                        if z_count < W - 1:
                            z_count = min(W - 1, z_count + 1)
                            break
            else:  # prod > 0.8
                if name == 'y':
                    if dir_flag:
                        if y_start < H - 1:
                            y_start = min(H - 1, y_start + 1)
                            break
                    else:
                        if y_count > 1:
                            y_count = max(1, y_count - 1)
                            break
                else: 
                #if name == 'z':
                    if dir_flag:
                        if z_start < W - 1:
                            z_start = min(W - 1, z_start + 1)
                            break
                    else:
                        if z_count > 1:
                            z_count = max(1, z_count - 1)
                            break

    if t == 0:
        # Height + Width
        if dir_flag:
            mask[:, :, y_start:, z_start:] = 0
        else:
            mask[:, :, :y_count, :z_count] = 0
    elif t == 1:
        # Width only
        if dir_flag:
            mask[:, :, :, z_start:] = 0
        else:
            mask[:, :, :, :z_count] = 0
    else:  # t == 2
        # Height only
        if dir_flag:
            mask[:, :, y_start:, :] = 0
        else:
            mask[:, :, :y_count, :] = 0
    return mask

def slices_mask(shape):
    """
    Creates slice-based masks by removing entire 2D slices.
    
    MASK TYPE: Missing Slices/Planes
    SEISMIC EFFECT: Removes complete 2D slices along different axes
    
    What it does:
    - Two main approaches:
      Approach 1: Remove random slices from 1-2 dimensions (50-95% of slices)
      Approach 2: Remove slices from ALL three dimensions (30-95% each)
    - Each removed slice eliminates an entire plane of seismic data
    
    Slice patterns:
    - Height slices: Remove entire inline sections
    - Width slices: Remove entire crossline sections  
    - Depth slices: Remove entire time/depth levels
    - Combined: Multiple slice types removed simultaneously
    
    Visual appearance in seismic:
    - Inline/Crossline: Complete missing lines/sections
    - Depth slices: Entire slices may be blank
    - Overall: Sparse, discontinuous seismic with missing planes
    
    Masking intensity: High (50-95% of slices removed)
    
    Args:
        shape: [batch, depth, height, width] - seismic volume dimensions
        
    Returns:
        mask: Binary mask where 1=keep data, 0=remove data
    """
    mask = np.ones(shape)
    size = shape
    if random.randint(0, 1):
        prop = random.randint(50, 95) / 100.
        # x = random.sample(range(0, size[1]), int((size[3]) * prop))
        y = random.sample(range(0, size[2]), int((size[2]) * prop))
        z = random.sample(range(0, size[3]), int((size[3]) * prop))
        rand = random.randint(0, 2)
        if rand == 0:
            for i in z: mask[:, :, :, i] = 0
        elif rand == 1:
            for i in y: mask[:, :, i, :] = 0
        else:
            for i in y: mask[:, :, i, :] = 0
            for i in z: mask[:, :, :, i] = 0
        return mask
    else:
        prop = random.randint(30, 95) / 100.
        #x = random.sample(range(0, size[1]), int((size[1]) * prop))
        y = random.sample(range(0, size[2]), int((size[2]) * prop))
        z = random.sample(range(0, size[3]), int((size[3]) * prop))

        # for i in x: mask[:, i, :, :] = 0
        for i in y: mask[:, :, i, :] = 0
        for i in z: mask[:, :, :, i] = 0
        return mask
