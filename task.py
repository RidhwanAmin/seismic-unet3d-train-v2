import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from random import randint
import numpy as np
from PIL import Image
import random


###################################################################
# 这里写的很乱，但是它是work的，我懒得改了
# The writing here is messy, but it's WORK, I'm too lazy to change it
###################################################################


def random_regular_mask(shape):
    """
    Creates scattered rectangular holes throughout the seismic volume.
    
    MASK TYPE: Scattered Rectangular Holes
    SEISMIC EFFECT: Creates 6-12 random rectangular gaps in the seismic data
    
    What it does:
    - Places 6-12 rectangular 3D blocks randomly in the volume
    - Each block removes seismic data in that region
    - Block sizes vary based on volume dimensions
    - Final result is INVERTED (1-mask), so holes become visible regions
    
    Visual appearance in seismic:
    - Inline/Crossline: Rectangular gaps where blocks intersect slices
    - Depth slices: Multiple rectangular holes scattered throughout
    - Overall: Patchy, discontinuous seismic data with gaps
    
    Args:
        shape: [batch, depth, height, width] - seismic volume dimensions
        
    Returns:
        mask: Binary mask where 1=keep data, 0=remove data
    """
    mask = np.ones(shape)
    s = shape
    N_mask = random.randint(6, 12)
    limx = s[1] - s[1] / (N_mask + 1)
    limy = s[2] - s[2] / (N_mask + 1)
    limz = s[3] - s[3] / (N_mask + 1)
    for _ in range(N_mask):
        x = random.randint(0, int(limx))
        y = random.randint(0, int(limy))
        z = random.randint(0, int(limz))
        range_x = x + random.randint(int(s[1] / (N_mask + 7)), int(s[1] - x))
        range_y = y + random.randint(int(s[2] / (N_mask + 7)), int(s[2] - y))
        range_z = z + random.randint(int(s[3] / (N_mask + 7)), int(s[3] - z))
        mask[:, int(x):int(range_x), int(y):int(range_y), int(z):int(range_z)] = 0
    return 1 - mask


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


# def mid_mask(shape, force_t=None):
#     """
#     Creates corner and edge-based masks that remove large sections.
    
#     MASK TYPE: Corner/Edge Removal Patterns
#     SEISMIC EFFECT: Removes corners, edges, or entire sides of the seismic volume
    
#     What it does:
#     - 7 different patterns (t=0 to t=6) chosen randomly
#     - Removes large geometric sections rather than small holes
#     - Consistent return logic (always returns mask directly)
    
#     Pattern types:
#     - t=0: Remove corner quadrants (height-width plane)
#     - t=1: Remove corner quadrants (depth-width plane)  
#     - t=2: Remove corner quadrants (depth-height plane)
#     - t=3,4: Remove half of width dimension
#     - t=5: Remove half of height dimension
#     - t=6: Remove 3D corner (depth-height-width)
    
#     Visual appearance in seismic:
#     - Inline/Crossline: Large missing sections, clean geometric edges
#     - Depth slices: Missing corners or sides
#     - Overall: Bold, structural gaps - not subtle holes
    
#     Args:
#         shape: [batch, depth, height, width] - seismic volume dimensions
        
#     Returns:
#         mask: Binary mask where 1=keep data, 0=remove data

#     """
#     if force_t is not None:
#         t = force_t
#     else:
#         t = np.random.randint(0, 6)
#     mask = np.ones(shape)
#     size = shape
#     x = random.randint(80, 400)
#     y = random.randint(4, 15)
#     z = random.randint(4, 15)
#     t = random.randint(0, 5)
#     if t == 0:
#         if random.randint(0, 1):
#             mask[:, :, y:, z:] = 0
#         else:
#             mask[:, :, :-y, :-z] = 0
#     if t == 1:
#         if random.randint(0, 1):
#             mask[:, x:, :, z:] = 0
#         else:
#             mask[:, :-x, :, :-z] = 0
#     if t == 2:
#         if random.randint(0, 1):
#             mask[:, x:, y:, :] = 0
#         else:
#             mask[:, :-x, :-y, :] = 0
#     if t == 3:
#         if random.randint(0, 1):
#             mask[:, :, :, z:] = 0
#         else:
#             mask[:, :, :, :-z] = 0
#     if t == 4:
#         if random.randint(0, 1):
#             mask[:, :, y:, :] = 0
#         else:
#             mask[:, :, :-y, :] = 0
#     if t == 5:
#         if random.randint(0, 1):
#             mask[:, x:, y:, z:] = 0
#         else:
#             mask[:, :-x, :-y, :-z] = 0
#     return mask, t


def mid_mask(shape):

    t = np.random.randint(0, 6)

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
    if t in (3, 4):
        k = 1
    elif t in (0, 1, 2):
        k = 2
    else:  # t == 5
        k = 3

    # Per-dimension masked fraction so product approximates target_ratio
    f_dim = target_ratio ** (1.0 / k)

    # Randomly choose direction (mask head or tail) per call
    dir_flag = random.randint(0, 1)  # 0 => head (:-n), 1 => tail (n:)

    # Precompute per-dimension counts/starts based on f_dim
    x_count, x_start = head_tail_from_fraction(D, f_dim)
    y_count, y_start = head_tail_from_fraction(H, f_dim)
    z_count, z_start = head_tail_from_fraction(W, f_dim)

    # Adjust counts slightly to keep product within [0.4, 0.8]
    def dim_frac(N, count, start, tail):
        # fraction masked in this dimension depending on direction
        return (N - start) / N if tail else count / N

    # Attempt small adjustments (at most a few steps) to bring product into range
    for _ in range(6):
        fx = dim_frac(D, x_count, x_start, dir_flag)
        fy = dim_frac(H, y_count, y_start, dir_flag)
        fz = dim_frac(W, z_count, z_start, dir_flag)
        # Determine how many dims are active for this pattern
        if t == 0:
            prod = fy * fz
        elif t == 1:
            prod = fx * fz
        elif t == 2:
            prod = fx * fy
        elif t == 3:
            prod = fz
        elif t == 4:
            prod = fy
        else:  # t == 5
            prod = fx * fy * fz

        if 0.4 <= prod <= 0.8:
            break

        # Choose a dimension to adjust that is involved in this pattern
        dims = []
        if t in (1, 2, 5):
            dims.append(('x', D))
        if t in (0, 2, 4, 5):
            dims.append(('y', H))
        if t in (0, 1, 3, 5):
            dims.append(('z', W))

        # Adjust the dimension with the largest capacity to change
        for name, N in sorted(dims, key=lambda d: d[1], reverse=True):
            if prod < 0.4:
                # Increase masked fraction
                if name == 'x':
                    if dir_flag:
                        if x_start > 1:
                            x_start = max(1, x_start - 1)
                            break
                    else:
                        if x_count < D - 1:
                            x_count = min(D - 1, x_count + 1)
                            break
                if name == 'y':
                    if dir_flag:
                        if y_start > 1:
                            y_start = max(1, y_start - 1)
                            break
                    else:
                        if y_count < H - 1:
                            y_count = min(H - 1, y_count + 1)
                            break
                if name == 'z':
                    if dir_flag:
                        if z_start > 1:
                            z_start = max(1, z_start - 1)
                            break
                    else:
                        if z_count < W - 1:
                            z_count = min(W - 1, z_count + 1)
                            break
            else:  # prod > 0.8
                # Decrease masked fraction
                if name == 'x':
                    if dir_flag:
                        if x_start < D - 1:
                            x_start = min(D - 1, x_start + 1)
                            break
                    else:
                        if x_count > 1:
                            x_count = max(1, x_count - 1)
                            break
                if name == 'y':
                    if dir_flag:
                        if y_start < H - 1:
                            y_start = min(H - 1, y_start + 1)
                            break
                    else:
                        if y_count > 1:
                            y_count = max(1, y_count - 1)
                            break
                if name == 'z':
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
    if t == 1:
        # Depth + Width
        if dir_flag:
            mask[:, x_start:, :, z_start:] = 0
        else:
            mask[:, :x_count, :, :z_count] = 0
    if t == 2:
        # Depth + Height
        if dir_flag:
            mask[:, x_start:, y_start:, :] = 0
        else:
            mask[:, :x_count, :y_count, :] = 0
    if t == 3:
        # Width only
        if dir_flag:
            mask[:, :, :, z_start:] = 0
        else:
            mask[:, :, :, :z_count] = 0
    if t == 4:
        # Height only
        if dir_flag:
            mask[:, :, y_start:, :] = 0
        else:
            mask[:, :, :y_count, :] = 0
    if t == 5:
        # 3D corner
        if dir_flag:
            mask[:, x_start:, y_start:, z_start:] = 0
        else:
            mask[:, :x_count, :y_count, :z_count] = 0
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


def mix_mask(shape):
    """
    Creates complex mixed masking patterns combining slices and blocks.
    
    MASK TYPE: Mixed Slice + Block Patterns
    SEISMIC EFFECT: Combines slice removal with rectangular blocks or scatter patterns
    
    What it does:
    - Step 1: Remove many random slices (like slices_mask but more intensive)
    - Step 2: Choose between two additional patterns:
      Path A: Add rectangular block masks
      Path B: Add scattered rectangular holes (like random_regular_mask)
    
    Pattern combinations:
    - Many missing slices (50-100 per dimension) 
    - PLUS rectangular blocks OR scattered holes
    - Creates very complex, heavily masked seismic data
    
    Visual appearance in seismic:
    - Inline/Crossline: Many missing lines PLUS additional geometric gaps
    - Depth slices: Swiss-cheese appearance with missing planes and holes
    - Overall: Heavily degraded seismic with complex missing patterns
    
    Masking intensity: Very High (multiple overlapping mask types)
    
    Fixed issues:
    - Now uses actual shape dimensions instead of hardcoded values
    - Prevents empty range errors with bounds checking
    
    Args:
        shape: [batch, depth, height, width] - seismic volume dimensions
        
    Returns:
        mask: Binary mask where 1=keep data, 0=remove data
    """
    mask = np.ones(shape)
    size = shape

    # Fix: Use actual shape dimensions instead of hardcoded 64
    dim_y = shape[2]
    dim_z = shape[3]
    
    # Generate valid number of slices to mask
    num_y = random.randint(min(50, dim_y//2), min(100, dim_y))
    num_z = random.randint(min(50, dim_z//2), min(100, dim_z))
    
    y = np.random.randint(0, dim_y, num_y)
    z = np.random.randint(0, dim_z, num_z)

    for i in y: mask[:, :, i, :] = 0
    for i in z: mask[:, :, :, i] = 0

    if random.randint(0, 1):
        # Use dynamic sizing based on actual dimensions
        ty = np.random.randint(20, min(40, dim_y//2))
        tx = np.random.randint(20, min(40, dim_z//2))

        tyy = dim_y - ty - 1
        txx = dim_z - tx - 1

        bty = np.random.randint(0, max(1, tyy))
        btx = np.random.randint(0, max(1, txx))

        r = random.randint(0, 2)
        if r == 0:
            mask[:, :, btx:btx + tx, :] = 0
        elif r == 1:
            mask[:, :, :, bty:bty + ty] = 0
        else:
            mask[:, :, btx:btx + tx, :] = 0
            mask[:, :, :, bty:bty + ty] = 0

        return mask
    else:
        s = shape
        N_mask = random.randint(6, 12)
        limx = s[1] - s[1] / (N_mask + 1)
        limy = s[2] - s[2] / (N_mask + 1)
        limz = s[3] - s[3] / (N_mask + 1)
        for _ in range(N_mask):
            x = random.randint(0, int(limx))
            y = random.randint(0, int(limy))
            z = random.randint(0, int(limz))
            range_x = x + random.randint(int(s[1] / (N_mask + 7)), int(s[1] - x))
            range_y = y + random.randint(int(s[2] / (N_mask + 7)), int(s[2] - y))
            range_z = z + random.randint(int(s[3] / (N_mask + 7)), int(s[3] - z))
            mask[:, int(x):int(range_x), int(y):int(range_y), int(z):int(range_z)] = 0
        return mask


def cube_mask(shape):
    rand = random.randint(0, 3)
    if rand == 0:
        # Extract dimensions from shape: (batch, depth, height, width)
        depth, height, width = shape[1], shape[2], shape[3]
        
        # Adjust cube size based on smallest dimension
        max_cube_size = min(min(depth, height), width) // 4
        cube_size = random.randint(3, min(20, max_cube_size))
        
        mask = np.ones(shape)
        prop = random.randint(2, 5)
        
        # Calculate count based on actual dimensions
        volume_factor = (depth // cube_size) * (height // cube_size) * (width // cube_size)
        count = int(volume_factor * prop // 10)  # Adjust the factor to reasonable number
        
        for i in range(count):
            z = random.randint(0, depth - cube_size)
            x = random.randint(0, height - cube_size)
            y = random.randint(0, width - cube_size)
            mask[:, z:z + cube_size, x:x + cube_size, y:y + cube_size] = 0
        return mask

    elif rand == 1:
        return mid_mask(shape)

    elif rand == 2:
        # Extract dimensions from shape: (batch, depth, height, width)
        depth, height, width = shape[1], shape[2], shape[3]
        
        scale = random.randint(4, 20)
        mask = np.zeros(shape)
        
        if random.randint(0, 1):
            # Apply stripes along depth dimension
            mask_l = int(depth // scale)
            for i in range(0, mask_l):
                mask[:, i * scale, :, :] = 1
        else:
            if random.randint(0, 1):
                # Apply stripes along height dimension
                mask_l = int(height // scale)
                for i in range(0, mask_l):
                    mask[:, :, i * scale, :] = 1
            else:
                # Apply stripes along width dimension
                mask_l = int(width // scale)
                for i in range(0, mask_l):
                    mask[:, :, :, i * scale] = 1
        return mask

    elif rand == 3:
        return single_mask(shape)
    



# def cube_mask(shape):
#     """
#     Creates various 3D masking patterns - cubes, stripes, or single slices.
    
#     MASK TYPE: Multi-Pattern Generator (4 random options)
#     SEISMIC EFFECT: Varies dramatically based on random selection
    
#     What it does:
#     - Randomly chooses 1 of 4 different masking strategies:
    
#     rand=0: SMALL SCATTERED CUBES
#     - Places small 3D cubes (3x3x3 to 20x20x20) randomly
#     - Low masking ratio (<10%), subtle effect
#     - Creates tiny holes throughout seismic volume
    
#     rand=1: MID_MASK PATTERN  
#     - Calls mid_mask() function
#     - Removes large corners/edges (high masking ratio >30%)
#     - Bold geometric missing sections
    
#     rand=2: STRIPED PATTERN
#     - Creates regular spaced stripes along one axis
#     - Starts with all zeros, adds periodic lines of data
#     - Results in banded/striped seismic appearance
    
#     rand=3: SINGLE_MASK PATTERN
#     - Calls single_mask() function  
#     - Keeps only one slice, removes most others
#     - Very sparse seismic data (mostly empty)
    
#     Visual appearance in seismic:
#     - Highly variable - depends on random selection
#     - May show no obvious masking (small cubes)
#     - May show dramatic structural gaps (mid_mask)
#     - May show regular striping (striped pattern)
#     - May show mostly empty data (single_mask)
    
#     Fixed issues:
#     - Now uses actual shape dimensions instead of hardcoded 128
#     - Prevents index out of bounds errors
    
#     Args:
#         shape: [batch, depth, height, width] - seismic volume dimensions
        
#     Returns:
#         mask: Binary mask where 1=keep data, 0=remove data
#     """
#     rand = random.randint(0, 3)
#     if rand == 0:
#         # Use actual shape dimensions instead of hardcoded 128
#         dim_x = shape[1]
#         dim_y = shape[2] 
#         dim_z = shape[3]
        
#         cube_size = random.randint(3, min(20, min(dim_x, dim_y, dim_z) // 4))
#         mask = np.ones(shape)
#         prop = random.randint(2, 5)
#         max_cubes = max(1, min(dim_x, dim_y, dim_z) // cube_size)
#         count = min(prop * max_cubes, 50)  # Limit total cubes
        
#         for i in range(count):
#             x = random.randint(0, max(0, dim_y - cube_size))
#             y = random.randint(0, max(0, dim_z - cube_size))
#             z = random.randint(0, max(0, dim_x - cube_size))
#             mask[:, z:z + cube_size, x:x + cube_size, y:y + cube_size] = 0
#         return mask

#     elif rand == 1:
#         return mid_mask(shape)

#     elif rand == 2:
#         # Use actual shape dimensions for scaling
#         dim_x = shape[1]
#         dim_y = shape[2]
#         dim_z = shape[3]
        
#         scale = random.randint(4, min(20, min(dim_x, dim_y, dim_z) // 2))
#         mask = np.zeros(shape)
        
#         if random.randint(0, 1):
#             mask_l = max(1, dim_x // scale)
#             for i in range(0, mask_l):
#                 idx = min(i * scale, dim_x - 1)
#                 mask[:, idx, :, :] = 1
#         else:
#             if random.randint(0, 1):
#                 mask_l = max(1, dim_y // scale)
#                 for i in range(0, mask_l):
#                     idx = min(i * scale, dim_y - 1)
#                     mask[:, :, idx, :] = 1
#             else:
#                 mask_l = max(1, dim_z // scale)
#                 for i in range(0, mask_l):
#                     idx = min(i * scale, dim_z - 1)
#                     mask[:, :, :, idx] = 1
#         return mask

#     elif rand == 3:
#         return single_mask(shape)


def single_mask(shape):
    """
    Creates sparse seismic data by keeping only one slice and masking most others.
    
    MASK TYPE: Single Slice Preservation
    SEISMIC EFFECT: Keeps only one 2D slice, removes majority of seismic volume
    
    What it does:
    - Starts with all zeros (everything masked)
    - Keeps exactly one 2D slice (either height or width direction)
    - Then removes 10-95% of the perpendicular slices
    - Results in very sparse seismic data
    
    Pattern types:
    - Keep one height slice (inline), remove width slices (crosslines)
    - Keep one width slice (crossline), remove height slices (inlines)
    
    Visual appearance in seismic:
    - Inline/Crossline: One view shows single line, other view shows gaps
    - Depth slices: Mostly empty with few visible traces
    - Overall: Extremely sparse seismic - mostly missing data
    
    Masking intensity: Very High (90-99% of data typically removed)
    
    Use case: Testing reconstruction from minimal data
    
    Fixed issues:
    - Now uses actual shape dimensions instead of hardcoded 128
    - Adds bounds checking to prevent index errors
    
    Args:
        shape: [batch, depth, height, width] - seismic volume dimensions
        
    Returns:
        mask: Binary mask where 1=keep data, 0=remove data
    """
    mask = np.zeros(shape)
    prop = random.randint(10, 95) / 100.
    
    # Use actual shape dimensions
    dim_y = shape[2]
    dim_z = shape[3]
    
    s_y = random.randint(18, max(18, dim_y - 1))
    s_z = random.randint(18, max(18, dim_z - 1))
    
    if random.randint(0, 1):
        if s_y < dim_y:
            mask[:, :, s_y, :] = 1
        x = random.sample(range(0, dim_z), int(dim_z * prop))
        for i in x: 
            if i < dim_z:
                mask[:, :, :, i] = 0
    else:
        if s_z < dim_z:
            mask[:, :, :, s_z] = 1
        x = random.sample(range(0, dim_y), int(dim_y * prop))
        for i in x: 
            if i < dim_y:
                mask[:, :, i, :] = 0
    return mask
