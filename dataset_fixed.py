#!/usr/bin/env python3
"""
Fixed dataset implementation that uses proper global normalization
instead of per-sample normalization
"""
import random
import torch
import numpy as np
from torch.utils import data
from utils import transform_seis, randomCrop
import os
import glob
from dataset import create_data_splits
from torch.nn import functional as F


class seis_dataset_fixed(data.Dataset):
    """
    Fixed seismic dataset that uses proper global normalization
    """
    def __init__(self, data_files, transform, shared_transformer=None):
        self.seis_path = data_files
        self.train_datashape = np.array([1009, 64, 64], dtype=np.int32)
        self.transform = transform
        
        # Use shared transformer if provided, otherwise create new one
        if shared_transformer is not None:
            self.transformer = shared_transformer
            print(f"   📊 Using shared transformer (scaler_fitted: {self.transformer.scaler_fitted})")
        else:
            # Create new transformer but don't fit it yet
            self.transformer = transform_seis()
            self.transformer.train_datashape = self.train_datashape
            print(f"   📊 Created new transformer (will be fitted globally)")

    def load_seis(self, index):
        seis = np.load(self.seis_path[index])
        gt_seis = torch.from_numpy(seis).float().permute(2, 1, 0)
        if self.transform and self.transformer.scaler_fitted: 
            transform_seis = self.transformer.normalize(gt_seis)
        elif self.transform and not self.transformer.scaler_fitted:
            print(f"⚠️  Warning: Transform requested but scaler not fitted. Using raw data.")
        return transform_seis, gt_seis
    
    def __len__(self) -> int:
        return len(self.seis_path)

    def __getitem__(self, index):
        # load image
        transform_seis, gt_seis = self.load_seis(index)

        if random.randint(0, 3) == 0:
            # Ensure scaled dimensions are always >= crop size
            min_scale = self.train_datashape
            scale1 = random.randint(min_scale[0], min_scale[0] + 200)  # 1000 to 1200
            scale2 = random.randint(min_scale[1], min_scale[1] + 64)   # 64 to 128
            scale3 = random.randint(min_scale[2], min_scale[2] + 64)   # 64 to 128

            transform_seis = F.interpolate(transform_seis[None, None], (scale1, scale2, scale3), mode='trilinear', align_corners=True)[0, 0]
            transform_seis = randomCrop(transform_seis, self.train_datashape)

            gt_seis = F.interpolate(gt_seis[None, None], (scale1, scale2, scale3), mode='trilinear', align_corners=True)[0, 0]
            gt_seis = randomCrop(gt_seis, self.train_datashape)

        if len(transform_seis.shape) == 3:
            transform_seis = transform_seis[None]
        if len(gt_seis.shape) == 3:
            gt_seis = gt_seis[None]
        mask = torch.from_numpy(self.load_mask()).float()
        return mask, transform_seis, gt_seis

    def load_mask(self):
        import task
        shape = [1]+self.train_datashape.tolist()
        #mask = task.slices_mask(shape)

        mask_type = random.randint(0, 2) # 0=center, 1=slices, 2=mid
        

        if mask_type == 0:
            return task.center_mask(shape)
        elif mask_type == 1:
            return task.slices_mask(shape)
        else:  # mask_type == 2
            return task.mid_mask(shape)

def create_global_transformer(data_files, num_samples_for_fitting=10):
    """
    Create and fit a global transformer using statistics from multiple samples
    """
    print(f"🔧 Creating global transformer from {num_samples_for_fitting} samples...")
    
    # Load a subset of samples to calculate global statistics
    sample_data = []
    
    for i, file_path in enumerate(data_files[:num_samples_for_fitting]):
        print(f"   Loading sample {i+1}/{num_samples_for_fitting}: {os.path.basename(file_path)}")
        seis = np.load(file_path)
        seis = torch.from_numpy(seis).float().permute(2, 1, 0)  # (1009, 64, 64)
        sample_data.append(seis)
    
    # Concatenate all samples to get global statistics
    all_data = torch.cat(sample_data, dim=0)  # Concatenate along first dimension
    print(f"   📊 Combined data shape: {all_data.shape}")
    print(f"   📊 Global data range: [{all_data.min():.3f}, {all_data.max():.3f}]")
    print(f"   📊 Global data mean: {all_data.mean():.3f}")
    print(f"   📊 Global data std: {all_data.std():.3f}")
    
    # Create transformer and fit it on the global data
    global_transformer = transform_seis()
    
    # Fit on the combined data (this will fit the MinMaxScaler once globally)
    print(f"   🎯 Fitting global transformer...")
    _ = global_transformer.normalize(all_data)  # This fits the scaler
    
    print(f"   ✅ Global transformer fitted!")
    print(f"   📈 Global scaler range: [{global_transformer.scaler.data_min_[0]:.3f}, {global_transformer.scaler.data_max_[0]:.3f}]")
    
    return global_transformer

class PairedImagesDataModule_Fixed:
    """
    Fixed data module that uses proper global normalization
    """
    def __init__(self, train_files, test_files, batch_size=4, transform=True, num_workers=0):
        self.train_files = train_files
        self.test_files = test_files
        self.batch_size = batch_size
        self.transform = transform
        self.num_workers = num_workers
        self.global_transformer = None
        
    def setup(self):
        """Set up datasets with global transformer"""
        print("🔧 Setting up PairedImagesDataModule with global normalization...")
        
        if self.transform:
            # Create global transformer from training data
            self.global_transformer = create_global_transformer(self.train_files, num_samples_for_fitting=10)
        
        # Create datasets with shared transformer
        print("   📁 Creating training dataset...")
        self.paired_images_train = seis_dataset_fixed(
            self.train_files, 
            self.transform, 
            shared_transformer=self.global_transformer
        )
        
        print("   📁 Creating test dataset...")
        self.paired_images_test = seis_dataset_fixed(
            self.test_files, 
            self.transform, 
            shared_transformer=self.global_transformer
        )
        
        print("   ✅ Datasets created with shared global transformer")
    
    def train_dataloader(self):
        return data.DataLoader(
            self.paired_images_train, 
            batch_size=self.batch_size, 
            shuffle=True, 
            num_workers=self.num_workers
        )
    
    def test_dataloader(self):
        return data.DataLoader(
            self.paired_images_test, 
            batch_size=self.batch_size, 
            shuffle=False, 
            num_workers=self.num_workers
        )

def test_fixed_normalization():
    """Test the fixed normalization approach"""
    print("🧪 Testing Fixed Global Normalization")
    print("=" * 50)
    
    # Get data files
    data_path = "/home/cerdas/train_unet/copy_synthetic_npy"
    train_files, test_files = create_data_splits(data_dir=data_path)
    
    # Create fixed data module
    print("1️⃣ Creating fixed data module...")
    data_module = PairedImagesDataModule_Fixed(
        train_files, 
        test_files, 
        batch_size=2,
        transform=True
    )
    data_module.setup()
    
    # Test training data
    print("\n2️⃣ Testing training data loader...")
    train_loader = data_module.train_dataloader()
    
    batch_count = 0
    for mask, seis in train_loader:
        batch_count += 1
        print(f"   📊 Batch {batch_count} - Data range: [{seis.min():.4f}, {seis.max():.4f}]")
        if batch_count >= 3:  # Test first 3 batches
            break
    
    print(f"\n3️⃣ Testing transformer consistency...")
    # All batches should be normalized with the same scaler
    transformer = data_module.global_transformer
    print(f"   📈 Global transformer scaler range: [{transformer.scaler.data_min_[0]:.3f}, {transformer.scaler.data_max_[0]:.3f}]")
    
    # Test denormalization
    print(f"\n4️⃣ Testing denormalization...")
    test_loader = data_module.test_dataloader()
    mask, seis = next(iter(test_loader))
    
    print(f"   📊 Normalized data range: [{seis.min():.4f}, {seis.max():.4f}]")
    
    # Denormalize first sample
    seis_denorm = transformer.denormalize(seis[0, 0])  # Remove batch and channel dims
    print(f"   📊 Denormalized data range: [{seis_denorm.min():.3f}, {seis_denorm.max():.3f}]")
    
    # Check if values actually changed
    values_changed = not torch.allclose(seis[0, 0], seis_denorm, atol=1e-6)
    print(f"   ✅ Denormalization changed values: {values_changed}")
    
    return data_module.global_transformer

if __name__ == "__main__":
    global_transformer = test_fixed_normalization()
    
    print("\n" + "="*60)
    print("📚 SOLUTION SUMMARY")
    print("="*60)
    print("❌ PROBLEM: Each dataset sample was creating its own transformer")
    print("   and fitting MinMaxScaler individually, causing inconsistent")
    print("   normalization and making denormalization impossible.")
    print()
    print("✅ SOLUTION: Create ONE global transformer fitted on multiple")
    print("   training samples, then share it across all dataset instances.")
    print()
    print("🔧 TO IMPLEMENT:")
    print("1. Use the PairedImagesDataModule_Fixed class")
    print("2. It will create a global transformer fitted on training data")
    print("3. Share this transformer with your trainer:")
    print("   trainer.set_transformer(data_module.global_transformer)")
    print("4. Now validation plots will show proper denormalized ranges!")
    print("="*60)