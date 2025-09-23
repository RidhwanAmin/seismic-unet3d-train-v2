#!/usr/bin/env python3
"""
Complete example showing how to use the fixed dataset with proper denormalization
during training visualization
"""
import torch
from model import UnetTrainer
from unet3d import UNet
from dataset_fixed import PairedImagesDataModule_Fixed, create_data_splits

def demo_fixed_training_with_denormalization():
    print("🚀 Complete Training Demo with Fixed Denormalization")
    print("=" * 60)
    
    # 1. Setup data with global normalization
    print("1️⃣ Setting up data with global normalization...")
    data_path = "/home/cerdas/train_unet/copy_synthetic_npy"
    train_files, test_files = create_data_splits(data_dir=data_path)
    
    # Use the fixed data module
    data_module = PairedImagesDataModule_Fixed(
        train_files, 
        test_files, 
        batch_size=1,  # Small batch for demo
        transform=True
    )
    data_module.setup()
    
    print("   ✅ Data module setup complete with global transformer")
    print(f"   📈 Global range: [{data_module.global_transformer.scaler.data_min_[0]:.1f}, {data_module.global_transformer.scaler.data_max_[0]:.1f}]")
    
    # 2. Create model and trainer
    print("\n2️⃣ Creating model and trainer...")
    model = UNet(1, 1)
    trainer = UnetTrainer(model)
    
    # 3. CRUCIAL: Share the global transformer with the trainer
    print("\n3️⃣ Sharing global transformer with trainer...")
    trainer.set_transformer(data_module.global_transformer)
    print("   ✅ Global transformer shared with trainer")
    print(f"   📊 Trainer transformer fitted: {trainer.transformer.scaler_fitted}")
    
    # 4. Test validation plotting with proper denormalization
    print("\n4️⃣ Testing validation plotting with denormalization...")
    
    # Get a test batch
    test_loader = data_module.test_dataloader()
    mask, seis = next(iter(test_loader))
    
    print(f"   📊 Input data shape: {seis.shape}")
    print(f"   📊 Input data range (normalized): [{seis.min():.4f}, {seis.max():.4f}]")
    
    # Create a dummy prediction (simulate model output)
    with torch.no_grad():
        prediction = seis + torch.randn_like(seis) * 0.02  # Add small noise
    
    print(f"   📊 Prediction range (normalized): [{prediction.min():.4f}, {prediction.max():.4f}]")
    
    # Test the validation plotting - this should now denormalize correctly!
    print("   🎨 Running validation plotting with denormalization...")
    # Temporarily set current_epoch for testing (normally set by PyTorch Lightning)
    import types
    trainer.current_epoch = 0  # Add as instance attribute
    trainer._plot_validation_results(seis, mask * seis, prediction, mask, batch_idx=0)
    
    print("   ✅ Validation plotting completed!")
    
    # 5. Verify the fix worked
    print("\n5️⃣ Verification:")
    print("   🔍 Check the console output above:")
    print("   • 'BEFORE denormalization' should show [0.xxxx, 0.xxxx] ranges")
    print("   • 'AFTER denormalization' should show [-xxx, +xxx] ranges (seismic scale)")
    print("   • 'Ground Truth range' in statistics should show large values")
    print("   • You should see '✅ Using denormalized data for visualization'")

def create_training_script_template():
    """Create a template script for actual training"""
    template = '''#!/usr/bin/env python3
"""
Training script template with fixed denormalization
"""
import torch
import pytorch_lightning as pl
from model import UnetTrainer
from unet3d import UNet
from dataset_fixed import PairedImagesDataModule_Fixed, create_data_splits

def train_with_fixed_denormalization():
    # Setup data with global normalization
    data_path = "/path/to/your/seismic/data"
    train_files, test_files = create_data_splits(data_dir=data_path)
    
    data_module = PairedImagesDataModule_Fixed(
        train_files, 
        test_files, 
        batch_size=4,
        transform=True
    )
    data_module.setup()
    
    # Create model and trainer
    model = UNet(1, 1)
    trainer = UnetTrainer(model, lr=1e-3)
    
    # CRUCIAL: Share the global transformer
    trainer.set_transformer(data_module.global_transformer)
    
    # Setup PyTorch Lightning trainer
    pl_trainer = pl.Trainer(
        max_epochs=10,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision=16,  # Mixed precision for memory efficiency
        gradient_clip_val=1.0,
        val_check_interval=0.5,  # Validate twice per epoch
        log_every_n_steps=10
    )
    
    # Train the model
    train_loader = data_module.train_dataloader()
    val_loader = data_module.test_dataloader()
    
    print("🚀 Starting training with proper denormalization in validation plots...")
    pl_trainer.fit(trainer, train_loader, val_loader)

if __name__ == "__main__":
    train_with_fixed_denormalization()
'''
    
    with open("/home/cerdas/train_unet/train_with_fixed_denorm.py", "w") as f:
        f.write(template)
    
    print("📄 Created training script template: train_with_fixed_denorm.py")

if __name__ == "__main__":
    demo_fixed_training_with_denormalization()
    
    print("\n" + "="*60)
    print("🎯 SUMMARY OF THE FIX")
    print("="*60)
    print("✅ FIXED: Per-sample normalization → Global normalization")
    print("✅ FIXED: Multiple transformers → Single shared transformer") 
    print("✅ FIXED: Scaler not fitted → Globally fitted scaler")
    print("✅ FIXED: [0,1] validation plots → Proper seismic range plots")
    print()
    print("📋 TO USE IN YOUR TRAINING:")
    print("1. Replace PairedImagesDataModule with PairedImagesDataModule_Fixed")
    print("2. Use: trainer.set_transformer(data_module.global_transformer)")
    print("3. Your validation plots will now show denormalized ranges!")
    print("="*60)
    
    create_training_script_template()