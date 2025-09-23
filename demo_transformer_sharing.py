#!/usr/bin/env python3
"""
Example script showing how to properly set up the transformer sharing
between dataset and model for correct denormalization in validation plots
"""
import torch
import numpy as np
from dataset import create_data_splits, PairedImagesDataModule
from model import UnetTrainer
from unet3d import UNet

def demonstrate_proper_transformer_sharing():
    print("🔧 Demonstrating Proper Transformer Sharing")
    print("=" * 50)
    
    # Step 1: Create data module (this will create and fit the transformer)
    print("1️⃣ Setting up data module...")
    data_path = "/home/cerdas/train_unet/copy_synthetic_npy"
    
    try:
        # Create data splits
        train_files, test_files = create_data_splits(data_dir=data_path)
        print(f"   Found {len(train_files)} training files, {len(test_files)} test files")
        
        # Create data module with transform=True (this will create the transformer)
        data_module = PairedImagesDataModule(
            train_files, 
            test_files, 
            batch_size=1,
            transform=True  # This creates and fits the transformer
        )
        data_module.setup()
        
        print("   ✅ Data module created and set up")
        
        # Check if transformer exists and is fitted
        if hasattr(data_module.paired_images_train, 'transformer'):
            transformer = data_module.paired_images_train.transformer
            print(f"   📊 Transformer found: scaler_fitted = {transformer.scaler_fitted}")
            
            if transformer.scaler_fitted:
                print(f"   📈 Scaler range: [{transformer.scaler.data_min_[0]:.3f}, {transformer.scaler.data_max_[0]:.3f}]")
            else:
                print("   ⚠️  Transformer found but scaler not fitted")
        else:
            print("   ❌ No transformer found in dataset")
            return False
            
    except Exception as e:
        print(f"   ❌ Failed to set up data module: {e}")
        return False
    
    # Step 2: Create model and trainer
    print("\n2️⃣ Setting up model and trainer...")
    try:
        model = UNet(1, 1)
        trainer = UnetTrainer(model)
        print("   ✅ Model and trainer created")
    except Exception as e:
        print(f"   ❌ Failed to create model/trainer: {e}")
        return False
    
    # Step 3: CRUCIAL - Set the transformer from the dataset to the trainer
    print("\n3️⃣ Sharing transformer from dataset to trainer...")
    try:
        if hasattr(data_module.paired_images_train, 'transformer'):
            trainer.set_transformer(data_module.paired_images_train.transformer)
            print("   ✅ Transformer successfully shared from dataset to trainer")
            
            # Verify the sharing worked
            if hasattr(trainer, 'transformer') and trainer.transformer is not None:
                print(f"   📊 Trainer now has transformer: scaler_fitted = {trainer.transformer.scaler_fitted}")
            else:
                print("   ❌ Transformer sharing failed")
                return False
        else:
            print("   ❌ No transformer found in dataset to share")
            return False
    except Exception as e:
        print(f"   ❌ Failed to share transformer: {e}")
        return False
    
    # Step 4: Test validation plotting with real data
    print("\n4️⃣ Testing validation plotting with denormalization...")
    try:
        # Get a sample batch
        train_loader = data_module.train_dataloader()
        mask, seis = next(iter(train_loader))
        
        print(f"   📊 Sample data shape: {seis.shape}")
        print(f"   📊 Sample data range (normalized): [{seis.min():.4f}, {seis.max():.4f}]")
        
        # Create a dummy prediction (same as ground truth for testing)
        prediction = seis + torch.randn_like(seis) * 0.01  # Add small noise
        
        # Test the validation plotting (this should denormalize correctly now)
        print("   🎨 Testing validation plotting with denormalization...")
        trainer._plot_validation_results(seis, mask * seis, prediction, mask, batch_idx=0)
        
        print("   ✅ Validation plotting completed successfully")
        return True
        
    except Exception as e:
        print(f"   ❌ Failed during validation plotting: {e}")
        return False

def print_usage_summary():
    print("\n" + "="*60)
    print("📚 SUMMARY: How to Fix Denormalization in Training")
    print("="*60)
    print("The issue was that the model's _plot_validation_results method")
    print("couldn't denormalize data because it didn't have access to the")
    print("fitted transformer from the dataset.")
    print()
    print("🔧 SOLUTION:")
    print("1. Create your data module (this fits the transformer)")
    print("2. Create your model/trainer")
    print("3. Share the transformer: trainer.set_transformer(data_module.paired_images_train.transformer)")
    print("4. Now validation plots will show denormalized data!")
    print()
    print("💡 EXAMPLE CODE:")
    print("```python")
    print("# After creating data_module and trainer...")
    print("if hasattr(data_module.paired_images_train, 'transformer'):")
    print("    trainer.set_transformer(data_module.paired_images_train.transformer)")
    print("    print('✅ Transformer set for denormalization')")
    print("```")
    print("="*60)

if __name__ == "__main__":
    success = demonstrate_proper_transformer_sharing()
    
    if success:
        print("\n🎉 SUCCESS! Transformer sharing works correctly!")
        print("   Your validation plots should now show denormalized data ranges")
        print("   instead of [0,1] normalized ranges.")
    else:
        print("\n❌ FAILED! Check the error messages above.")
    
    print_usage_summary()