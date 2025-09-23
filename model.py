from matplotlib import pyplot as plt
import pytorch_lightning as pl
import torch
import torch.nn as nn
import numpy as np
from plot_visualize import plot_validation_results, plot_composed_image

class UnetTrainer(pl.LightningModule):
    """
    A PyTorch Lightning Module for training a U-Net model.

    This class handles the training, validation, and optimization of a U-Net model.

    Attributes
    ----------
    model : nn.Module
        The U-Net model to train.
    lr : float
        The learning rate for the optimizer.
    loss : nn.MSELoss
        The loss function to use in training and validation.

    Methods
    -------
    forward(x)
        Pass the input through the model.
    training_step(batch, batch_idx)
        Perform a training step.
    validation_step(batch, batch_idx)
        Perform a validation step.
    configure_optimizers()
        Configure the optimizer for the model.
    """

    def __init__(self, model: nn.Module, lr: float = 1e-3) -> None:
        """
        Initialize the UnetTrainer.

        Parameters
        ----------
        model : nn.Module
            The U-Net model to train.
        lr : float, optional
            The learning rate for the optimizer, by default 1e-3.
        """
        super().__init__()
        self.model = model
        self.lr = lr
        self.loss = nn.MSELoss()
        self.validation_step_count = 0  # Counter for validation steps
        self.plot_frequency = 10  # Plot every N validation steps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Pass the input through the model.

        Parameters
        ----------
        x : torch.Tensor
            The input tensor.

        Returns
        -------
        torch.Tensor
            The output of the model.
        """
        return self.model(x)

    def training_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> dict:
        """
        Perform a training step.

        Parameters
        ----------
        batch : tuple[torch.Tensor, torch.Tensor]
            The input and target tensors for the batch.
        batch_idx : int
            The index of the batch.

        Returns
        -------
        dict
            A dictionary with the loss for the step.
        """
        mask, seis, gt_seis = batch
        mask, seis, gt_seis = mask.to(self.device), seis.to(self.device), gt_seis.to(self.device)
        
        # Create masked seismic data for input
        masked_seis = mask * seis
        
        # Get prediction - this should preserve gradients
        prediction = self(masked_seis)
        
        # Calculate loss on normalized data to preserve gradients
        # We need to normalize gt_seis to match prediction space
        if hasattr(self, 'transformer') and self.transformer is not None and self.transformer.scaler_fitted:
            # Normalize ground truth to match prediction space
            gt_normalized = self.transformer.normalize(gt_seis)
            loss = self.loss(prediction, gt_normalized)
            #print(f"🔧 Training: Using normalized loss calculation")
        else:
            # Fallback: assume both are in same space
            loss = self.loss(prediction, seis)
            #print(f"⚠️  Training: No transformer - using direct loss")
        
        self.log(
            "train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True
        )
        return loss

    def validation_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> dict:
        """
        Perform a validation step with visualization.

        Parameters
        ----------
        batch : tuple[torch.Tensor, torch.Tensor]
            The input (mask, seismic) and target (mask, seismic) tensors for the batch.
        batch_idx : int
            The index of the batch.

        Returns
        -------
        dict
            A dictionary with the loss for the step.
        """
        mask, seis, gt_seis = batch  # Note: your dataset returns (mask, seis)
        mask, seis, gt_seis = mask.to(self.device), seis.to(self.device), gt_seis.to(self.device)
        
        # Create masked seismic data for input
        masked_seis = mask * seis

        
        
        # Get prediction - this should preserve gradients
        prediction = self(masked_seis)
        
        # Calculate loss on normalized data to preserve gradients
        if hasattr(self, 'transformer') and self.transformer is not None and self.transformer.scaler_fitted:
            # Normalize ground truth to match prediction space
            gt_normalized = self.transformer.normalize(gt_seis)
            loss = self.loss(prediction, gt_normalized)
            #print(f"🔧 Validation: Using normalized loss calculation")
            
            # For visualization, create composed image with denormalized data
            with torch.no_grad():
                pred_denorm = self._denormalize_for_plotting(prediction)
                comp_img_denorm = pred_denorm * (1 - mask) + gt_seis * mask
                if self.current_epoch % 20 == 0:
                    plot_composed_image(comp_img_denorm, self.current_epoch)
        else:
            # Fallback: assume both are in same space
            loss = self.loss(prediction, seis)
            print(f"⚠️  Validation: No transformer - using direct loss")
        
        # Log the main validation loss
        self.log("val_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        
        # Always plot validation results (starting from epoch 0)
        self._plot_validation_results(gt_seis, masked_seis, prediction, mask, batch_idx)

        return loss
    
    def _plot_validation_results(self, ground_truth, masked_seis, prediction, mask, batch_idx=0):
        """
        Plot validation results for monitoring training progress
        Enhanced version with proper denormalization and comprehensive visualization
        """
        
        #import numpy as np
        
        # Denormalize data for proper visualization if transformer is available
        if hasattr(self, 'transformer') and self.transformer is not None:
            try:
                # Show original normalized data ranges
                print(f"🔍 BEFORE denormalization:")
                #print(f"   Ground Truth (normalized): [{ground_truth.min():.4f}, {ground_truth.max():.4f}]")
                print(f"   Prediction (normalized): [{prediction.min():.4f}, {prediction.max():.4f}]")
                print(f"   Masked Input (normalized): [{masked_seis.min():.4f}, {masked_seis.max():.4f}]")
                print(f"   Transformer scaler fitted: {self.transformer.scaler_fitted}")
                
                # Perform denormalization
                #gt_denorm = self._denormalize_for_plotting(ground_truth)
                gt_denorm = ground_truth.detach().clone()  # Ground truth is already in original scale
                masked_denorm = self._denormalize_for_plotting(masked_seis)
                pred_denorm = self._denormalize_for_plotting(prediction)
                
                # Show denormalized data ranges
                print(f"🔍 AFTER denormalization:")
                print(f"   Ground Truth: [{gt_denorm.min():.4f}, {gt_denorm.max():.4f}]")
                print(f"   Prediction (denormalized): [{pred_denorm.min():.4f}, {pred_denorm.max():.4f}]")
                print(f"   Masked Input (denormalized): [{masked_denorm.min():.4f}, {masked_denorm.max():.4f}]")
                
                # Check if denormalization actually changed the values
                #gt_changed = not torch.allclose(ground_truth, gt_denorm, atol=1e-6)
                pred_changed = not torch.allclose(prediction, pred_denorm, atol=1e-6)
                masked_changed = not torch.allclose(masked_seis, masked_denorm, atol=1e-6)
                
                print(f"🔍 Value changes check:")
                #print(f"   Ground Truth changed: {gt_changed}")
                print(f"   Prediction changed: {pred_changed}")
                print(f"   Masked Input changed: {masked_changed}")
                
                # Convert to numpy for plotting (denormalized values)
                gt = gt_denorm[0, 0].detach().cpu().numpy()  # [channels, height, width]
                masked = masked_denorm[0, 0].detach().cpu().numpy()
                pred = pred_denorm[0, 0].detach().cpu().numpy()
                mask_data = mask[0, 0].detach().cpu().numpy()
                
                if pred_changed or masked_changed:
                    print("✅ Using denormalized data for visualization (values changed)")
                else:
                    print("⚠️  Using denormalized data but values didn't change - check normalization method")
                
            except Exception as e:
                print(f"⚠️  Could not denormalize for plotting: {e}")
                print(f"   Error type: {type(e).__name__}")
                # Fallback to normalized data
                gt = ground_truth[0, 0].detach().cpu().numpy()
                masked = masked_seis[0, 0].detach().cpu().numpy()
                pred = prediction[0, 0].detach().cpu().numpy()
                mask_data = mask[0, 0].detach().cpu().numpy()
                print("⚠️  Using normalized data for visualization")
        else:
            # Use normalized data if no transformer
            gt = ground_truth[0, 0].detach().cpu().numpy()
            masked = masked_seis[0, 0].detach().cpu().numpy()
            pred = prediction[0, 0].detach().cpu().numpy()
            mask_data = mask[0, 0].detach().cpu().numpy()
            print("ℹ️  No transformer found - using normalized data")
        if self.current_epoch % 20 == 0:
            plot_validation_results(gt, masked, pred, mask_data, batch_idx, self.current_epoch)
        
        # Print comprehensive statistics
        #mae = np.mean(np.abs(gt - pred))
        # mse = np.mean((gt - pred)**2)
        # print(f"📊 Validation Statistics (Epoch {self.current_epoch}):")
        # print(f"   Ground Truth range: [{gt.min():.3f}, {gt.max():.3f}]")
        # print(f"   Prediction range: [{pred.min():.3f}, {pred.max():.3f}]")
        # #print(f"   Mean Absolute Error: {mae:.6f}")
        # print(f"   Mean Squared Error: {mse:.6f}")
        # print(f"   Mask coverage: {(mask_data == 0).mean()*100:.1f}% masked")
        
        # Log to TensorBoard if logger is available
        #if hasattr(self, 'logger') and self.logger is not None:
            #self.logger.experiment.add_scalar('val/mae_viz', mae, self.current_epoch)
            #self.logger.experiment.add_scalar('val/mse', mse, self.current_epoch)
            #self.logger.experiment.add_scalar('val/gt_mean', gt.mean(), self.current_epoch)
            #self.logger.experiment.add_scalar('val/pred_mean', pred.mean(), self.current_epoch)
            
        

    def set_transformer(self, transformer):
        """
        Set the transformer for denormalization during validation plotting.
        
        Parameters
        ----------
        transformer : transform_seis
            The transformer instance used for normalization/denormalization
        """
        self.transformer = transformer
    
    def _denormalize_for_plotting(self, normalized_tensor):
        """
        Denormalize tensor for plotting if transformer is available.
        
        Parameters
        ----------
        normalized_tensor : torch.Tensor
            Normalized tensor to denormalize
            
        Returns
        -------
        torch.Tensor
            Denormalized tensor or original if transformer not available
        """
        if hasattr(self, 'transformer') and self.transformer is not None:
            try:
                # Check if scaler is fitted
                if not self.transformer.scaler_fitted:
                    print(f"⚠️  Transformer scaler not fitted - cannot denormalize")
                    return normalized_tensor
                
                # Check scaler attributes
                if not hasattr(self.transformer.scaler, 'data_min_') or not hasattr(self.transformer.scaler, 'data_max_'):
                    print(f"⚠️  Scaler not properly fitted (missing data_min_/data_max_)")
                    return normalized_tensor
                
                print(f"🔧 Denormalizing with scaler range: [{self.transformer.scaler.data_min_[0]:.3f}, {self.transformer.scaler.data_max_[0]:.3f}]")
                
                # Perform denormalization
                denormalized = self.transformer.denormalize(normalized_tensor)
                
                return denormalized
                    
            except Exception as e:
                print(f"⚠️  Could not denormalize data for plotting: {e}")
                print(f"   Transformer type: {type(self.transformer)}")
                print(f"   Scaler fitted: {getattr(self.transformer, 'scaler_fitted', 'N/A')}")
                return normalized_tensor
        return normalized_tensor

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """
        Configure the optimizer for the model.

        Returns
        -------
        torch.optim.Optimizer
            The optimizer for the model.
        """
        return torch.optim.Adam(self.parameters(), lr=self.lr)