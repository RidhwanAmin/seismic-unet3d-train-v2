def plot_validation_results(gt, masked, pred, mask_data, batch_idx=0, current_epoch=0):
        """
        Plot validation results for monitoring training progress
        Enhanced version with proper numpy import and comprehensive visualization
        """
        
        import numpy as np
        import matplotlib.pyplot as plt
        import os
        
        #print(f"Plotting validation data shapes: GT={gt.shape}, Masked={masked.shape}, Pred={pred.shape}")
        
        # Create output directory
        output_dir = "output_plot/crossline_inline"
        os.makedirs(output_dir, exist_ok=True)
        
        # Select slices for visualization
        quarter_height = gt.shape[1] // 4       # Quarter height slice
        mid_height = gt.shape[1] // 2           # Middle height slice
        third_quarter_height = 3 * gt.shape[1] // 4  # Third quarter height slice
        
        quarter_width = gt.shape[2] // 4        # Quarter width slice
        mid_width = gt.shape[2] // 2            # Middle width slice
        third_quarter_width = 3 * gt.shape[2] // 4   # Third quarter width slice

        vmax_gt = np.percentile(gt, 99)
        vmin_gt = -1*vmax_gt

    
        
        # Create plots with more subplots to accommodate additional slices
        fig, axes = plt.subplots(6, 3, figsize=(18, 24))
        
        # Row 1: Quarter Height (Crossline slice views)
        axes[0,0].imshow(gt[:, quarter_height, :], cmap='seismic', aspect='auto', vmin=vmin_gt, vmax=vmax_gt)
        axes[0,0].set_title(f'Ground Truth\n(Crossline slice {quarter_height})')
        axes[0,0].set_xlabel('Inline')
        axes[0,0].set_ylabel('Depth')
        
        axes[0,1].imshow(masked[:, quarter_height, :], cmap='seismic', aspect='auto')
        axes[0,1].set_title(f'Masked Input\n(Crossline slice {quarter_height})')
        axes[0,1].set_xlabel('Inline')
        axes[0,1].set_ylabel('Depth')

        axes[0,2].imshow(pred[:, quarter_height, :], cmap='seismic', aspect='auto')
        axes[0,2].set_title(f'Prediction\n(Crossline slice {quarter_height})')
        axes[0,2].set_xlabel('Inline')
        axes[0,2].set_ylabel('Depth')
        
        # Row 2: Mid Height (Crossline slice views)
        axes[1,0].imshow(gt[:, mid_height, :], cmap='seismic', aspect='auto',  vmin=vmin_gt, vmax=vmax_gt)
        axes[1,0].set_title(f'Ground Truth\n(Crossline slice {mid_height})')
        axes[1,0].set_xlabel('Inline')
        axes[1,0].set_ylabel('Depth')

        axes[1,1].imshow(masked[:, mid_height, :], cmap='seismic', aspect='auto')
        axes[1,1].set_title(f'Masked Input\n(Crossline slice {mid_height})')
        axes[1,1].set_xlabel('Inline')
        axes[1,1].set_ylabel('Depth')

        axes[1,2].imshow(pred[:, mid_height, :], cmap='seismic', aspect='auto')
        axes[1,2].set_title(f'Prediction\n(Crossline slice {mid_height})')
        axes[1,2].set_xlabel('Inline')
        axes[1,2].set_ylabel('Depth')
        
        # Row 3: Third Quarter Height (Crossline slice views)
        axes[2,0].imshow(gt[:, third_quarter_height, :], cmap='seismic', aspect='auto', vmin=vmin_gt, vmax=vmax_gt)
        axes[2,0].set_title(f'Ground Truth\n(Crossline slice {third_quarter_height})')
        axes[2,0].set_xlabel('Inline')
        axes[2,0].set_ylabel('Depth')

        axes[2,1].imshow(masked[:, third_quarter_height, :], cmap='seismic', aspect='auto')
        axes[2,1].set_title(f'Masked Input\n(Crossline slice {third_quarter_height})')
        axes[2,1].set_xlabel('Inline')
        axes[2,1].set_ylabel('Depth')

        axes[2,2].imshow(pred[:, third_quarter_height, :], cmap='seismic', aspect='auto')
        axes[2,2].set_title(f'Prediction\n(Crossline slice {third_quarter_height})')
        axes[2,2].set_xlabel('Inline')
        axes[2,2].set_ylabel('Depth')
        
        # Row 4: Quarter Width (Inline slice views)
        axes[3,0].imshow(gt[:, :, quarter_width], cmap='seismic', aspect='auto', vmin=vmin_gt, vmax=vmax_gt)
        axes[3,0].set_title(f'Ground Truth\n(Inline slice {quarter_width})')
        axes[3,0].set_xlabel('Crossline')
        axes[3,0].set_ylabel('Depth')

        axes[3,1].imshow(masked[:, :, quarter_width], cmap='seismic', aspect='auto')
        axes[3,1].set_title(f'Masked Input\n(Inline slice {quarter_width})')
        axes[3,1].set_xlabel('Crossline')
        axes[3,1].set_ylabel('Depth')

        axes[3,2].imshow(pred[:, :, quarter_width], cmap='seismic', aspect='auto')
        axes[3,2].set_title(f'Prediction\n(Inline slice {quarter_width})')
        axes[3,2].set_xlabel('Crossline')
        axes[3,2].set_ylabel('Depth')
        
        # Row 5: Mid Width (Inline slice views)
        axes[4,0].imshow(gt[:, :, mid_width], cmap='seismic', aspect='auto', vmin=vmin_gt, vmax=vmax_gt)
        axes[4,0].set_title(f'Ground Truth\n(Inline slice {mid_width})')
        axes[4,0].set_xlabel('Crossline')
        axes[4,0].set_ylabel('Depth')

        axes[4,1].imshow(masked[:, :, mid_width], cmap='seismic', aspect='auto')
        axes[4,1].set_title(f'Masked Input\n(Inline slice {mid_width})')
        axes[4,1].set_xlabel('Crossline')
        axes[4,1].set_ylabel('Depth')

        axes[4,2].imshow(pred[:, :, mid_width], cmap='seismic', aspect='auto')
        axes[4,2].set_title(f'Prediction\n(Inline slice {mid_width})')
        axes[4,2].set_xlabel('Crossline')
        axes[4,2].set_ylabel('Depth')
        
        # Row 6: Third Quarter Width (Inline slice views)
        axes[5,0].imshow(gt[:, :, third_quarter_width], cmap='seismic', aspect='auto', vmin=vmin_gt, vmax=vmax_gt)
        axes[5,0].set_title(f'Ground Truth\n(Inline slice {third_quarter_width})')
        axes[5,0].set_xlabel('Crossline')
        axes[5,0].set_ylabel('Depth')

        axes[5,1].imshow(masked[:, :, third_quarter_width], cmap='seismic', aspect='auto')
        axes[5,1].set_title(f'Masked Input\n(Inline slice {third_quarter_width})')
        axes[5,1].set_xlabel('Crossline')
        axes[5,1].set_ylabel('Depth')

        axes[5,2].imshow(pred[:, :, third_quarter_width], cmap='seismic', aspect='auto')
        axes[5,2].set_title(f'Prediction\n(Inline slice {third_quarter_width})')
        axes[5,2].set_xlabel('Crossline')
        axes[5,2].set_ylabel('Depth')
        
        plt.suptitle(f'Validation Results - Batch {batch_idx} - Epoch {current_epoch}', fontsize=16)
        plt.tight_layout()
        
        # Save the image with a descriptive filename
        filename = f"Validation_Results_Batch_{batch_idx}_Epoch_{current_epoch}.png"
        filepath = os.path.join(output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        
        #plt.show()
        #plt.close()  # Close the figure to free memory
        
            
def plot_composed_image(comp_img_denorm,  current_epoch):
        """
        Create a composite image by adding prediction to masked input
        """
        import numpy as np
        import matplotlib.pyplot as plt
        import os
        
        # Create output directory
        output_dir = "output_plot/composed"
        os.makedirs(output_dir, exist_ok=True)
        
        comp_img_denorm = comp_img_denorm[0, 0].detach().cpu().numpy()

        # Select slices for visualization
        mid_channel = comp_img_denorm.shape[0] // 2  # Middle channel
        mid_height = comp_img_denorm.shape[1] // 2   # Middle height slice
        mid_width = comp_img_denorm.shape[2] // 2    # Middle width slice

        vmax = np.percentile(comp_img_denorm, 90)
        vmin = -1*vmax

        fig, axes = plt.subplots(1, 3, figsize=(16, 8))
        im1 = axes[0].imshow(comp_img_denorm[mid_channel, :, :], cmap='seismic', aspect='auto', vmin=vmin, vmax=vmax)
        axes[0].set_title(f'Composite (+prediction)\n(Depth slice {mid_channel})')
        axes[0].set_xlabel('Width')
        axes[0].set_ylabel('Depth')
        plt.colorbar(im1, ax=axes[0], shrink=0.8)

        # Masked Input
        im2 = axes[1].imshow(comp_img_denorm[:, mid_height, :], cmap='seismic', aspect='auto', vmin=vmin, vmax=vmax)
        axes[1].set_title(f'Composite (+prediction)\n(Crossline slice {mid_height})')
        axes[1].set_xlabel('Inline')
        axes[1].set_ylabel('Depth')
        plt.colorbar(im2, ax=axes[1], shrink=0.8)

        # Prediction
        im3 = axes[2].imshow(comp_img_denorm[:, :, mid_width], cmap='seismic', aspect='auto' , vmin=vmin, vmax=vmax)
        axes[2].set_title(f'Composite (+prediction)\n(Inline slice {mid_width})')
        axes[2].set_xlabel('Crossline')
        axes[2].set_ylabel('Depth')
        plt.colorbar(im3, ax=axes[2], shrink=0.8)

        plt.suptitle(f'Composite Prediction Results - Epoch {current_epoch}', fontsize=16)
        plt.tight_layout()
        
        # Save the image with a descriptive filename
        filename = f"Composite_Prediction_Results_Epoch_{current_epoch}.png"
        filepath = os.path.join(output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')

        #plt.show()
        #plt.close()  # Close the figure to free memory
