

from torch.utils.data.dataloader import DataLoader
import torch.utils.data as data
import torch
import os 
import numpy as np
import random 
import glob
import torchvision.transforms as transforms 


def create_data_splits(
        data_dir: str,
    ) :
        # Find all .npy files
        pattern = os.path.join(data_dir, "seismicCubes_RFC_fullstack_run_*.npy")
        all_files = sorted(glob.glob(pattern))
        
        if len(all_files) == 0:
            raise FileNotFoundError(f"No .npy files found in {data_dir}")
        
        print(f"📁 Found {len(all_files)} seismic data files")
        
        # Shuffle the files
        random.shuffle(all_files)
        
        # Calculate split sizes
        total_files = len(all_files)
        test_size = 5
        
        # Split the files
        test_files = all_files[:test_size]
        train_files = all_files[test_size:]

        print(f"📊 Data split:")
        print(f"   • Training: {len(train_files)} samples ({len(train_files)/total_files*100:.1f}%)")
        print(f"   • Testing: {len(test_files)} samples ({len(test_files)/total_files*100:.1f}%)")
        
        return train_files, test_files


from utils import transform_seis

class seis_dataset(data.Dataset):
    def __init__(self, data_files, transform):
        self.seis_path = data_files
        self.train_datashape = np.array([1009, 64, 64], dtype=np.int32)
        self.transform = transform
        # Create an instance of transform_seis
        self.transformer = transform_seis()
        self.transformer.train_datashape = self.train_datashape


    def load_seis(self, index):
        seis = np.load(self.seis_path[index])
        seis = torch.from_numpy(seis).float().permute(2, 1, 0)
        if self.transform: 
            seis = self.transformer.normalize(seis)
        return seis
    
    def __len__(self) -> int:
        return len(self.seis_path)

    def __getitem__(self, index):
        # load image
        seis = self.load_seis(index)
        # if self.transform:
        #     seis = self.transformer.rescale(seis)
        if len(seis.shape) == 3:
            seis = seis[None]
        mask = torch.from_numpy(self.load_mask()).float()
        return mask, seis

    def load_mask(self):
        import task
        shape = [1]+self.train_datashape.tolist()
        mask = task.slices_mask(shape)
        return mask
    

    
import pytorch_lightning as pl
class PairedImagesDataModule(pl.LightningDataModule):
    def __init__(self, train_path, test_path, batch_size: int = 4, transform: bool = True):
        super().__init__()
        self.train_dataset = train_path
        self.test_dataset = test_path
        self.batch_size = batch_size
        self.transform = transform

    def setup(self, stage=None):
        """
        Setup method for PyTorch Lightning DataModule
        stage can be 'fit', 'validate', 'test', or 'predict'
        """
        self.paired_images_train = seis_dataset(
            self.train_dataset,
            transform=self.transform,
        )
        self.paired_images_test = seis_dataset(
            self.test_dataset,
            transform=self.transform,
        )

    def train_dataloader(self):
        return DataLoader(
            self.paired_images_train,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=os.cpu_count(),
        )


    def test_dataloader(self):
        return DataLoader(
            self.paired_images_test, 
            batch_size=self.batch_size, 
            num_workers=min(os.cpu_count(), 4),  # Limit workers for stability
            shuffle=False
        )
        

