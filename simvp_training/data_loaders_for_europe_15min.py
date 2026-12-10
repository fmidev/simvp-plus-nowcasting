from torch.utils.data import DataLoader, Dataset
import os
import pandas as pd
import torch
from torchvision.io import read_image
import numpy as np
import h5py
import rasterio
import lightning as L
import gc

np.random.seed(43)
class EuropeTrainingDataset(Dataset):
    def __init__(self, annotations_file_era5, annotations_file_radar, img_fp_era5, img_fp_radar, transform=None, target_transform=None,split='ei_train'):
        self.img_labels_era5 = pd.read_csv(annotations_file_era5)
        self.img_labels_radar = pd.read_csv(annotations_file_radar)
        self.img_labels_era5['datetime'] = pd.to_datetime(self.img_labels_era5['datetime'],format='%Y-%m-%d %H:%M:%S')
        self.img_labels_radar['datetime'] = pd.to_datetime(self.img_labels_radar['datetime'],format='%Y-%m-%d %H:%M:%S')
        self.img_labels_era5.set_index('datetime', inplace=True)
        self.img_labels_radar.set_index('datetime', inplace=True)
        
        self.img_fp_era5 = img_fp_era5
        self.img_fp_radar = img_fp_radar
        self.split = split
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.img_labels_radar)

    def __getitem__(self, idx):
        gc.collect()
        
        current_datetime = self.img_labels_radar.index[idx]
        current_radar_exists = self.img_labels_radar.iloc[idx,0]
        
        starttime = current_datetime - pd.Timedelta(minutes=45)
        endtime = current_datetime + pd.Timedelta(minutes = 60)
        output_starttime = current_datetime + pd.Timedelta(minutes=15)

        names = ['era5_cape', 'era5_cin', 'era5_u_component_of_wind', 'era5_v_component_of_wind']
        cape_mean = 130.10703641262992
        cape_std = 428.94915942224594
        cin_mean = 20.556759157449548
        cin_std = 102.33477910332176
        u_mean = 7.655333421786666
        u_std = 9.462428309657154
        v_mean = 0.3205542719116661
        v_std = 9.62348296036039
        dbz_mean = -0.9658317
        dbz_std = 1.2609862

        nans = {'era5_cape':-1, 'era5_cin':-1, 'era5_u_component_of_wind':-100, 'era5_v_component_of_wind':-100}
        data = np.ones((8,5,2200,1900))
        labels = np.zeros((8,5))
        
        timestamps = pd.concat([pd.Series(pd.date_range(starttime,current_datetime,freq='15min', inclusive="both")),pd.Series(pd.date_range(output_starttime,endtime,freq='15min', inclusive="both"))])

        for t, timestamp in enumerate(timestamps):
            radar_exists = timestamp in self.img_labels_radar.index
            if radar_exists:
                # Check if the radar actually exists as a file not just as an timestamp
                radar_exists = self.img_labels_radar[self.img_labels_radar.index == timestamp].iloc[0,0]
                if radar_exists:
                    filename_radar = self.img_fp_radar.format(
                        year=timestamp.year,
                        month=timestamp.month,
                        day=timestamp.day,
                        hour=timestamp.hour,
                        minute=timestamp.minute,    
                    )
                    with h5py.File(filename_radar, "r") as file:
                        image_array = np.array(file["dataset1"]["data1"]["data"])
                        image_array[~np.isfinite(image_array)]= -0.01
                        image_array[image_array == -8888000] = 0
                        image_array[image_array > 9000000] = -0.01
                        image_array[image_array < 0] = -0.01
                        data[t,4,...] = image_array
                        labels[t,4] = True
                else:
                    labels[t,4] = False
                    data[t,4] = -0.01

            else:
                labels[t,4] = False
                data[t,4] = -0.01

        data[:,0,:,:] = (data[:,0,:,:]-cape_mean)/cape_std
        data[:,1,:,:] = (data[:,1,:,:]-cin_mean)/cin_std
        data[:,2,:,:] = (data[:,2,:,:]-u_mean)/u_std
        data[:,3,:,:] = (data[:,3,:,:]-v_mean)/v_std
        data[:,4,:,:] = (np.log(data[:,4,:,:]+0.02)-dbz_mean)/dbz_std
        
        data[:,4,:,:][data[:,4,:,:] <= (np.log(0.02)-dbz_mean)/dbz_std] = 0
        if self.split == 'train':
            patch_size = 256
            max_x = 1700 - patch_size
            max_y = 1570 - patch_size
            # 515:1700, 340:1570
            x = np.random.randint(515, max_x + 1)
            y = np.random.randint(340, max_y + 1)
            inputs = torch.from_numpy(data[:4,:,x:x+patch_size, y:y+patch_size]).to(torch.float)
            outputs = torch.from_numpy(data[4:,:,x:x+patch_size, y:y+patch_size]).to(torch.float)
        else:           
            inputs = torch.from_numpy(data[:4,...]).to(torch.float)
            outputs = torch.from_numpy(data[4:,...]).to(torch.float)
        
        input_labels = torch.from_numpy(labels[:4,:]).to(torch.float)
        output_labels = torch.from_numpy(labels[4:,:]).to(torch.float)

        if self.transform:
            inputs = self.transform(inputs)
            
        if self.target_transform:
            outputs = self.target_transform(outputs)
        
        return inputs, outputs, input_labels, output_labels


class EuropeDataModule(L.LightningDataModule):
    def __init__(
        self,
        batch_size=1,
        num_workers=2,
        annotations_file_era5="/indexes/{split}_era5_cape.csv", 
        annotations_file_radar="{split}_radar.csv",
        img_fp_era5 = "/home/myllykos/Documents/programming/INLINE/testing_dataset/europe_era5/{name}_{year:02d}{month:02d}{day:02d}{hour:02d}00.tif",
        img_fp_radar = "/home/myllykos/Documents/programming/INLINE/testing_dataset/europe_radar/T_PAAH21_C_EUOC_{year:02d}{month:02d}{day:02d}{hour:02d}{minute:02d}00.hdf"
    ):
        super().__init__()
        self.num_workers = num_workers
        self.batch_size = batch_size
        self.annotations_file_era5=annotations_file_era5 
        self.annotations_file_radar=annotations_file_radar
        self.img_fp_era5 = img_fp_era5
        self.img_fp_radar = img_fp_radar

    def setup(self, stage):
        self.train_dataset = EuropeTrainingDataset(
            self.annotations_file_era5.format(split="training"),
            self.annotations_file_radar.format(split="training"),
            self.img_fp_era5,
            self.img_fp_radar,
            split = 'train'
        )
        self.valid_dataset = EuropeTrainingDataset(
            self.annotations_file_era5.format(split="validation"),
            self.annotations_file_radar.format(split="validation"),
            self.img_fp_era5,
            self.img_fp_radar
        )
        self.test_dataset = EuropeTrainingDataset(
            self.annotations_file_era5.format(split="test"),
            self.annotations_file_radar.format(split="test"),
            self.img_fp_era5,
            self.img_fp_radar
        )

    def train_dataloader(self):
        train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2
        )
        return train_loader

    def val_dataloader(self):
        valid_loader = DataLoader(
            self.valid_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2
        )
        return valid_loader

    def test_dataloader(self):
        test_loader = DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2
        )
        return test_loader


if __name__ == '__main__':
    annotations_file_era5 = "indexes/training_era5_cape.csv"
    annotations_file_radar = "indexes/training_radar.csv"
    img_fp_era5 = "/home/myllykos/Documents/programming/INLINE/testing_dataset/europe_era5/{name}_{year:02d}{month:02d}{day:02d}{hour:02d}00.tif"
    img_fp_radar = "/home/myllykos/Documents/programming/INLINE/testing_dataset/europe_radar/T_PASH21_C_EUOC_{year:02d}{month:02d}{day:02d}{hour:02d}{minute:02d}00.hdf"
    datasetti = EuropeTrainingDataset(
        annotations_file_era5, 
        annotations_file_radar, 
        img_fp_era5, 
        img_fp_radar
    )
    inputs, outputs, input_labels, output_labels = datasetti.__getitem__(0)
    print(inputs.size(), outputs.size(), input_labels.size(), output_labels.size())
