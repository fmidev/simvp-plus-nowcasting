import argparse
import sys
import os
#sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'models')))
#sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))
from torch.utils.data import DataLoader, Dataset
import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as L
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from models.simvp_model import SimVPModel
import torch.multiprocessing as mp
mp.set_sharing_strategy("file_system")
from data_loaders_for_europe_15min import EuropeDataModule
import numpy as np
import math

def log_cosh_loss(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    def _log_cosh(x: torch.Tensor) -> torch.Tensor:
        return x + torch.nn.functional.softplus(-2. * x) - math.log(2.0)
    
    return torch.mean(_log_cosh(y_pred - y_true))

class LogCoshLoss(torch.nn.Module):
    def __init__(self):
        super().__init__()
    def forward(
        self, y_pred: torch.Tensor, y_true: torch.Tensor
    ) -> torch.Tensor:
        return log_cosh_loss(y_pred, y_true)


class SimVP(L.LightningModule):
    def __init__(self, model, learning_rate=1e-3, eps=1e-8):
        super().__init__()
        self.save_hyperparameters()
        self.model = model
        self.eps = eps
    
    def compute_loss(self, batch, batch_idx, normalize=False):
        x, y, x_labels, y_labels = batch
        y_hat = self.forward(x)
        y_labels_expanded = y_labels.unsqueeze(-1).unsqueeze(-1)
        
        if normalize:
            scaled_outputs = y
            scaled_outputs_hat = y_hat
            filtered_y = scaled_outputs[:,:,4:,:,:]*y_labels_expanded[:,:,4:,:,:]
            filtered_y_hat = scaled_outputs_hat*y_labels_expanded[:,:,4:,:,:]
            
            if filtered_y_hat.numel() > 0:
                a = log_cosh_loss(filtered_y_hat, filtered_y)
                return a
                
            else:
                return torch.sqrt(self.eps)

        else:
            y = y*y_labels_expanded
            y_hat = y_hat*y_labels_expanded
            return log_cosh_loss(y_hat, y)

    def training_step(self, batch, batch_idx):
        loss = self.compute_loss(batch, batch_idx, normalize=True)
        self.log(
            "train_loss",
            loss,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self.compute_loss(batch, batch_idx,normalize=True)
        self.log(
            "val_loss",
            loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        return loss

    def test_step(self, batch, batch_idx):
        loss = self.compute_loss(batch, batch_idx,normalize=True)
        
        self.log("test_loss", loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,)
        return loss

    def forward(self, batch_x):
        y_hat = self.model(batch_x[:,:,4:,:,:])
        B, T, C, H, W = y_hat.shape
        return y_hat
        
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), self.hparams.learning_rate, weight_decay=0)
        scheduler = {
            "scheduler": torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=3),
            "monitor": "val_loss",
            "interval": "epoch",
        }
        return [optimizer], [scheduler]

def objective() -> float:
    dropout_p = 0.0
    droppath_p = 0.0
    N_s = 4
    N_t = 4
    hid_s = 40
    hid_t = 200
    mlp_ratio = 8.0
    spatio_kernel_enc = 3
    spatio_kernel_dec = 3
    learning_rate = 1e-3
    use_partial_convolution = False
    
    
    simvpmodel = SimVPModel(
        (4, 1, 2200, 1900),
        hid_S=hid_s,
        hid_T=hid_t,
        N_S=N_s,
        N_T=N_t,
        model_type="gSTA",
        mlp_ratio=mlp_ratio,
        drop=dropout_p,
        drop_path=droppath_p,
        spatio_kernel_enc=spatio_kernel_enc,
        spatio_kernel_dec=spatio_kernel_dec,
        use_partial_convolution=use_partial_convolution,
    )
    #checkpoint_path = '/users/hmyllyko/INLINE/checkpoints/epoch=3-val_loss=0.3477.ckpt'
    model = SimVP(
        simvpmodel,
        learning_rate=learning_rate,
    )
    
    #model = SimVP.load_from_checkpoint("/users/hmyllyko/INLINE/checkpoints/epoch=3-val_loss=0.3987.ckpt")
    img_fp_era5=BASE_FILEPATH+"/./INLINE/model_input/ERA5/GeoTIFF/Europe/{year:02d}/{month:02d}/{day:02d}/{name}_{year:02d}{month:02d}{day:02d}{hour:02d}00.tif"
    img_fp_radar=BASE_FILEPATH+"/{year:02d}/{month:02d}/{day:02d}/T_PAAH21_C_EUOC_{year:02d}{month:02d}{day:02d}{hour:02d}{minute:02d}00.hdf"
    dm = EuropeDataModule(
        batch_size=BATCH,
        num_workers=WORKERS,
        annotations_file_era5="/users/hmyllyko/INLINE/indexes/{split}_era5_cape.csv", 
        annotations_file_radar="/users/hmyllyko/INLINE/indexes/{split}_radar.csv",
        img_fp_era5 = img_fp_era5,
        img_fp_radar = img_fp_radar
    )

    callback = EarlyStopping(monitor="val_loss", mode="min", patience=5)

    checkpoint_callback = L.pytorch.callbacks.ModelCheckpoint(
        dirpath="checkpoints",
        filename="no_decay_mean_logcosh_log_PAAH_15min_{epoch}-{val_loss:.4f}",
        save_top_k=3,
        monitor="val_loss",
        mode="min",
    )
    logger = TensorBoardLogger("logs", name=f"train")
    trainer = L.Trainer(
        enable_checkpointing=True,
        max_epochs=100,
        accelerator=ACCELERATOR,
        devices=DEVICES,
        callbacks=[callback, checkpoint_callback],
        strategy=STRATEGY,
        logger=logger,
        num_nodes=NUM_NODES
    )
    hyperparameters = dict(
        hid_S=hid_s,
        hid_T=hid_t,
        N_S=N_s,
        N_T=N_t,
        mlp_ratio=mlp_ratio,
        drop=dropout_p,
        drop_path=droppath_p,
        spatio_kernel_enc=spatio_kernel_enc,
        spatio_kernel_dec=spatio_kernel_dec,
        use_partial_convolution=use_partial_convolution,
        learning_rate=learning_rate,
    )
    trainer.logger.log_hyperparams(hyperparameters)
    trainer.fit(model, datamodule=dm,ckpt_path="/users/hmyllyko/INLINE/checkpoints/no_decay_mean_logcosh_log_PAAH_15min_epoch=6-val_loss=0.0190.ckpt")

    return None



BASE_FILEPATH = ""
DEVICES = 4
NUM_NODES = 2
ACCELERATOR = "gpu"
STRATEGY = 'ddp'
BATCH = 1
WORKERS = 5
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process a directory")
    parser.add_argument(
        "BASE_FILEPATH",
        help="Path to the directory where 10_10 and training_radar_composites_finland are.",
    )
    args = parser.parse_args()

    BASE_FILEPATH = args.BASE_FILEPATH
   
    trial = objective()
    print(trial)
