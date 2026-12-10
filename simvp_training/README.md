# Model training specifics

The model was trained using CSC Puhti supercomputer. The slurm script used is puhti_inline_europe_train.sh
First the datasets are collected from CSC Allas to each node and then the training is run by calling the train_europe_model_radar_only_15min.py pytorch lightning training script.
This script loads the datasets for training using the script data_loaders_for_europe_15min.py

The datasets indexes available in indexes folder contains the radar composite indexes used for training, validation and test splits. 
These splits were made using the script create_dataset_indexes.py.

The models folder contains the actual SimVP model definition for pytorch lightning that has been developed in OpenSTL https://github.com/chengtan9907/OpenSTL.
Config folder is part of the older scripts, to group channels used by the SimVP to five instead of a single channel.

The environment.yml file is for running the model on a CPU machine without a GPU, the slurm script downloaded everything needed for Puhti training using module load and pip installs.
