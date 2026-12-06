# DLx_MAE
MAE classifier example 
This project aims to examine the particular benefits of a MAE architecture for SSL in 
medical image classification/segmentation targets with limited labeled training data. 
As a PoC this is implemented on a single small GPU (10GB NVIDIA GeForce RTX 3080).

### use cases:
* MS WMH segmentation: comparison to UNet trained with 50,100,500 cases, comparison to UNETR
* MS CSF segmentation: comparison to Fastsurfer and UNet trained with 50 cases

# Installation

* create venv:
* python3 -m venv /home/MSC/DLx/venv_MAE
* source /home/MSC/DLx/venv_MAE/bin/activate
* pip install -r /home/MSC/DLx/DLx_MAE/env/requirements_dev.txt 
