# Assignment 4_5 report: Fashion MNIST with PyTorch

Notebook: c0966684_Assignment4_5.ipynb

## 1. Setup and data

Status: done.

I use the Fashion MNIST files from torchvision. They are the official files and they are identical to the IDX files in the data folder. I checked the data before training anything.

| Check | Result |
|---|---|
| Train images | 60000 |
| Test images | 10000 |
| Image size | 1 x 28 x 28, pixel values scaled from 0 to 255 to 0 to 1 |
| Duplicate images in train | 0 |
| Duplicate images in test | 0 |
| Images per class | 6000 in train, 1000 in test |
| Split used | 55000 train, 5000 validation, seed 42 |
| Overlap between train and validation | 0 |
| Validation images per class | from 445 to 548 |
| Device | cpu, 0 cuda devices found |

Decisions:

| Decision | Chosen | Rejected | Number |
|---|---|---|---|
| Data source | torchvision files | the csv file in the data folder | the csv has 43 duplicate images and only 47259 of 60000 images match the official files |
| Duplicates | keep all images | remove duplicates | torchvision has 0 duplicates, so nothing needs removing |
| Split | 55000 and 5000 with seed 42, as in the course notebooks | a new split | this keeps the course baselines comparable: 0.8832 for the MLP and 0.9018 for the CNN |

The device is cpu, so training will be slow. I will time one epoch before the long runs.

## 2. Task 1: batch normalization

Not done yet.

## 3. Task 2: inference with batch normalization

Not done yet.

## 4. Task 3: optimizers

Not done yet.

## 5. Task 4: CNN

Not done yet.

## 6. Key findings

| Model | Optimizer | Learning rate | Best validation accuracy | Epoch of best |
|---|---|---|---|---|
| MLP without BN (course baseline) | SGD | 0.1 | 0.8832 (epoch 20) | Not done yet |
| CNN without BN (course baseline) | AdamW | default | 0.9018 (epoch 20) | Not done yet |
| MLP with BN | SGD | 0.01 | Not done yet | Not done yet |
| MLP with BN | Adam | 0.01 | Not done yet | Not done yet |
| MLP with BN | RMSprop | 0.01 | Not done yet | Not done yet |
| CNN | Not done yet | Not done yet | Not done yet | Not done yet |
