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
| Device | cuda, NVIDIA GeForce RTX 4050 Laptop GPU |

Decisions:

| Decision | Chosen | Rejected | Number |
|---|---|---|---|
| Data source | torchvision files | the csv file in the data folder | the csv has 43 duplicate images and only 47259 of 60000 images match the official files |
| Duplicates | keep all images | remove duplicates | torchvision has 0 duplicates, so nothing needs removing |
| Split | 55000 and 5000 with seed 42, as in the course notebooks | a new split | this keeps the course baselines comparable: 0.8832 for the MLP and 0.9018 for the CNN |

The first run of Task 1 was on the cpu. I then installed the CUDA version of PyTorch and ran the whole notebook again on the GPU, so every number in this report comes from the GPU run. The MLP is not faster on the GPU: 10.6 seconds per epoch against 9.6 on the cpu. The likely reason is that batches of 32 images and the per image transforms keep the GPU at about 8 percent use. I have not tested this reason.

## 2. Task 1: batch normalization

Status: done.

I trained the same MLP three times: without BN, with BN before the ReLU, and with BN after the ReLU. All runs use the same seed, the same data order, SGD with learning rate 0.1 and 20 epochs. BN adds 800 parameters.

| Decision | Chosen | Rejected | Number |
|---|---|---|---|
| BN position | before the ReLU | after the ReLU | best validation accuracy 0.8944 against 0.8816, and 0.85 reached in epoch 1 against epoch 4 |
| Learning rate for the comparison | 0.1, as in the course notebook | 0.01 from Task 3 | the course baseline used 0.1, so the comparison stays fair. Task 3 uses 0.01 as the brief asks |

| Result | No BN | BN before ReLU | BN after ReLU |
|---|---|---|---|
| Train loss, epoch 1 | 0.606 | 0.477 | 0.511 |
| Train loss, epoch 20 | 0.187 | 0.140 | 0.240 |
| Validation accuracy, epoch 1 | 0.7920 | 0.8598 | 0.8200 |
| First epoch with validation 0.85 or more | 3 | 1 | 4 |
| First epoch with validation 0.88 or more | 8 | 4 | 16 |
| Validation accuracy, epoch 20 | 0.8880 | 0.8878 | 0.8766 |
| Best validation accuracy (epoch) | 0.8930 (15) | 0.8944 (9) | 0.8816 (16) |
| Train accuracy, epoch 20 | 0.9286 | 0.9475 | 0.9093 |
| Gap train minus validation, epoch 20 | 0.041 | 0.060 | 0.033 |
| Seconds per epoch | 10.6 | 11.5 | 11.6 |

Interpretation: BN before the ReLU makes the first epochs faster. The train loss is lower in every epoch, and the validation accuracy in epoch 1 is 0.8598 against 0.7920. At the end both models have the same validation accuracy (0.8878 and 0.8880), so BN did not give a better final result. The train accuracy grows faster with BN, but the validation accuracy does not, so the gap is bigger (0.060 against 0.041). The validation curve with BN also jumps more: in epoch 3 it drops from 0.8634 to 0.8210, and without BN the biggest drop is 0.018.

Noise check: I ran the same models first on the cpu. The best validation accuracy was 0.8946 with BN and 0.8938 without. The first epoch with validation 0.88 was 8 for both, but on the GPU it is 4 with BN and 8 without. So some numbers change between runs, and I treat small differences as noise.

Answers to the questions:

| Question | Answer |
|---|---|
| How does BN affect convergence speed? | BN makes the first epochs faster. Validation accuracy in epoch 1 was 0.86 with BN and 0.79 without, and the train loss was 0.477 against 0.606. At the end both models have the same validation accuracy (0.888), so BN helps the model learn faster but not reach a better result. |
| What differs in the training and validation curves? | With BN the train accuracy goes higher (0.9475 against 0.9286) but validation stays the same (0.888). The gap is bigger with BN (0.060 against 0.041), so the model memorizes the training data a little more. The validation curve with BN also jumps more. |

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
| MLP without BN (this run) | SGD | 0.1 | 0.8930 | 15 |
| MLP with BN before ReLU (this run) | SGD | 0.1 | 0.8944 | 9 |
| MLP with BN | SGD | 0.01 | Not done yet | Not done yet |
| MLP with BN | Adam | 0.01 | Not done yet | Not done yet |
| MLP with BN | RMSprop | 0.01 | Not done yet | Not done yet |
| CNN | Not done yet | Not done yet | Not done yet | Not done yet |
