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

I first ran Task 1 on the cpu. Then I installed the CUDA version of PyTorch and ran the whole notebook again from top to bottom on the GPU, so every number in this report comes from that full run, except the one noted in Task 4. The MLP is not faster on the GPU than it was on the cpu: it takes about 10 to 14 seconds per epoch (see the tables below). The likely reason is that batches of 32 images and the per image transforms keep the GPU at about 8 percent use. I have not tested this reason.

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
| Seconds per epoch | 10.5 | 11.6 | 11.5 |

Interpretation: BN before the ReLU makes the first epochs faster. The train loss is lower in every epoch, and the validation accuracy in epoch 1 is 0.8598 against 0.7920. At the end both models have the same validation accuracy (0.8878 and 0.8880), so BN did not give a better final result. The train accuracy grows faster with BN, but the validation accuracy does not, so the gap is bigger (0.060 against 0.041). The validation curve with BN also jumps more: in epoch 3 it drops from 0.8634 to 0.8210, and without BN the biggest drop is 0.018.

Noise check: the validation accuracy jumps by 0.01 to 0.03 between epochs, for example from 0.8634 to 0.8210 with BN in epoch 3. So the epoch where a model first reaches 0.88 is not reliable, and I treat differences of about 0.003 in best validation accuracy as noise. I ran the MLP code two times on the GPU, step by step and then the full notebook, and the numbers were identical, so the jumps come from the training itself and not from the GPU. I used only one seed.

Answers to the questions:

| Question | Answer |
|---|---|
| How does BN affect convergence speed? | BN makes the first epochs faster. Validation accuracy in epoch 1 was 0.86 with BN and 0.79 without, and the train loss was 0.477 against 0.606. At the end both models have the same validation accuracy (0.888), so BN helps the model learn faster but not reach a better result. |
| What differs in the training and validation curves? | With BN the train accuracy goes higher (0.9475 against 0.9286) but validation stays the same (0.888). The gap is bigger with BN (0.060 against 0.041), so the model memorizes the training data a little more. The validation curve with BN also jumps more. |

## 3. Task 2: inference with batch normalization

Status: done.

I trained one MLP with BN before the ReLU for 5 epochs (validation accuracy 0.8762) and used it to check what BN does in train mode and in eval mode.

| Decision | Chosen | Rejected | Number |
|---|---|---|---|
| Training length for the demo | 5 epochs | 20 epochs | the demo needs the BN statistics, not the best accuracy. 5 epochs give 8595 batches to learn them and take about 1 minute |
| Test for forgetting eval | mixed batches and batches sorted by class | mixed batches only | mixed batches hide the problem: 0.8766 against 0.8760, while sorted batches give 0.2174 against 0.8760 |

Running statistics of the first BN layer, compared with the real values of the train set:

| Item | Running value | Real value |
|---|---|---|
| Mean of feature 1 | -0.801 | -0.746 |
| Variance of feature 1 | 0.348 | 0.359 |
| Average difference of the mean (300 features) | 0.0568 | |
| Average difference of the variance (300 features) | 0.0222 | average real variance 0.3861 |
| Batches counted | 8595 | 8595 expected |

Same image in two different batches:

| Mode | Biggest change in the logits of image 0 | Batch with 1 image |
|---|---|---|
| Train | 1.8422 | error: expected more than 1 value per channel |
| Eval | 0.0 | works |

Test accuracy with and without eval mode:

| Test batches | With model.eval() | Forgot model.eval() |
|---|---|---|
| Mixed, 32 images | 0.8760 | 0.8766 |
| Sorted by class | 0.8760 | 0.2174 |

Interpretation: the running statistics are close to the real ones, so eval mode can use them for any batch. In train mode the output of an image depends on the other images in the batch. With mixed batches forgetting eval mode does almost no harm, but with batches of one class the accuracy falls to 0.2174. This means the mistake can stay hidden in a normal test.

Answers to the questions (report, 286 words):

Question 1: What is the difference between batch normalization during training and inference (eval mode)?

In training, BN uses the mean and variance of the current batch. In eval mode it uses fixed running averages saved during training, so every image gets the same treatment. In my test, the output of one image changed up to 1.84 in train mode when the other 31 images of the batch changed, and 0.0 in eval mode.

Question 2: What statistics does batch normalization track, and why are they important for inference?

Each BN layer keeps a running mean and a running variance for every feature, updated with momentum 0.1 in each batch (8595 batches in my model). They estimate the mean and variance of the whole train set: my running variance was off by 0.022 on average, while the real variance is about 0.386. They are needed because at inference there can be a single image, and train mode gives an error with one image, while eval mode works. The learned scale (gamma) and shift (beta) are used in both modes.

Question 3: Why do we use model.eval() and model.train() when working with batch normalization?

The call model.train() makes BN use the batch statistics and update the running ones. The call model.eval() makes BN use the running ones. We call model.train() before the training loop and model.eval() before validation or testing, and then train() again in the next epoch, like in the train function of Task 1. In the CNN of Week 12 the same two calls also turn dropout on and off.

Question 4: What would happen if you forgot to call model.eval() before making predictions on the test set?

The predictions would depend on the other images in the batch, and the test data would change the running statistics. With normal mixed batches of 32 the accuracy was almost the same (0.8766 against 0.8760), but with test images sorted by class it fell to 0.2174, because each batch had only one or two classes. With one image it gives an error. So the mistake can look fine and still be a bug.

Code example of the correct use:

```python
model.train()
for X,y in train_loader:
    out=model(X.to(device))
    loss=loss_fn(out,y.to(device))
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

model.eval()
with torch.no_grad():
    for X,y in test_loader:
        pred=model(X.to(device)).argmax(1)
```

## 4. Task 3: optimizers

Status: done.

I trained the MLP with BN before the ReLU with SGD, Adam and RMSprop. All runs use the same seed, the same data order, learning rate 0.01 and 20 epochs. I recorded the train loss, train accuracy and validation accuracy of every epoch.

| Decision | Chosen | Rejected | Number |
|---|---|---|---|
| Learning rate | 0.01 for all three, as the brief asks | a different rate for each optimizer | SGD with lr 0.1 in Task 1 reached 0.8944 best validation, with lr 0.01 it reaches 0.8924, so the rate is not the limit here |
| Model | BN before the ReLU, from Task 1 | BN after the ReLU | best validation accuracy 0.8944 against 0.8816 in Task 1 |
| Measure of speed | first epoch with train loss below 0.25, and first epoch with validation 0.88 or more | validation accuracy alone | the validation curve jumps by 0.01 to 0.03 between epochs, the train loss does not |

| Result | SGD | Adam | RMSprop |
|---|---|---|---|
| First epoch with train loss below 0.25 | 8 | 10 | 10 |
| First epoch with validation 0.88 or more | 6 | 9 | 9 |
| Train loss, epoch 20 | 0.1501 | 0.1819 | 0.1866 |
| Train accuracy, epoch 20 | 0.9451 | 0.9305 | 0.9299 |
| Validation accuracy, epoch 20 | 0.8872 | 0.8864 | 0.8878 |
| Best validation accuracy (epoch) | 0.8924 (14) | 0.8924 (16) | 0.8916 (13) |
| Validation mean, last 5 epochs | 0.8892 | 0.8876 | 0.8868 |
| Gap train minus validation, epoch 20 | 0.058 | 0.044 | 0.042 |
| Seconds per epoch | 13.0 | 14.4 | 13.7 |

Interpretation: the three optimizers end very close in validation accuracy, with differences smaller than 0.001, while the validation curve jumps by 0.01 to 0.03 between epochs. With one seed I cannot say that one is better. SGD is the fastest: its train loss is the lowest in the second half of training and it reaches the thresholds first. In Week 11 Adam was presented as the quick optimizer, so this is a surprise. A possible reason is that 0.01 is a big step for Adam and RMSprop, but I did not test it. Adam and RMSprop have almost the same curves. All three show a small overfitting: the train accuracy keeps growing while the validation accuracy stays around 0.88 to 0.89, and the gap is largest with SGD.

Answers to the questions:

| Question | Answer |
|---|---|
| Which optimizer achieved the best validation accuracy? | SGD and Adam tie with 0.8924, and RMSprop has 0.8916. The differences are too small to name a winner with one seed. |
| Which optimizer converged fastest? | SGD. Its train loss went under 0.25 in epoch 8 against epoch 10, and its validation reached 0.88 in epoch 6 against epoch 9. |
| Did any optimizer show signs of overfitting? How can you tell? | A little, in all three, and more with SGD. The train accuracy keeps going up while the validation stays flat, and the gap at epoch 20 is 0.058 for SGD, 0.044 for Adam and 0.042 for RMSprop. The validation does not fall in a clear way, so the overfitting is small. |

## 5. Task 4: CNN

Status: done.

I trained the CNN from Week 12 with 10 output classes: three blocks of convolutions and max pooling (64, 128 and 256 filters), then two dense layers with dropout 0.5. It uses AdamW with the default learning rate (0.001), 20 epochs, the same seed and the same data split as the MLP runs.

| Decision | Chosen | Rejected | Number |
|---|---|---|---|
| Settings | the Week 12 settings: AdamW, lr 0.001, no BN | the Task 3 settings (lr 0.01) or adding BN | I did not test these. With the Week 12 settings the course notebook got 0.9018 and my run got 0.9182, so the setting works and the result can be compared |
| Output layer | 10 units, as the brief asks | none | the last layer gives shape (32, 10) for a batch of 32, checked in the notebook |
| Comparison | the five MLP runs of Task 1 and Task 3, and the two course baselines | only the best MLP | the five MLP runs end between 0.8864 and 0.8880 at epoch 20, so no single MLP run stands out |

| Result of the CNN | Value |
|---|---|
| Train loss, epoch 1 and epoch 20 | 0.7966 and 0.1683 |
| Train accuracy, epoch 20 | 0.9437 |
| Validation accuracy, epoch 1 and epoch 20 | 0.8280 and 0.9180 |
| Best validation accuracy (epoch) | 0.9182 (13) |
| Validation mean, last 5 epochs | 0.9164 |
| Gap train minus validation, epoch 20 | 0.026 |
| Parameters | 1413834 |

Comparison with the previous results:

| Run | Best validation (epoch) | Validation, epoch 20 | Gap, epoch 20 | Parameters |
|---|---|---|---|---|
| MLP without BN, SGD 0.1 | 0.8930 (15) | 0.8880 | 0.041 | 266610 |
| MLP with BN, SGD 0.1 | 0.8944 (9) | 0.8878 | 0.060 | 267410 |
| MLP with BN, SGD 0.01 | 0.8924 (14) | 0.8872 | 0.058 | 267410 |
| MLP with BN, Adam 0.01 | 0.8924 (16) | 0.8864 | 0.044 | 267410 |
| MLP with BN, RMSprop 0.01 | 0.8916 (13) | 0.8878 | 0.042 | 267410 |
| CNN, AdamW 0.001 | 0.9182 (13) | 0.9180 | 0.026 | 1413834 |

Interpretation: the CNN is the best model. Its best validation accuracy is 0.9182 and the best MLP has 0.8944, so the CNN is about 0.024 better. This is bigger than the difference between the best results of the MLP runs, which is 0.003 or less. The CNN is also better than the two course baselines (0.9018 for the CNN and 0.8832 for the MLP). It starts worse (0.8280 in epoch 1) but from epoch 3 it is above all the MLP runs (0.8816 against 0.8542 for the best MLP in that epoch). It keeps going up until about epoch 13 and then stays between 0.91 and 0.918. All MLP runs end around 0.886 to 0.888, so changing the optimizer or adding BN helped much less than changing the architecture. A likely reason, from Week 12, is that the MLP flattens the image and loses the position of the pixels, while the filters and the pooling use it. I did not test this reason. The gap between train and validation is the smallest for the CNN (0.026 against 0.041 to 0.060), probably because of the dropout. In the first 5 epochs its train accuracy is lower than its validation accuracy because it is measured with dropout on. The price is size: five times more parameters. This is one seed, and the CNN also uses different settings than the MLP runs, so the difference is not only about the architecture.

Run to run note: an earlier run of the same CNN code, before I ran the whole notebook again, gave 0.9152 at epoch 20 against 0.9180 now. That earlier number is not in the notebook anymore. The MLP numbers were identical in both runs, so only the CNN changes, probably because GPU convolutions are not fully deterministic.

Answer to the question:

| Question | Answer |
|---|---|
| How do the results of the CNN compare with the previous results? | The CNN is better: 0.9182 against 0.8944 for the best MLP, and above both course baselines. The MLP runs all end around 0.887, whatever the optimizer or BN. The CNN has a smaller gap between train and validation, but it has five times more parameters. |

## 6. Key findings

| Model | Optimizer | Learning rate | Best validation accuracy | Epoch of best |
|---|---|---|---|---|
| MLP without BN (course baseline) | SGD | 0.1 | 0.8832 (epoch 20) | Not saved |
| CNN without BN (course baseline) | AdamW | default | 0.9018 (epoch 20) | Not saved |
| MLP without BN (this run) | SGD | 0.1 | 0.8930 | 15 |
| MLP with BN before ReLU (this run) | SGD | 0.1 | 0.8944 | 9 |
| MLP with BN before ReLU | SGD | 0.01 | 0.8924 | 14 |
| MLP with BN before ReLU | Adam | 0.01 | 0.8924 | 16 |
| MLP with BN before ReLU | RMSprop | 0.01 | 0.8916 | 13 |
| CNN without BN (this run) | AdamW | 0.001 (default) | 0.9182 | 13 |
