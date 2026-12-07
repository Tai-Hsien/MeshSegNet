Training log: iMeshSegNet on 3DTeethSeg'22 (Teeth3DS)
=====================================================

One complete run of the workflow in the main [README](../../README.md), kept here as a
reference for the settings, the time it takes, and the scores to expect.

Files in this folder
--------------------

| File | Content |
|------|---------|
| *config.yaml* | all settings of the run, as saved by *train.py* |
| *log.csv* | loss, DSC, SEN and PPV of each epoch (training and validation) |
| *training_curve.png* | plot of *log.csv* |
| *../../checkpoints/iMeshSegNet_17_classes_teeth3ds.tar* | the checkpoint of the run (*best.tar*, epoch 1,844) |
| *test_DSC_report.csv*, *test_SEN_report.csv*, *test_PPV_report.csv* | metrics of each test scan and class, as saved by *test.py* |

Data
----

* Public scans of the [3DTeethSeg'22 challenge (Teeth3DS)](https://github.com/abenhamadou/3DTeethSeg22_challenge),
  converted to VTP files with the FDI tooth number of each cell stored as `celldata['FDI']`
  by *tools/teeth3ds_to_vtp.py* with `--method svm`. The dataset has its own license
  (CC BY-NC-ND 4.0 at the time of writing); please read it on the dataset page.
* Training split: 1,200 scans (upper and lower arches together), about 250,000 to 370,000
  cells each. *preprocess.py* split them at random into 960 training and 240 validation scans.
* Test split: 600 scans, not used for training or for choosing the checkpoint.
* Upper and lower arches are trained together with the 17 shared classes (see "Labels" in
  the main README).

Commands
--------

<pre><code>uv run --no-sync python tools/teeth3ds_to_vtp.py --input-dir &lt;downloaded dataset&gt; --output-dir &lt;vtp folder&gt; --method svm
uv run --no-sync python preprocess.py --config configs/teeth3ds.yaml preprocess.num_workers=48
uv run --no-sync torchrun --nproc_per_node=3 train.py --config configs/teeth3ds.yaml name=imeshsegnet_17_classes_teeth3ds_2000ep
uv run --no-sync python test.py --config configs/teeth3ds.yaml name=imeshsegnet_17_classes_teeth3ds_2000ep test.input_dir=&lt;folder of the test scans&gt;</code></pre>

Settings
--------

| | |
|---|---|
| Model | iMeshSegNet, 17 classes, 15 input features, dropout 0.5 |
| Input | scans downsampled to about 10,000 cells; 9,000 cells per training sample |
| Augmentation (during training, each with probability 0.5) | scaling 0.8 to 1.2 per axis; mirroring with swapped left/right classes; rotation of up to ±180° about each of x, y and z |
| Loss | Generalized Dice loss, equal class weights |
| Optimizer | Adam (amsgrad), learning rate 0.001, no schedule |
| Batch size | 4 per GPU × 3 GPUs = 12 |
| Epochs | 2,000 (80 iterations per epoch) |
| Mixed precision | on |
| Checkpoint | the epoch with the best validation DSC (*best.tar*) |

Hardware, software and time
---------------------------

| | |
|---|---|
| GPUs | 3 × NVIDIA A100 |
| CPU cores requested | 28 for training (24 data-loading workers), 48 for pre-processing |
| Software | Python 3.12.11, PyTorch 2.14.1 (CUDA 12.6), vedo 2026.6.3, scikit-learn 1.9.1, NumPy 2.5.5 |
| Pre-processing (1,200 scans) | 2 min 21 s with 48 CPU cores |
| Training (2,000 epochs) | 5 h 24 min, about 9.7 s per epoch |
| Testing (600 scans) | 23 min with 1 GPU; most of the time is downsampling |

Results
-------

![training curve](training_curve.png)

Validation (240 scans, DSC averaged over all 17 classes during training):

| | Epoch | Training DSC | Validation DSC |
|---|---|---|---|
| Best | 1,844 | 0.896 | 0.920 |
| Last | 2,000 | 0.902 | 0.917 |

The validation scores are unstable during the first epochs (for example DSC 0.34 at
epoch 20) and recover afterwards. The training scores are lower than the validation scores because of
the augmentation and the dropout.

Test (600 scans, checkpoint of epoch 1,844, downsampled meshes, no graph cut), mean over
scans and the 16 tooth classes:

| | All | Upper | Lower |
|---|---|---|---|
| DSC | 0.914 | 0.924 | 0.904 |
| SEN | 0.930 | 0.940 | 0.919 |
| PPV | 0.931 | 0.942 | 0.921 |

For comparison, a run of 1,000 epochs with the same settings (2 h 39 min) reached a test
DSC of 0.903 (SEN 0.926, PPV 0.914).

DSC of each class, mean over the 600 test scans:

| Class | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| DSC | 0.938 | 0.932 | 0.903 | 0.920 | 0.885 | 0.906 | 0.844 | 0.950 |

| Class | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
|---|---|---|---|---|---|---|---|---|
| DSC | 0.944 | 0.937 | 0.921 | 0.935 | 0.894 | 0.909 | 0.854 | 0.957 |

Note on the numbers: the metrics of *test.py* use a smoothing term, so a class that is
neither present in a scan nor predicted scores 1.0 for that scan. This raises the means,
most of all for the third molars (classes 8 and 16), which are absent in most scans.
