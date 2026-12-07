**iMeshSegNet: Automated Tooth Labeling on 3D Intraoral Scans**
===============================================================

This repository started as the PyTorch implementation of **MeshSegNet**
(*IEEE Transactions on Medical Imaging*,
<https://ieeexplore.ieee.org/abstract/document/8984309>, and *MICCAI 2019*,
<https://link.springer.com/chapter/10.1007/978-3-030-32226-7_93>). It now also
holds **iMeshSegNet**, the improved version of MeshSegNet described in
<https://ieeexplore.ieee.org/abstract/document/9789163>
(open access: <https://pmc.ncbi.nlm.nih.gov/articles/PMC10547011/pdf/nihms-1846005.pdf>). Both networks label the teeth on
digitalized 3D dental surface models acquired by intraoral scanners (IOSs).

MeshSegNet is still available (*meshsegnet/meshsegnet.py*), but we recommend using iMeshSegNet
(*meshsegnet/imeshsegnet.py*), which is faster and performs better.

What changed
------------

* **Model**: iMeshSegNet is added and is now the recommended model. It builds its
  neighbourhoods with a k-nearest-neighbour graph inside the network, so the large adjacency
  matrices (A<sub>S</sub> and A<sub>L</sub>) are no longer computed by the data loader.
  MeshSegNet is still available.
* **Classes**: 17 classes instead of 15 (see [Labels](#labels)). The upper and lower
  arches share the same classes, so one model handles both.
* **Structure**: the numbered step scripts are replaced by four scripts (*preprocess.py*,
  *train.py*, *test.py*, *predict.py*) that read their settings from one config file
  (see [Configuration](#configuration)).
* **Data**: *preprocess.py* converts labeled VTP scans into the *.npz* files and the lists
  used for training. The augmentation (random scaling, mirroring, rotation) is now applied
  during training.
* **Environment**: packages are managed with [uv](https://docs.astral.sh/uv/)
  (*pyproject.toml* and *uv.lock*). *requirements.txt* is removed, and all packages are
  upgraded to versions without known vulnerabilities.
* **Training**: multi-GPU training, mixed precision, and automatic resume from the
  latest checkpoint. Training curves go to TensorBoard instead of visdom.
* **Speed**: the losses, the metrics, and the graph-cut post-processing are vectorized.
* **Checkpoints**: the old 15-class MeshSegNet checkpoints are removed. A trained
  17-class iMeshSegNet model is provided in “*./checkpoints*” (see [Trained model](#trained-model)).

Installation
------------

The Python environment is managed with [uv](https://docs.astral.sh/uv/). Install uv first
(see its [installation page](https://docs.astral.sh/uv/getting-started/installation/)), e.g.

<pre><code>curl -LsSf https://astral.sh/uv/install.sh | sh</code></pre>

Then, in the folder of this repository, run one of

| Command | Installs | For |
|---------|----------|-----|
| `uv sync --extra cuda` | PyTorch with CUDA 12.6 | a machine with an NVIDIA GPU |
| `uv sync --extra cpu` | PyTorch for CPU | a machine without a GPU |
| `uv sync --extra cuda --extra svm` | PyTorch with CUDA 12.6 and [cuML](https://docs.rapids.ai/) (about 10 GB in total) | only needed for `tools/teeth3ds_to_vtp.py --method svm` |

`uv sync` downloads a suitable Python (3.12 or newer) if needed, creates the environment in
“*.venv*” inside this folder, and installs the exact package versions listed in *uv.lock*.
Choose one row; running `uv sync` again with another row switches the
environment. `cpu` cannot be combined with `cuda` or `svm`.

Run the scripts with `uv run --no-sync python <script>` (`--no-sync` keeps the environment
as you installed it), or activate the environment first:

<pre><code>source .venv/bin/activate
python train.py</code></pre>

To check the installation:

<pre><code>uv run --no-sync python -c "import torch; print(torch.__version__, torch.cuda.is_available())"</code></pre>

The packages are declared in *pyproject.toml*. To add a package use `uv add <package>`; to
update the versions in *uv.lock* use `uv lock --upgrade`.

Structure
---------

<pre><code>configs/default.yaml     all settings
preprocess.py            labeled VTP scans -> training data
train.py                 training
test.py                  metrics on labeled VTP scans
predict.py               label unseen scans (with graph-cut refinement)
tools/teeth3ds_to_vtp.py  converts the public 3DTeethSeg'22 scans to labeled VTP files
docs/teeth3ds/           log of one complete training run
meshsegnet/
    imeshsegnet.py       iMeshSegNet
    meshsegnet.py        MeshSegNet
    data.py              dataset, input features, downsampling
    losses.py            loss and metrics
    postprocess.py       graph cut and upsampling
    utils.py             config and checkpoint loading</code></pre>

Configuration
-------------

All settings (paths, number of classes, epochs, batch size, ...) are in
*configs/default.yaml*, one section per script. There are two ways to change them, and
both work with every script:

<pre><code># 1. your own yaml file; it only needs the values that differ from default.yaml
uv run --no-sync python train.py --config configs/my_experiment.yaml

# 2. single values on the command line
uv run --no-sync python train.py train.epochs=50 train.batch_size=8</code></pre>

For example, *configs/my_experiment.yaml* could be

<pre><code>name: my_experiment
preprocess:
  input_dir: /path/to/my/scans
train:
  epochs: 200</code></pre>

`name` is the name of the experiment: everything a training produces is saved in
“*runs/&lt;name&gt;*”, and *test.py* and *predict.py* read the best checkpoint from there by
default.

Labels
------

The 17 classes come from the FDI tooth numbers. The upper and lower arches share the
classes.

| Class | Meaning |
|-------|---------|
| 0 | gingiva |
| 1 to 8 | FDI 11 to 18 (upper right) and FDI 31 to 38 (lower left) |
| 9 to 16 | FDI 21 to 28 (upper left) and FDI 41 to 48 (lower right) |

The model does not tell whether a scan is an upper or a lower arch. To get FDI numbers from
the predicted classes, use what you know about the scan:

| Predicted class | Upper scan | Lower scan |
|-----------------|------------|------------|
| 1 to 8 | FDI = class + 10 | FDI = class + 30 |
| 9 to 16 | FDI = class + 12 | FDI = class + 32 |

Training data
-------------

Unfortunately, we are unable to provide the data. To train with your own data, prepare one
folder of labeled scans in VTP (VTK polygonal data) format, one scan per file. The class of
each cell (see [Labels](#labels)) is stored as cell data named `Label`:

<pre><code>data/raw/
    scan_001.vtp        # celldata['Label']: 0 = gingiva, 1..16 = teeth
    scan_002.vtp
    ...</code></pre>

Upper and lower scans go into the same folder. If your cell data holds FDI tooth numbers
(0 = gingiva, 11 to 48 = teeth) instead of the classes, set `preprocess.fdi_labels=true`
and they are converted for you (see [Public data](#public-data-3dteethseg22-teeth3ds) for
an example). To read, write, and manipulate VTP files
programmingly, we use [vedo](https://github.com/marcomusy/vedo). If you need a GUI tool to
annotate and save VTP files, please refer to <https://github.com/Tai-Hsien/Mesh_Labeler>.

Public data: 3DTeethSeg'22 (Teeth3DS)
-------------------------------------

The scans of the [3DTeethSeg'22 challenge (Teeth3DS)](https://github.com/abenhamadou/3DTeethSeg22_challenge)
are public (download: <https://osf.io/xctdy/>) and can be used to try the whole workflow.
Please read the license of the dataset on its page before using it; at the time of
writing it is CC BY-NC-ND 4.0 (non-commercial research and education).

The dataset stores each scan as an OBJ file with one FDI tooth number per vertex.
*tools/teeth3ds_to_vtp.py* converts the scans to VTP files with one FDI number per cell
(`celldata['FDI']`), which is the raw data format described above:

<pre><code>uv run --no-sync python tools/teeth3ds_to_vtp.py --input-dir /path/to/3DTeethSeg --output-dir data/teeth3ds</code></pre>

It writes *data/teeth3ds/vtp_train* (1,200 scans) and *data/teeth3ds/vtp_test* (600 scans).
A cell whose three vertices have the same label keeps it. The cells near a boundary
between two labels get the label predicted at their centroid, with one of two methods:

| `--method` | Classifier | Needs |
|------------|------------|-------|
| `knn` (default) | 5 nearest vertices, weighted by distance | CPU |
| `svm` | RBF SVM | a GPU and [cuML](https://docs.rapids.ai/) (`uv sync --extra cuda --extra svm`) |

*configs/teeth3ds.yaml* holds the settings for this dataset (`label_name: FDI`,
`fdi_labels: true`). The remaining steps are the ones described below, e.g.

<pre><code>uv run --no-sync python preprocess.py --config configs/teeth3ds.yaml preprocess.input_dir=data/teeth3ds/vtp_train
uv run --no-sync torchrun --nproc_per_node=3 train.py --config configs/teeth3ds.yaml
uv run --no-sync python test.py --config configs/teeth3ds.yaml test.input_dir=data/teeth3ds/vtp_test</code></pre>

Results of one complete run (2,000 epochs, 5 h 24 min on 3 GPUs) on the 600 scans of the
test split, mean over scans and the 16 tooth classes, on the downsampled meshes without the
graph cut:

| | All | Upper | Lower |
|---|---|---|---|
| DSC | 0.914 | 0.924 | 0.904 |
| SEN | 0.930 | 0.940 | 0.919 |
| PPV | 0.931 | 0.942 | 0.921 |

The settings, the hardware, the log, the scores of each class, and a note on how to read
these numbers are in [docs/teeth3ds](docs/teeth3ds/README.md).

### Trained model

The checkpoint of this run is “*checkpoints/iMeshSegNet_17_classes_teeth3ds.tar*” (one
model for upper and lower arches, classes as in [Labels](#labels)). To use it, set the
checkpoint of *predict.py* or *test.py*:

<pre><code>uv run --no-sync python predict.py predict.checkpoint=checkpoints/iMeshSegNet_17_classes_teeth3ds.tar predict.input=scan.stl</code></pre>

The model was trained on the Teeth3DS scans only, so please also follow the license of that
dataset when you use it.

Pre-processing
--------------

<pre><code>uv run --no-sync python preprocess.py</code></pre>

*preprocess.py* reads the scans in `preprocess.input_dir` (*data/raw*), downsamples each scan
to about 10,000 cells (`preprocess.num_cells`), takes the label of each downsampled cell
from the nearest original cells, and splits the scans into a training and a validation set
(`preprocess.val_size`, 0.2 by default). Set `preprocess.label_name` if your cell data has
another name. The scans are processed in parallel (`preprocess.num_workers`). The output (in `preprocess.output_dir`) is

<pre><code>data/
    train/scan_001.npz ...
    val/scan_002.npz ...
    train_list.csv
    val_list.csv</code></pre>

The lists are CSV files with a header line followed by one *.npz* path per line, relative to
the folder of the list. Scans whose labels are outside 0 to 16 (`model.num_classes`) are
rejected. Each *.npz* file holds one mesh:

| Key | Shape | Type | Content |
|-----|-------|------|---------|
| points | (num_points, 3) | float32 | vertex coordinates |
| faces | (num_cells, 3) | int32 | vertex ids of each triangle |
| normals | (num_cells, 3) | float32 | cell normals |
| labels | (num_cells,) | uint8 | class of each cell (see [Labels](#labels)) |

Training
--------

<pre><code># single GPU
uv run --no-sync python train.py

# multiple GPUs (here 3)
uv run --no-sync torchrun --nproc_per_node=3 train.py</code></pre>

*train.py* reads the lists written by the pre-processing (`train.train_list`,
`train.val_list`). The number of features is 15, corresponding to cell vertices (9
elements), cell normal vector (3 elements), and the relative position (3 elements). During
training, all tooth cells and randomly selected gingival cells form the 9,000-cell inputs
(`train.patch_size`). Each training mesh is also randomly scaled (0.8 to 1.2 per axis),
mirrored (the left and right classes are swapped), and rotated. The batch size and the number of
data-loading workers are per GPU.

The outputs are saved in “*runs/&lt;name&gt;*”:

<pre><code>runs/imeshsegnet_17_classes/
    latest.tar       latest checkpoint
    best.tar         checkpoint with the best validation DSC
    log.csv          loss and metrics of each epoch
    config.yaml      the settings that were used
    tensorboard/</code></pre>

Running the same command again resumes from the latest checkpoint. The training curves can
be viewed with

<pre><code>uv run --no-sync tensorboard --logdir runs</code></pre>

Testing
-------

<pre><code>uv run --no-sync python test.py</code></pre>

*test.py* tests a trained model (`test.checkpoint`) on a folder of labeled VTP files
(`test.input_dir`) and displays the metrics (DSC, SEN, PPV). The VTP files are labeled in
the same way as the raw training data (same `preprocess.label_name` and
`preprocess.fdi_labels`) and are downsampled in the same way. The pre-processing does not make a test set: keep the test scans out of *data/raw* and
put them in their own folder, e.g.

<pre><code>data/test/
    scan_101.vtp
    scan_102.vtp
    ...</code></pre>

The predictions and the reports are saved in “*runs/&lt;name&gt;/test*” (`test.output_dir`).

Predicting unseen intraoral scans
---------------------------------

<pre><code>uv run --no-sync python predict.py predict.input=scan.stl</code></pre>

To try it right after the installation, use the [trained model](#trained-model) and the
example scan “*Example.stl*” of this repository:

<pre><code>uv run --no-sync python predict.py predict.checkpoint=checkpoints/iMeshSegNet_17_classes_teeth3ds.tar predict.input=Example.stl</code></pre>

*predict.py* predicts the tooth labeling on unseen intraoral scans. `predict.input` is one
mesh file or a folder of mesh files. Without `predict.checkpoint`, the best checkpoint of your
own training (“*runs/&lt;name&gt;/best.tar*”) is used. The mesh is downsampled if the number of cells is larger
than 10,000. The prediction is then refined with the multi-label graph-cut method described
in our *IEEE Transactions on Medical Imaging* publication, implemented by the python package
[pygco](https://github.com/amueller/gco_python), and the refined labels are mapped back to
the original mesh (`predict.upsampling`: `KNN`, the default, or `SVM`, which is much slower
on large meshes). To limit the size of the output, set `predict.max_cells` (e.g. 50000):
a larger mesh is then first reduced to that number of cells. The outputs are saved in `predict.output_dir` (*outputs*):

<pre><code>outputs/
    scan_d_predicted.vtp            downsampled mesh, labels of the network
    scan_d_predicted_refined.vtp    downsampled mesh, labels after the graph cut
    scan_predicted_refined.vtp      original mesh, labels after the graph cut</code></pre>

With `predict.graph_cut=false`, only the first file is written.

Previous MeshSegNet model
-------------------------

MeshSegNet is still available in *meshsegnet/meshsegnet.py*. It takes the adjacency matrices
A<sub>S</sub> and A<sub>L</sub> as extra inputs. The scripts in this version
use iMeshSegNet; the scripts and the trained 15-class models for MeshSegNet are
available in the git history of this repository.

License
--------

The code is released under MIT License (see LICENSE file for details).

Citation
--------

If you find our work useful in your research, please cite:

* T.-H. Wu et al., "Two-Stage Mesh Deep Learning for Automated Tooth Segmentation and Landmark Localization on 3D Intraoral Scans," in IEEE Transactions on Medical Imaging, vol. 41, no. 11, pp. 3158-3166, Nov. 2022, doi: 10.1109/TMI.2022.3180343.
* C. Lian et al., "Deep Multi-Scale Mesh Feature Learning for Automated Labeling of Raw Dental Surfaces From 3D Intraoral Scanners," in IEEE Transactions on Medical Imaging, vol. 39, no. 7, pp. 2440-2450, July 2020, doi: 10.1109/TMI.2020.2971730.
* Lian C. et al. (2019) MeshSNet: Deep Multi-scale Mesh Feature Learning for End-to-End Tooth Labeling on 3D Dental Surfaces. In: Shen D. et al. (eds) Medical Image Computing and Computer Assisted Intervention – MICCAI 2019. MICCAI 2019. Lecture Notes in Computer Science, vol 11769. Springer, Cham. https://doi.org/10.1007/978-3-030-32226-7_93
* Wu TH. et al. (2021) Machine (Deep) Learning for Orthodontic CAD/CAM Technologies. In: Ko CC., Shen D., Wang L. (eds) Machine Learning in Dentistry. Springer, Cham. https://doi.org/10.1007/978-3-030-71881-7_10
