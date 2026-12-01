'''
Labeled intraoral scans (.vtp) -> .npz files and csv lists for train.py.

Expected raw dataset: one folder of .vtp files, one scan per file, with the class of each
cell (0 = gingiva, 1..16 = teeth, see README) stored as cell data, e.g. celldata['Label'].
FDI tooth numbers (0, 11..48) are also accepted with preprocess.fdi_labels = true.

Each scan is downsampled; the scans are split into a training and a validation set.
Settings: section "preprocess" of configs/default.yaml.

Usage:
    python preprocess.py [--config my.yaml] [preprocess.input_dir=data/raw ...]
'''
import os
import glob
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import vedo
from sklearn.model_selection import train_test_split
from meshsegnet.data import downsample, fdi_to_class
from meshsegnet.utils import load_config


def preprocess(vtp_file, npz_file, label_name, fdi_labels, num_cells, num_classes):
    mesh = vedo.load(vtp_file)
    if label_name not in mesh.celldata.keys():
        raise ValueError("{}: no cell data named '{}'".format(vtp_file, label_name))
    if any(len(c) != 3 for c in mesh.cells):
        raise ValueError('{}: not a triangle mesh'.format(vtp_file))
    labels = np.asarray(mesh.celldata[label_name]).reshape(-1)
    if fdi_labels:
        try:
            labels = fdi_to_class(labels)
        except ValueError as e:
            raise ValueError('{}: {}'.format(vtp_file, e))
    if labels.min() < 0 or labels.max() >= num_classes:
        raise ValueError('{}: labels must be in 0..{}, found {}..{}'.format(
            vtp_file, num_classes - 1, labels.min(), labels.max()))
    mesh_d, labels = downsample(mesh, num_cells, labels)
    mesh_d.compute_normals()
    np.savez(npz_file,
             points=mesh_d.vertices.astype('float32'),
             faces=np.array(mesh_d.cells, dtype='int32'),
             normals=mesh_d.celldata['Normals'].astype('float32'),
             labels=labels.astype('uint8'))


if __name__ == '__main__':

    cfg = load_config('Labeled .vtp scans -> .npz files and csv lists for training')
    args = cfg.preprocess

    vtp_files = sorted(glob.glob(os.path.join(args.input_dir, '*.vtp')))
    print('{} scans found in {}'.format(len(vtp_files), args.input_dir))
    if len(vtp_files) < 2:
        raise SystemExit('At least 2 scans are needed (one for training, one for validation).')
    train_files, val_files = train_test_split(vtp_files, test_size=args.val_size, random_state=args.seed)

    with ProcessPoolExecutor(args.num_workers) as pool:
        for split, files in (('train', train_files), ('val', val_files)):
            os.makedirs(os.path.join(args.output_dir, split), exist_ok=True)
            names = [os.path.splitext(os.path.basename(vtp_file))[0] for vtp_file in files]
            jobs = [pool.submit(preprocess, vtp_file, os.path.join(args.output_dir, split, name + '.npz'),
                                args.label_name, args.fdi_labels, args.num_cells, cfg.model.num_classes)
                    for vtp_file, name in zip(files, names)]
            for i, (job, name) in enumerate(zip(jobs, names)):
                job.result()
                print('[{}] {}/{} {}'.format(split, i + 1, len(files), name), flush=True)
            with open(os.path.join(args.output_dir, '{}_list.csv'.format(split)), 'w') as f:  # paths relative to the list
                f.write('path\n' + ''.join('{}/{}.npz\n'.format(split, name) for name in names))
