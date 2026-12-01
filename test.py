'''
Tests a trained model on a folder of labeled .vtp scans (labeled like the raw training
data, see preprocess.label_name and preprocess.fdi_labels) and reports DSC, SEN and PPV of each tooth class.
Settings: section "test" of configs/default.yaml.

Usage:
    python test.py [--config my.yaml] [test.input_dir=data/test ...]
'''
import os
import glob
import numpy as np
import torch
import torch.nn as nn
import vedo
import pandas as pd
from meshsegnet.data import compute_features, downsample, fdi_to_class
from meshsegnet.losses import DSC, SEN, PPV
from meshsegnet import utils

if __name__ == '__main__':

    cfg = utils.load_config('Test a trained model on labeled .vtp scans')
    args = cfg.test
    num_classes = cfg.model.num_classes

    if torch.cuda.is_available():
        torch.cuda.set_device(utils.get_avail_gpu()) # assign which gpu will be used (only linux works)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = utils.load_model(cfg, args.checkpoint, device)

    test_list = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(args.input_dir, '*.vtp')))
    os.makedirs(args.output_dir, exist_ok=True)

    dsc, sen, ppv = [], [], []
    with torch.no_grad():
        for name in test_list:

            print('Predicting: {}.vtp'.format(name))
            mesh = vedo.load(os.path.join(args.input_dir, name + '.vtp'))
            labels = np.asarray(mesh.celldata[cfg.preprocess.label_name]).astype('int32').reshape(-1)
            if cfg.preprocess.fdi_labels:
                labels = fdi_to_class(labels)

            # downsampling, same as preprocess.py
            mesh, labels = downsample(mesh, cfg.preprocess.num_cells, labels)

            mesh.compute_normals()
            X = compute_features(mesh.vertices, np.array(mesh.cells), mesh.celldata['Normals'])
            X = torch.from_numpy(X.T[None]).to(device, dtype=torch.float)
            predicted_labels = model(X)[0].argmax(dim=-1).cpu()

            # output predicted labels
            mesh2 = mesh.clone()
            mesh2.celldata['Label'] = predicted_labels.numpy().astype('int32')
            vedo.write(mesh2, os.path.join(args.output_dir, '{}_predicted.vtp'.format(name)))

            one_hot_predicted_labels = nn.functional.one_hot(predicted_labels, num_classes=num_classes)
            one_hot_labels = nn.functional.one_hot(torch.from_numpy(labels).long(), num_classes=num_classes)
            dsc.append(DSC(one_hot_predicted_labels, one_hot_labels))
            sen.append(SEN(one_hot_predicted_labels, one_hot_labels))
            ppv.append(PPV(one_hot_predicted_labels, one_hot_labels))

    columns = ['label {}'.format(i) for i in range(1, num_classes)]
    for metric, values in (('DSC', dsc), ('SEN', sen), ('PPV', ppv)):
        report = pd.DataFrame(data=np.asarray(values), index=test_list, columns=columns)
        print(metric)
        print(report)
        print(report.describe())
        report.to_csv(os.path.join(args.output_dir, 'test_{}_report.csv'.format(metric)), header=True, index=True)
