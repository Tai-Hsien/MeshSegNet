'''
Predicts the tooth labels of unseen intraoral scans. With predict.graph_cut = true, the
prediction is also refined by the multi-label graph cut (pygco) and mapped back to the
original mesh. Settings: section "predict" of configs/default.yaml.

Usage:
    python predict.py [--config my.yaml] [predict.input=scan.stl ...]

Outputs (in predict.output_dir):
    <name>_d_predicted.vtp          downsampled mesh, labels of the network
    <name>_d_predicted_refined.vtp  downsampled mesh, labels after the graph cut
    <name>_predicted_refined.vtp    original mesh (see predict.max_cells), labels after the graph cut
'''
import os
import time
import numpy as np
import torch
import vedo
from meshsegnet.data import compute_features, downsample
from meshsegnet import utils

if __name__ == '__main__':

    cfg = utils.load_config('Predict the tooth labels of unseen intraoral scans')
    args = cfg.predict

    if os.path.isdir(args.input):
        input_paths = sorted(os.path.join(args.input, f) for f in os.listdir(args.input))
    else:
        input_paths = [args.input]
    os.makedirs(args.output_dir, exist_ok=True)

    if torch.cuda.is_available():
        torch.cuda.set_device(utils.get_avail_gpu())
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = utils.load_model(cfg, args.checkpoint, device)

    with torch.no_grad():
        for input_path in input_paths:

            start_time = time.time()
            sample_name = os.path.splitext(os.path.basename(input_path))[0]

            print('Predicting: {}'.format(input_path))
            mesh = vedo.load(input_path)

            print('\tDownsampling...')
            mesh_d, _ = downsample(mesh, cfg.preprocess.num_cells)

            print('\tPredicting...')
            mesh_d.compute_normals()
            cell_ids = np.array(mesh_d.cells)
            normals = mesh_d.celldata['Normals'].copy()
            X = compute_features(mesh_d.vertices, cell_ids, normals)
            X = torch.from_numpy(X.T[None]).to(device, dtype=torch.float)
            prob = model(X)[0].cpu().numpy()

            mesh2 = mesh_d.clone()
            mesh2.celldata['Label'] = prob.argmax(axis=-1).astype('int32')
            vedo.write(mesh2, os.path.join(args.output_dir, '{}_d_predicted.vtp'.format(sample_name)))

            if args.graph_cut:
                from meshsegnet.postprocess import graph_cut, upsample

                print('\tRefining by pygco...')
                barycenters = mesh_d.vertices[cell_ids].mean(axis=1)
                refine_labels = graph_cut(prob, cell_ids, normals, barycenters)

                mesh3 = mesh_d.clone()
                mesh3.celldata['Label'] = refine_labels
                vedo.write(mesh3, os.path.join(args.output_dir, '{}_d_predicted_refined.vtp'.format(sample_name)))

                # upsampling to original resolution
                print('\tUpsampling...')
                if 0 < args.max_cells < mesh.ncells:
                    mesh.decimate(fraction=args.max_cells / mesh.ncells)
                    print('\tOriginal contains too many cells, simplified to {} cells'.format(mesh.ncells))
                fine_barycenters = mesh.vertices[np.array(mesh.cells)].mean(axis=1)
                mesh.celldata['Label'] = upsample(barycenters, refine_labels, fine_barycenters, args.upsampling)
                vedo.write(mesh, os.path.join(args.output_dir, '{}_predicted_refined.vtp'.format(sample_name)))

            print('{} completed'.format(input_path))
            print('\tcomputing time: {0:.2f} sec'.format(time.time() - start_time))
