'''
3DTeethSeg'22 (Teeth3DS) scans (.obj + .json) -> .vtp files with the FDI tooth number of each
point (pointdata['FDI']) and of each cell (celldata['FDI']); 0 = gingiva, 11..48 = teeth.

The dataset labels the vertices, but iMeshSegNet needs one label per cell. A cell whose three
vertices have the same label keeps it. The cells near a boundary between two labels (within
--band mm) get the label predicted at their centroid by a classifier fitted on the vertices:

    --method knn   5 nearest vertices weighted by 1/distance (CPU, scikit-learn)
    --method svm   RBF SVM (GPU, needs cuML, which is not installed by this repository)

Expected input (the downloaded data parts, unzipped into one folder):

    <input-dir>/
        train_part_1/lower/<id>/<id>_lower.obj, <id>_lower.json
        train_part_1/upper/<id>/<id>_upper.obj, <id>_upper.json
        ...
        test_part_1/...

Output: <output-dir>/vtp_train/<id>_lower.vtp ... and <output-dir>/vtp_test/...
Existing files are skipped, so an interrupted run can be started again.

Usage:
    python tools/teeth3ds_to_vtp.py --input-dir /path/to/3DTeethSeg --output-dir data/teeth3ds
'''
import argparse
import glob
import json
import os

import numpy as np
import vtk
from scipy.spatial import cKDTree
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

C, GAMMA = 10.0, 1000.0   # SVM; gamma is in units of the scan's coordinate std (xyz are standardized per scan)
N_FAR = 3000              # SVM; random vertices from outside the band added to the training set
SPLITS = {'train_part_*': 'vtp_train', 'test_part_*': 'vtp_test'}


def read_obj(path):
    v, f = [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith('v '):
                v.append(line.split()[1:4])
            elif line.startswith('f '):
                p = line.split()
                assert len(p) == 4, f'non-triangle face in {path}'
                f.append([s.split('/')[0] for s in p[1:]])
    return np.array(v, dtype=np.float64), np.array(f, dtype=np.int64) - 1


def cell_labels(V, F, pl, method, band, seed=0):
    '''
    V [num_points, 3], F [num_cells, 3], pl [num_points] point labels -> [num_cells] cell labels
    '''
    vl = pl[F]
    out = vl[:, 0].copy()
    mixed = ~((vl[:, 0] == vl[:, 1]) & (vl[:, 1] == vl[:, 2]))
    if not mixed.any():
        return out
    tree = cKDTree(V[np.unique(F[mixed])])  # vertices on a label boundary
    cent = V[F].mean(1)
    todo = tree.query(cent)[0] < band

    if method == 'knn':
        from sklearn.neighbors import KNeighborsClassifier
        clf = KNeighborsClassifier(n_neighbors=5, weights='distance')
        clf.fit(V, pl)
        out[todo] = clf.predict(cent[todo])
    else:
        try:
            from cuml.svm import SVC
        except ImportError:
            raise SystemExit('--method svm needs cuML (https://docs.rapids.ai/install) and a GPU; use --method knn instead')
        near = tree.query(V)[0] < band
        far = np.flatnonzero(~near)
        far = np.random.default_rng(seed).choice(far, min(N_FAR, len(far)), replace=False)
        train = np.concatenate([np.flatnonzero(near), far])
        mu, s = V.mean(0), V.std()
        clf = SVC(C=C, gamma=GAMMA, kernel='rbf', decision_function_shape='ovo')
        clf.fit(((V[train] - mu) / s).astype(np.float32), pl[train].astype(np.float32))
        out[todo] = np.asarray(clf.predict(((cent[todo] - mu) / s).astype(np.float32))).astype(int)
    return out


def write_vtp(path, V, F, point_labels, cell_labels):
    pts = vtk.vtkPoints()
    pts.SetData(numpy_to_vtk(V.astype(np.float32), deep=True))
    cells = vtk.vtkCellArray()
    offsets = np.arange(0, 3 * len(F) + 1, 3, dtype=np.int64)
    cells.SetData(numpy_to_vtkIdTypeArray(offsets, deep=True),
                  numpy_to_vtkIdTypeArray(F.ravel().astype(np.int64), deep=True))
    poly = vtk.vtkPolyData()
    poly.SetPoints(pts)
    poly.SetPolys(cells)
    for data, lab in ((poly.GetPointData(), point_labels), (poly.GetCellData(), cell_labels)):
        arr = numpy_to_vtk(lab.astype(np.float64), deep=True)
        arr.SetName('FDI')
        data.AddArray(arr)
        data.SetActiveScalars('FDI')
    writer = vtk.vtkXMLPolyDataWriter()
    writer.SetFileName(path)
    writer.SetInputData(poly)
    assert writer.Write() == 1, f'write failed: {path}'


def main():
    parser = argparse.ArgumentParser(description="3DTeethSeg'22 (Teeth3DS) .obj + .json -> labeled .vtp")
    parser.add_argument('--input-dir', required=True, help='folder with train_part_* and test_part_*')
    parser.add_argument('--output-dir', required=True, help='vtp_train/ and vtp_test/ are written here')
    parser.add_argument('--method', choices=['knn', 'svm'], default='knn',
                        help='how the cells near a label boundary are labeled: knn (CPU, default) or svm (GPU, needs cuML)')
    parser.add_argument('--band', type=float, default=1.0,
                        help='distance (mm) around the label boundaries where the classifier is used (default: 1.0)')
    args = parser.parse_args()

    for pattern, split in SPLITS.items():
        out_dir = os.path.join(args.output_dir, split)
        os.makedirs(out_dir, exist_ok=True)
        objs = sorted(glob.glob(os.path.join(args.input_dir, pattern, '*', '*', '*.obj')))
        for i, obj in enumerate(objs):
            out = os.path.join(out_dir, os.path.basename(obj)[:-4] + '.vtp')
            if os.path.exists(out):
                continue
            V, F = read_obj(obj)
            V = V.astype(np.float32).astype(np.float64)   # same precision as stored in the vtp
            fdi = np.array(json.load(open(obj[:-4] + '.json'))['labels'])
            assert len(fdi) == len(V), f'label count != vertex count in {obj}'
            write_vtp(out + '.tmp', V, F, fdi, cell_labels(V, F, fdi, args.method, args.band))
            os.replace(out + '.tmp', out)
            print(f'{split} {i + 1}/{len(objs)} {out}', flush=True)


if __name__ == '__main__':
    main()
