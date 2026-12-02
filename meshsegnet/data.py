import os
from torch.utils.data import Dataset
import pandas as pd
import torch
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

def fdi_to_class(fdi):
    """
    FDI tooth numbers (0 = gingiva, 11..18, 21..28, 31..38, 41..48) -> classes 0..16:
    11..18 and 31..38 -> 1..8, 21..28 and 41..48 -> 9..16
    """
    fdi = np.asarray(fdi).astype('int32')
    quadrant, tooth = fdi // 10, fdi % 10
    valid = (fdi == 0) | ((quadrant >= 1) & (quadrant <= 4) & (tooth >= 1) & (tooth <= 8))
    if not valid.all():
        raise ValueError('not FDI tooth numbers: {}'.format(np.unique(fdi[~valid])))
    return np.where(fdi == 0, 0, tooth + 8 * ((quadrant == 2) | (quadrant == 4)))


def compute_features(vertices, faces, normals):
    """
    15 features per cell, used for training, testing and predicting:
    9 vertex coordinates, 3 barycenter coordinates and 3 normal components.
    """
    vertices = vertices - vertices.mean(axis=0)
    cells = vertices[faces].reshape(-1, 9)
    barycenters = vertices[faces].mean(axis=1)
    cells = (cells - np.tile(vertices.mean(axis=0), 3)) / np.tile(vertices.std(axis=0), 3)
    barycenters = (barycenters - vertices.min(axis=0)) / (vertices.max(axis=0) - vertices.min(axis=0))
    normals = (normals - normals.mean(axis=0)) / normals.std(axis=0)
    return np.column_stack((cells, barycenters, normals)).astype('float32')


def downsample(mesh, num_cells, labels=None):
    """
    Downsamples a vedo mesh to about num_cells cells. The labels of the downsampled cells are
    the majority of the 3 nearest original cells.
    """
    mesh_d = mesh.clone()
    if mesh.ncells > num_cells:
        mesh_d.decimate(fraction=num_cells / mesh.ncells)
        if labels is not None:
            neigh = KNeighborsClassifier(n_neighbors=3)
            neigh.fit(mesh.cell_centers().coordinates, labels)
            labels = neigh.predict(mesh_d.cell_centers().coordinates)
    return mesh_d, labels


class Npz_Mesh_Dataset(Dataset):
    """
    Reads pre-processed meshes stored as .npz files. data_list_path is a csv file with a header
    line followed by one .npz path per line (absolute, or relative to the folder of the csv file). Each .npz file holds one mesh (about 10,000 cells):
        points  (num_points, 3) float32  vertex coordinates
        faces   (num_cells, 3)  int32    vertex ids of each triangle
        normals (num_cells, 3)  float32  cell normals
        labels  (num_cells,)    uint8    class of each cell

    Labels (17 classes; upper and lower arches share the classes), from the FDI tooth numbers:
        0      gingiva
        1..8   FDI 11..18 (upper right) and 31..38 (lower left)
        9..16  FDI 21..28 (upper left) and 41..48 (lower right)

    augment=True adds, each with probability 0.5: a random scaling (0.8 to 1.2 per axis), a
    mirroring (the left and right classes are swapped, so it needs the 17 classes above), and a
    random rotation about each of x, y and z (+-180 degrees).
    """
    def __init__(self, data_list_path, patch_size=9000, augment=False):
        self.data_list = pd.read_csv(data_list_path)
        self.data_dir = os.path.dirname(data_list_path)
        self.patch_size = patch_size
        self.augment = augment

    def __len__(self):
        return self.data_list.shape[0]

    def __getitem__(self, idx):
        data = np.load(os.path.join(self.data_dir, self.data_list.iloc[idx, 0]))
        vertices, ids, normals, labels = data['points'], data['faces'], data['normals'], data['labels'].astype('int32')

        if self.augment:
            if np.random.rand() < 0.5:  # random scaling of each axis
                scale = np.random.uniform(0.8, 1.2, size=3).astype('float32')
                vertices = vertices * scale
                normals = normals / scale
                # degenerate cells have zero normals; keep them zero
                normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
            if np.random.rand() < 0.5:  # mirroring swaps left and right: classes 1..8 <-> 9..16
                mirror = np.array([-1, 1, 1], dtype='float32')
                vertices = vertices * mirror
                normals = normals * mirror
                ids = ids[:, [0, 2, 1]]  # keep the vertex order consistent with the normals
                labels = np.where(labels > 8, labels - 8, np.where(labels > 0, labels + 8, 0))
            T = np.eye(3, dtype='float32')
            for axis in range(3):
                if np.random.rand() < 0.5:
                    angle = np.random.uniform(-np.pi, np.pi)
                    c, s = np.cos(angle), np.sin(angle)
                    i, j = [a for a in range(3) if a != axis]
                    R = np.eye(3, dtype='float32')
                    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
                    T = R @ T
            vertices = vertices @ T.T
            normals = normals @ T.T

        X = compute_features(vertices, ids, normals)

        # patch: all tooth cells first, then fill with gingiva cells
        positive_idx = np.argwhere(labels > 0)[:, 0]
        negative_idx = np.argwhere(labels == 0)[:, 0]
        if len(positive_idx) > self.patch_size:
            selected_idx = np.random.choice(positive_idx, size=self.patch_size, replace=False)
        else:
            num_negative = self.patch_size - len(positive_idx)
            if len(negative_idx) == 0:  # partial scan without gingiva: fill with repeated tooth cells
                negative_idx = positive_idx
            negative_selected_idx = np.random.choice(negative_idx, size=num_negative,
                                                     replace=num_negative > len(negative_idx))
            selected_idx = np.concatenate((positive_idx, negative_selected_idx))
        selected_idx = np.sort(selected_idx, axis=None)

        return {'cells': torch.from_numpy(X[selected_idx].T.copy()),
                'labels': torch.from_numpy(labels[selected_idx].reshape(1, -1))}
