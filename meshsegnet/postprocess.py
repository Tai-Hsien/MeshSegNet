import numpy as np
from pygco import cut_from_graph
from sklearn.svm import SVC  # replace with: from thundersvm import SVC
from sklearn.neighbors import KNeighborsClassifier


def graph_cut(prob, cell_ids, normals, barycenters, lambda_c=30, round_factor=100):
    '''
    Refines the labels with the multi-label graph cut.
    inputs:
        prob        [num_cells, num_classes] probabilities predicted by the network
        cell_ids    [num_cells, 3] vertex ids of each triangle
        normals     [num_cells, 3] cell normals
        barycenters [num_cells, 3] cell barycenters
    output:
        refined labels [num_cells]
    '''
    num_classes = prob.shape[1]
    unaries = (-round_factor * np.log10(np.maximum(prob, 1.0e-6))).astype(np.int32)
    pairwise = (1 - np.eye(num_classes, dtype=np.int32))

    # neighbors = cells sharing exactly one edge (two vertices)
    cell_edges = np.sort(cell_ids[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    order = np.lexsort((cell_edges[:, 1], cell_edges[:, 0]))
    cell_edges = cell_edges[order]
    owner = order // 3  # cell that each sorted edge belongs to
    pairs = []
    shift = 1  # >1 only matters for edges shared by more than two cells
    while True:
        same = (cell_edges[:-shift] == cell_edges[shift:]).all(axis=1)
        if not same.any():
            break
        pairs.append(np.column_stack((owner[:-shift][same], owner[shift:][same])))
        shift += 1
    pairs = np.sort(np.concatenate(pairs), axis=1)
    pairs, num_shared = np.unique(pairs, axis=0, return_counts=True)
    pairs = pairs[(num_shared == 1) & (pairs[:, 0] != pairs[:, 1])]
    i_node, i_nei = pairs[:, 0], pairs[:, 1]

    n_dot = (normals[i_node] * normals[i_nei]).sum(axis=1)
    cos_theta = (n_dot / np.linalg.norm(normals[i_node], axis=1) /
                 np.linalg.norm(normals[i_nei], axis=1))
    cos_theta = np.clip(cos_theta, -1.0, 0.9999)
    theta = np.maximum(np.arccos(cos_theta), 1.0e-6)  # guard log10(0)
    phi = np.linalg.norm(barycenters[i_node] - barycenters[i_nei], axis=1)
    beta = np.where(theta > np.pi / 2.0, 1.0, 1 + np.abs(n_dot))
    w = -beta * np.log10(theta / np.pi) * phi
    edges = np.column_stack((i_node, i_nei, w)).astype(np.float64)
    edges[:, 2] *= lambda_c * round_factor
    edges = edges.astype(np.int32)

    return cut_from_graph(edges, unaries, pairwise)


def upsample(barycenters, labels, fine_barycenters, method='KNN'):
    '''
    Labels of the cells of the original mesh (fine_barycenters) from the labeled cells of the
    downsampled mesh (barycenters, labels). method: KNN or SVM
    '''
    if method == 'SVM':
        clf = SVC(kernel='rbf', gamma='auto')
    elif method == 'KNN':
        clf = KNeighborsClassifier(n_neighbors=3, weights='distance')
    else:
        raise ValueError("upsampling must be 'KNN' or 'SVM', not '{}'".format(method))
    clf.fit(barycenters, labels)
    return clf.predict(fine_barycenters)
