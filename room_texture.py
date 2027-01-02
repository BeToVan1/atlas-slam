"""Build one texture atlas from the visible parts of aligned RGB-D photos."""
import cv2
import numpy as np
from scipy.sparse import csr_matrix

from surface_view import camera_path


def project(xyz, pose, lens):
    """Project ATLAS world points into a recorded image, retaining forward depth."""
    fx, fy, cx, cy = lens
    x, y, z = ((xyz - pose[:, 3]) @ pose[:, :3]).T
    forward = np.maximum(.05, z)
    return np.column_stack((cx + fx*x/forward, cy - fy*y/forward, z))


def photo_scores(centers, pose, lens, mm):
    """Reject triangles whose centers fall behind or in front of the recorded surface."""
    h, w = mm.shape
    x, y, z = project(centers, pose, lens).T
    margin = np.minimum.reduce((x, w-1-x, y, h-1-y))
    ids = np.flatnonzero((z > .05) & (margin >= 2))
    u, v = np.rint(x[ids]).astype(int), np.rint(y[ids]).astype(int)
    depth = mm[v, u] * .001
    error = np.abs(depth - z[ids])
    valid = (depth > 0) & (error < .035 + .015*z[ids])
    # Favor the interior of a photo and surfaces consistent with its depth.
    scores = np.zeros(len(centers), np.float32)
    scores[ids] = valid * np.exp(-error/.05) * np.minimum(1, margin[ids]/(.16*h))
    return scores


def choose_photos(faces, scores):
    # Smooth votes across faces sharing vertices to reduce texture seams.
    incidence = csr_matrix((np.ones(faces.size, np.float32), faces.ravel(),
                            np.arange(0, faces.size+1, 3)))
    neighbors = incidence @ incidence.T
    neighbors = neighbors.multiply(1 / np.asarray(neighbors.sum(axis=1))).tocsr()
    preference = scores
    for _ in range(10):
        preference = neighbors @ preference
    # Let nearby faces vote for a common photo to reduce texture seams.
    # Each face can only use photos that passed its own visibility check.
    valid = scores > 0
    visible = valid.any(axis=1)
    preference *= valid
    preference /= np.maximum(preference.max(axis=1, keepdims=True), .001)
    labels = np.argmax(preference, axis=1)
    for _ in range(3):
        votes = np.zeros_like(preference)
        votes[np.arange(len(labels)), labels] = visible
        support = neighbors @ votes
        support *= 2.5
        support += preference
        support *= valid
        labels = np.argmax(support, axis=1)
    labels[~visible] = -1
    return labels


def texture_capacity(face_count, w, h, *, table_mib=80):
    # Limit memory and fit coordinates in unsigned 16-bit sixteenths of a pixel.
    columns = min(6, 4096 // w)
    # Each photo needs one float per face. Several tables can coexist.
    if table_mib < 1:
        raise ValueError("Texture table budget must be positive")
    budget = (table_mib * 1024**2) // (4 * max(1, face_count))
    return min(60, columns * (4096 // h), max(1, budget))


def texture_mesh(mesh, colors, scan, folder, indices=None, *, table_mib=80):
    """Keep each triangle fixed and give its three corners coordinates in one photo."""
    xyz, normals, faces = mesh
    path = camera_path(scan)
    w, h = path["width"], path["height"]
    columns = min(6, 4096 // w)
    capacity = texture_capacity(len(faces), w, h, table_mib=table_mib)
    poses = np.asarray(path["poses"]).reshape(-1, 3, 4)
    if indices is None:
        indices = np.linspace(0, len(poses)-1, min(len(poses), capacity), dtype=int)
    if not 1 <= len(indices) <= capacity or min(indices) < 0 or max(indices) >= len(poses):
        raise ValueError("Invalid selection of texture images")
    columns = min(columns, len(indices))
    rows = (len(indices) + columns - 1) // columns
    # OBJ looks along -Z. The recorded camera poses use +Z.
    world = xyz * np.array([1., 1., -1.])
    centers = world[faces].mean(axis=1)
    scores = np.empty((len(faces), len(indices)), dtype=np.float32)
    with scan.open("rb") as stream:
        for k, i in enumerate(indices):
            stream.seek(44 + int(i)*(104 + 2*w*h) + 104)
            mm = np.frombuffer(stream.read(2*w*h), "<u2").reshape(h, w)
            scores[:, k] = photo_scores(centers, poses[i], path["lens"], mm)
    # Favor a small set of key views. Use intermediate shots where they fit better.
    scores[:, 1::2] *= .75
    labels = choose_photos(faces, scores)

    atlas = np.zeros((rows*h, columns*w, 3), dtype=np.uint8)
    # (0,0) is reserved for triangles that retain their fused vertex colors.
    uv = np.zeros((len(faces), 3, 2), dtype=np.float32)
    for k, i in enumerate(indices):
        chosen = np.flatnonzero(labels == k)
        if not len(chosen):
            continue
        points = world[faces[chosen]].reshape(-1, 3)
        corners = project(points, poses[i], path["lens"]).reshape(-1, 3, 3)
        xy = corners[:, :, :2]
        inside = np.all((xy >= 2) & (xy <= [w-3, h-3]), axis=(1, 2))
        keep = inside & np.all(corners[:, :, 2] > .05, axis=1)
        chosen, xy = chosen[keep], xy[keep]
        photo = cv2.imread(str(folder / f"color_{i}.png"))
        if photo is None or photo.shape != (h, w, 3):
            raise ValueError(f"Missing or misaligned photo {i}")
        # Include only used patches plus one pixel for bilinear filtering.
        mask = np.zeros((h, w), np.uint8)
        for triangle in np.rint(xy).astype(np.int32):
            cv2.fillConvexPoly(mask, triangle, 255)
        # Correct gradual exposure changes using the fused colors as a reference.
        # Average only the color difference so the photo keeps fine details.
        u, v = np.rint(xy.reshape(-1, 2)).astype(int).T
        offset = np.zeros((h, w, 4), np.float32)
        reference = colors[faces[chosen].ravel(), ::-1].astype(np.float32)
        offset[v, u, :3] = np.clip(reference - photo[v, u], -60, 60)
        offset[v, u, 3] = 1
        blurred = cv2.GaussianBlur(offset, (0, 0), 14)
        bias = blurred[:, :, :3] / np.maximum(blurred[:, :, 3:], .0001)
        photo = np.clip(photo + .85 * bias, 0, 255).astype(np.uint8)
        photo[cv2.dilate(mask, np.ones((3, 3), np.uint8)) == 0] = 0
        left, top = k % columns*w, k // columns*h
        atlas[top:top+h, left:left+w] = photo[:, :, ::-1]
        uv[chosen] = xy + [left, top]

    # At a seam, the same position needs two different UVs. Split only those vertices.
    keys = np.column_stack((faces.ravel(), np.rint(uv.reshape(-1, 2)*16).astype("<u2")))
    vertices, ids = np.unique(keys, axis=0, return_inverse=True)
    selected = vertices[:, 0]
    mapped = xyz[selected], normals[selected], ids.astype("<u4").reshape(-1, 3)
    return mapped, colors[selected], vertices[:, 1:].astype("<u2"), atlas
