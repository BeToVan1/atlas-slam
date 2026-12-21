"""Run after CTest: python odometry.py. Only evaluation reads poses.csv."""
import os
import numpy as np
from register import BUILD, local_scan, place, register, cKDTree

def compose(previous, delta):
    x, z, heading = previous
    dx, dz, turn = delta
    c, s = np.cos(heading), np.sin(heading)
    return np.array([x + c*dx + s*dz, z - s*dx + c*dz, heading + turn])

# Keep the same order for ties: yaw, then X, then Z.
SEARCH_WORKERS = min(8, os.cpu_count() or 1)
ANGLES = np.deg2rad(np.arange(-24, 25, 4))
OFFSETS = np.array([(x, 0, z) for x in np.arange(-.45, .46, .15)
                    for z in (-.2, 0., .2)])

def coarse_guess(reference, scan):
    # Keep holes in the organized grid until after sampling and normal estimation.
    sample = scan.reshape(48,64,3)[::5,::5].reshape(-1,3)
    sample = sample[np.isfinite(sample).all(axis=1)]
    reference = reference[np.isfinite(reference).all(axis=1)]
    if len(sample) < 3 or len(reference) < 30:
        raise ValueError("Insufficient valid depth")
    tree = cKDTree(reference)
    # Rotate 13 times. Broadcast each rotated sample across all 21 translations.
    rotated = np.stack([place(sample, (0, 0, yaw)) for yaw in ANGLES])
    candidates = rotated[:, None, :, :] + OFFSETS[None, :, None, :]
    distances, _ = tree.query(candidates, distance_upper_bound=.25, workers=SEARCH_WORKERS)
    scores = np.minimum(distances, .25).mean(axis=-1)
    angle, offset = np.unravel_index(scores.argmin(), scores.shape)
    x, _, z = OFFSETS[offset]
    return x, z, ANGLES[angle]

def surface_fit(reference, scan, seed, prior, *, diagnostics=False):
    # Reject depth edges where adjacent samples may belong to different objects.
    grid = reference.reshape(48,64,3)
    down, across = np.gradient(grid,axis=(0,1))
    normal = np.cross(across,down)
    length = np.linalg.norm(normal,axis=2)
    valid = (length > 1e-9) & (np.linalg.norm(down,axis=2)<.16) & (np.linalg.norm(across,axis=2)<.16)
    valid &= np.isfinite(grid).all(axis=2)
    scan = scan[np.isfinite(scan).all(axis=1)]
    if valid.sum() < 30 or len(scan) < 30:
        raise ValueError("Insufficient valid depth")
    target = grid[valid]
    normals = normal[valid] / length[valid,None]
    tree = cKDTree(target)
    pose = np.array(seed)
    for i in range(30):
        moved = place(scan,pose)
        radius = .22 if i < 4 else .10
        dist, ids = tree.query(moved, distance_upper_bound=radius)
        keep = dist < radius
        if keep.sum() < 30:
            raise ValueError("Insufficient surface overlap")
        n = normals[ids[keep]]
        residual = np.sum(n*(target[ids[keep]]-moved[keep]),axis=1)
        x, z = moved[keep,0]-pose[0], moved[keep,2]-pose[1]
        # Linearize a small yaw correction about the moving camera.
        J = np.column_stack((n[:,0],n[:,2],n[:,0]*z-n[:,2]*x))
        weights = np.sqrt(.025/np.maximum(.025,np.abs(residual)))
        # Ignore poorly constrained directions rather than amplify roundoff.
        # When geometry is ambiguous, keep the previous step in that direction.
        fallback = prior - pose
        fit, _, rank, _ = np.linalg.lstsq(J*weights[:,None],(residual-J@fallback)*weights,rcond=.02)
        correction = fallback + fit

        pose += correction
        if np.max(np.abs(correction)) < 1e-7:
            break
    if diagnostics:
        return pose, keep.mean(), np.mean(np.abs(residual)), rank
    return pose

def track(scans, surfaces=False, states=None):
    return np.array(list(iter_poses(scans, surfaces, states)))

def iter_poses(scans, surfaces=False, states=None):
    """Estimate one pose at a time, keeping only the previous scan and motion."""
    from itertools import pairwise
    pose = np.zeros(3)
    if states is not None and (not surfaces or len(states) != len(scans)-1):
        raise ValueError("Supply one motion state per surface registration")
    prior = None
    yield pose
    for i, (reference, scan) in enumerate(pairwise(scans)):
        state = "moving" if states is None else states[i]
        if state == "invalid":
            raise ValueError("Insufficient valid depth")
        if state == "likely_still":
            yield pose.copy()
            continue
        seed = coarse_guess(reference, scan)
        if surfaces:
            # On the first quiet pair, let geometry correct a zero-motion guess.
            if state == "candidate":
                delta = surface_fit(reference, scan, np.zeros(3), np.zeros(3))
            else:
                delta = surface_fit(reference, scan, seed, seed if prior is None else prior)
                prior = delta
        else:
            delta = register(reference, scan, seed)[-1][:3]
        pose = compose(pose, delta)
        yield pose

def evaluate(path):
    poses = np.loadtxt(BUILD/'poses.csv',delimiter=',')
    truth = poses[:,[0,2,3]].copy()
    truth[:,2] = np.deg2rad(truth[:,2])
    origin = truth[0].copy()
    truth = np.array([compose([0,0,-origin[2]],p-origin) for p in truth])
    position = np.linalg.norm(path[:,:2]-truth[:,:2],axis=1)
    yaw = np.abs(np.rad2deg(np.angle(np.exp(1j*(path[:,2]-truth[:,2])))))
    return truth,position,yaw

def main():
    depth = np.loadtxt(BUILD/'depth.csv',delimiter=',',usecols=0).reshape(-1,3072)
    scans = np.array([local_scan(frame) for frame in depth])
    baseline = track(scans)
    path = track(scans, surfaces=True)
    cloud = np.array([place(frame,pose) for frame,pose in zip(scans,path)])
    truth,pos,yaw = evaluate(path)
    _,base_pos,base_yaw = evaluate(baseline)
    np.savez(BUILD/'walk.npz',baseline=baseline,base_pos=base_pos,base_yaw=base_yaw,scans=scans,path=path,truth=truth,pos=pos,yaw=yaw,cloud=cloud)
    np.savetxt(BUILD/'trajectory.csv',np.c_[np.arange(1,len(path)+1),path,truth,pos,yaw],
               delimiter=',',header='frame,x,z,yaw_rad,true_x,true_z,true_yaw_rad,error_m,error_deg',comments='')
    with (BUILD/'estimated.ply').open('w') as f:
        print('ply','format ascii 1.0',f'element vertex {cloud.size//3}',
              'property double x','property double y','property double z','end_header',sep=chr(10),file=f)
        np.savetxt(f,cloud.reshape(-1,3),fmt='%.6f')
    print(np.round(np.c_[pos,yaw][::5],3))
    print('RMS',np.sqrt(np.mean(pos**2)), 'peak',pos.max(),pos.argmax()+1,'final',path[-1],truth[-1])

if __name__ == '__main__':
    main()
