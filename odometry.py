"""Run after CTest: python odometry.py. Only evaluation reads poses.csv."""
import numpy as np
from register import BUILD, local_scan, place, register, cKDTree

def compose(previous, delta):
    x, z, heading = previous
    dx, dz, turn = delta
    c, s = np.cos(heading), np.sin(heading)
    return np.array([x + c*dx + s*dz, z - s*dx + c*dz, heading + turn])

def coarse_guess(reference, scan):
    # Try small motions in both directions on a sparse sample before local ICP.
    tree = cKDTree(reference)
    sample = scan.reshape(48,64,3)[::5,::5].reshape(-1,3)
    best = np.inf
    for degrees in range(-24,25,4):
        for dx in np.arange(-.45,.46,.15):
            for dz in [-.2, 0., .2]:
                pose = (dx, dz, np.deg2rad(degrees))
                distances, _ = tree.query(place(sample, pose), distance_upper_bound=.25)
                score = np.minimum(distances,.25).mean()
                if score < best:
                    best, guess = score, pose
    return guess

def surface_fit(reference, scan, seed, prior):
    # Reject depth edges where adjacent samples may belong to different objects.
    grid = reference.reshape(48,64,3)
    down, across = np.gradient(grid,axis=(0,1))
    normal = np.cross(across,down)
    length = np.linalg.norm(normal,axis=2)
    valid = (length > 1e-9) & (np.linalg.norm(down,axis=2)<.16) & (np.linalg.norm(across,axis=2)<.16)
    target = grid[valid]
    normals = normal[valid] / length[valid,None]
    tree = cKDTree(target)
    pose = np.array(seed)
    for i in range(30):
        moved = place(scan,pose)
        dist, ids = tree.query(moved)
        keep = dist < (.22 if i < 4 else .10)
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
        fit, *_ = np.linalg.lstsq(J*weights[:,None],(residual-J@fallback)*weights,rcond=.02)
        correction = fallback + fit

        pose += correction
        if np.max(np.abs(correction)) < 1e-7:
            break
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
