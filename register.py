"""Run after CTest: python register.py (requires NumPy and SciPy)."""
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

BUILD = Path("build")

def local_scan(depth):
    row, col = np.indices((48, 64))
    return np.column_stack(((col.ravel()-32)*depth/40,
                            (24-row.ravel())*depth/40, depth))

def place(points, pose):
    x, z, yaw = pose
    c, s = np.cos(yaw), np.sin(yaw)
    return points @ np.array([[c,0,-s],[0,1,0],[s,0,c]]) + [x,0,z]

def register(reference, local, initial, limit=60):
    """Point-to-point ICP with a fixed camera height. Yaw is in radians."""
    tree = cKDTree(reference)
    pose = np.array(initial, dtype=float)
    history = []
    for step in range(limit+1):
        moving = place(local, pose)
        distances, ids = tree.query(moving)
        keep = distances < 0.25
        if keep.sum() < 30:
            raise ValueError("Too little overlap for this initial pose")
        rms = np.sqrt(np.mean(distances[keep]**2))
        history.append([*pose, rms, int(keep.sum())])
        if step == limit:
            break

        # Refit the absolute pose from original camera points to their matches.
        a = local[keep][:, [0,2]]
        b = reference[ids[keep]][:, [0,2]]
        ac, bc = a.mean(axis=0), b.mean(axis=0)
        ax, az = (a-ac).T
        bx, bz = (b-bc).T
        dot = np.sum(ax*bx + az*bz)
        cross = np.sum(az*bx - ax*bz)
        if np.hypot(dot, cross) < 1e-10:
            raise ValueError("Yaw is ambiguous")
        yaw = np.arctan2(cross, dot)
        c, s = np.cos(yaw), np.sin(yaw)
        x, z = bc - ac @ np.array([[c,-s],[s,c]])
        new_pose = np.array([x, z, yaw])
        if np.max(np.abs(new_pose-pose)) < 1e-8:
            break
        pose = new_pose
    return history

def experiment():
    depth = np.loadtxt(BUILD/'depth.csv', delimiter=',', usecols=0).reshape(-1,3072)
    poses = np.loadtxt(BUILD/'poses.csv',delimiter=',')
    ref = local_scan(depth[0])
    local = local_scan(depth[1])
    # Rough odometry guess relative to the first camera.
    history = register(ref,local,[.42,.07,np.deg2rad(-13)])
    # Ground truth enters only after registration. Frame one has zero yaw.
    truth = np.array([poses[1,0]-poses[0,0], poses[1,2]-poses[0,2], np.deg2rad(poses[1,3])])
    return ref,local,history,truth

if __name__ == '__main__':
    ref,local,history,truth = experiment()
    print('steps',len(history)-1)
    for h in (history[0],history[-1]):
        print(np.round(h,5), 'cm, degrees:',np.linalg.norm(h[:2]-truth[:2])*100,np.rad2deg(h[2]-truth[2]))
