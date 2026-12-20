"""Run after cmake --build build and ctest. The detector consumes only depths."""
import subprocess
import numpy as np
from odometry import BUILD, local_scan, track, evaluate

def classify(frames, sigma):
    exe = next((p for folder in (BUILD, BUILD/'Debug', BUILD/'Release')
                for p in (folder/'atlas_motion',folder/'atlas_motion.exe') if p.is_file()),None)
    if exe is None:
        raise FileNotFoundError("Build atlas_motion first")
    values = np.where(np.isfinite(frames),frames,0).reshape(-1,3072)
    data = f'48 64 {sigma}\n' + ' '.join(map(str,values.ravel()))
    result = subprocess.run([str(exe)],input=data,text=True,capture_output=True,check=True)
    return result.stdout.split()

def experiment(sigma):
    depth = np.loadtxt(BUILD/'depth.csv',delimiter=',',usecols=0).reshape(-1,3072)
    ids = np.insert(np.arange(36),19,[18]*5)
    frames = depth[ids] + np.random.default_rng(42).normal(0,sigma,(len(ids),3072))
    states = classify(frames,sigma)
    scans = [local_scan(frame) for frame in frames]
    baseline = track(scans,True)
    guarded = track(scans,True,states)
    truth = evaluate(np.zeros((36,3)))[0][ids]
    print('sigma',sigma,states[18:23], 'false holds',sum(s=='likely_still' for i,s in enumerate(states) if ids[i]!=ids[i+1]))
    for name,path in [('original',baseline),('guarded',guarded)]:
        print(name,'stop cm',100*np.linalg.norm(path[23,:2]-path[18,:2]),
              'final error cm',100*np.linalg.norm(path[-1,:2]-truth[-1,:2]))
    return states, baseline, guarded, truth

def report():
    import csv
    with (BUILD/'stop.csv').open('w',newline='') as f:
        out = csv.writer(f)
        out.writerow(['noise_cm','frame','state','original_stop_displacement_cm',
                      'guarded_stop_displacement_cm','original_position_error_cm','guarded_position_error_cm'])
        for sigma in (0,.02):
            states,baseline,guarded,truth = experiment(sigma)
            for i,state in enumerate(['start']+states):
                still = 18 <= i <= 23
                displacement = [100*np.linalg.norm(p[i,:2]-p[18,:2]) if still else ''
                                for p in (baseline,guarded)]
                error = [100*np.linalg.norm(p[i,:2]-truth[i,:2]) for p in (baseline,guarded)]
                out.writerow([100*sigma,i+1,state,*displacement,*error])

if __name__ == '__main__':
    report()
