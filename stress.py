"""After CTest, run python stress.py. Measurements use the fixed C++ noise sample."""
from pathlib import Path
import csv
from time import perf_counter
import numpy as np
from odometry import BUILD, compose, coarse_guess, surface_fit, evaluate, local_scan

def voxels(points, side=.10):
    keys = np.floor(points / side).astype(int)
    _, ids = np.unique(keys, axis=0, return_inverse=True)
    ids = ids.ravel()
    return np.column_stack([np.bincount(ids, weights=v) for v in points.T]) / np.bincount(ids)[:,None]

def run(scans, stride=1, filtered=False):
    path = [np.zeros(3)]
    counts = []
    previous = None
    for ref, scan in zip(scans, scans[1:]):
        # Preserve the organized reference for normal estimation and the same seed.
        seed = coarse_guess(ref, scan)
        source = voxels(scan) if filtered else scan.reshape(48,64,3)[::stride,::stride].reshape(-1,3)
        counts.append(len(source))
        delta = surface_fit(ref,source,seed,seed if previous is None else previous)
        path.append(compose(path[-1],delta))
        previous = delta
    return np.array(path), np.mean(counts)

def main():
    depth,noise = np.loadtxt(BUILD/'depth.csv',delimiter=',').T.reshape(2,36,3072)
    truth = evaluate(np.zeros((36,3)))[0]
    all_ids = np.arange(36)
    stop = np.insert(all_ids,19,[18]*5)
    cases = [('Clean',0,all_ids,1,False)]
    cases += [(f'{cm} cm noise',cm,all_ids,1,False) for cm in (1,2,4,8)]
    cases += [('2 cm + voxels',2,all_ids,1,True),
              ('Double step',0,all_ids[::2],1,False),
              ('Five still frames',0,stop,1,False),
              ('Quarter samples',0,all_ids,2,False),
              ('1/16 samples',0,all_ids,4,False)]
    results = []
    traces = {}
    for name,cm,ids,stride,filtered in cases:
        scans = np.array([local_scan(d) for d in (depth+noise*cm/100)[ids]])
        start = perf_counter()
        try:
            path,count = run(scans,stride,filtered)
        except ValueError as exc:
            print(name,exc)
            results.append([name,len(ids),'','','','','',str(exc)])
            continue
        ms = (perf_counter()-start)*1000/(len(ids)-1)
        err = np.linalg.norm(path[:,:2]-truth[ids,:2],axis=1)
        yaw = np.degrees(np.abs(np.angle(np.exp(1j*(path[:,2]-truth[ids,2])))))
        results.append([name,len(ids),round(count),round(ms,2),round(100*np.sqrt(np.mean(err**2)),2),
                        round(100*err.max(),2),round(yaw.max(),2),'OK'])
        traces[name] = [truth[ids,:2].tolist(),path[:,:2].tolist(),(100*err).tolist()]
        print(results[-1],flush=True)
        if name=='Five still frames':
            print('Stopped displacement (cm)',100*np.linalg.norm(path[23,:2]-path[18,:2]))
    with (BUILD/'stress.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['case','frames','mean_source_points','ms_per_step','rmse_cm','peak_cm','peak_yaw_deg','status'])
        w.writerows(results)
    write_report(results,traces)

def write_report(results,traces):
    import json
    page = Path('stress.html').read_text(encoding='utf8')
    (BUILD/'Stress.html').write_text(page.replace('DATA',json.dumps([results,traces])),encoding='utf8')

if __name__ == '__main__':
    main()
