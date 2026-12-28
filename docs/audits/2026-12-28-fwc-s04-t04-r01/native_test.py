import argparse
import os
import time
import json
import resource
from tempfile import TemporaryDirectory
from pathlib import Path
from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument('job')
p.add_argument('size',type=int)
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
assert args.job in ('prefix','bench','repair')
assert args.size in {'prefix':[1,2],'bench':[1,2,8],'repair':[2]}[args.job]
dest = Path(__file__).with_name(f'{args.job}{args.size}.json')
if dest.exists():
    raise FileExistsError(dest)
args.device,args.headless = 'cpu',True
args.kit_args = (f"--ext-folder {Path.cwd()}/source/flapping_bot/native_extensions "
                 "--enable omni.flapping_bot.holonomic_constraint")
app = AppLauncher(args).app


def run(out):
    from interface import Batch,original,np,perf_counter
    size = args.size
    bench = args.job=='bench'
    v,m = (8.7,'base') if bench or size==1 else (9.25,'final')
    batch = Batch(out,v,m,size)
    cold = (time.time_ns()-int(os.environ['START_NS']))/1e9
    t = perf_counter()
    batch.reset()
    reset = perf_counter()-t
    result = dict(size=size,cold=cold,reset=reset,load=os.getloadavg())
    if bench:
        segments = []
        for length in [30,120,120,120]:
            rows = []
            for _ in range(length):
                start = perf_counter()
                actions = np.stack([original(o,u)[1] for o,u in zip(batch.observe(),batch.trim)])
                policy = perf_counter()-start
                _,done = batch.step(actions)
                total = perf_counter()-start
                assert not any(done)
                rows.append([batch.physics,batch.observation,policy,total])
            if length==120:
                segments.append(dict(ms=np.percentile(np.array(rows)*1000,[50,95],axis=0).tolist(),
                                     seconds=np.sum(rows,axis=0).tolist(),load=os.getloadavg(),
                                     rssMiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
        result['segments'] = segments
    else:
        from prefix import verify
        verify(batch,result,args.job=='repair')
    batch.close()
    with Path(__file__).with_name(f'{args.job}{size}.json').open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print('COMPLETE',args.job,size,flush=True)


try:
    with TemporaryDirectory() as tmp:
        run(Path(tmp))
except BaseException:
    import traceback
    traceback.print_exc()
    raise
finally:
    app.close(skip_cleanup=True)
