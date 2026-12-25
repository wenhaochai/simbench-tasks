"""python run_cases.py SUBMISSION_DIR PACK OUT [N]   (needs bubblewrap; call it with the python of a virtual environment that has numpy, scipy, opencv, mujoco, imageio-ffmpeg)
PACK/<case>/in is the input of a simulator and PACK/<case>/truth.npz the real silhouettes; PACK/../limit holds the time limit in s (60 if there is none).
Runs `python sim.py IN OUT` for each case in a sandbox (no network, own PID namespace, sees only the submission and the case input), then scores."""
import sys,os,json,resource,shutil,subprocess,time,numpy as np; from multiprocessing import Pool; from score import error
S,P,O=[os.path.abspath(x) for x in sys.argv[1:4]]; E=os.path.realpath(sys.prefix); PY=os.path.realpath(sys.base_prefix); ro=lambda a,b=None:['--ro-bind',a,b or a]
def box(sub,i,o,args,t=60,cpu=None):
    c=['bwrap','--unshare-all','--die-with-parent','--new-session','--clearenv',*ro('/usr'),'--symlink','usr/bin','/bin','--symlink','usr/lib','/lib','--symlink','usr/lib64','/lib64',*ro('/etc/alternatives'),*ro('/etc/ld.so.cache'),*ro('/etc/fonts'),'--proc','/proc','--dev','/dev','--tmpfs','/tmp',*ro(PY),*ro(E),*ro(sub,'/sub'),*ro(i,'/in'),'--bind',o,'/out','--setenv','HOME','/tmp','--setenv','PATH',f'{E}/bin:/usr/bin:/bin','--setenv','OMP_NUM_THREADS','1','--setenv','OPENBLAS_NUM_THREADS','1','--setenv','MUJOCO_GL','egl','--chdir','/sub',f'{E}/bin/python','sim.py','/in','/out',*args]
    try: r=subprocess.run(c,capture_output=True,text=True,timeout=t,preexec_fn=cpu and (lambda:resource.setrlimit(resource.RLIMIT_CPU,(cpu,cpu)))); return r.returncode,r.stderr[-400:]
    except subprocess.TimeoutExpired: return 124,'timeout'
LIM=next((int(open(P+q).read()) for q in ('/../limit','/../../limit') if os.path.exists(P+q)),60)   # hidden and more lie beside `limit`, task/dev one level lower
def job(n):
    o=f'{O}/{n}'; os.makedirs(o,exist_ok=True); t=time.time(); rc,er=box(S,f'{P}/{n}/in',o,[],LIM)
    if rc==-9: t=time.time(); rc,er=box(S,f'{P}/{n}/in',o,[],LIM)   # killed from outside (the machine, not the time limit, which gives 124): once more
    if rc==124:   # over the limit on the clock, perhaps because the machine is busy: once more, the limit now counts processor time
        t=time.time(); rc,er=box(S,f'{P}/{n}/in',o,[],40*LIM,LIM); print(n,f'ran again: exit {rc} after {time.time()-t:.0f} s on the clock',file=sys.stderr,flush=True)
        if rc:
            er='over the time limit: '+er
            if os.path.exists(f'{o}/masks.npz'): os.remove(f'{o}/masks.npz')
    dt=time.time()-t; R=np.load(f'{P}/{n}/truth.npz'); r={'case':n,'rc':rc,'s':round(dt,1),'err':{},'still':{}}
    for k in R.files:
        T=R[k]; r['still'][k]=float(np.nanmean(error(np.repeat(T[:1],len(T),0),T)))
        try: r['err'][k]=float(np.nanmean(error(np.load(f'{o}/masks.npz',allow_pickle=False)[k],T)))
        except Exception as x: r['err'][k]=r['still'][k]; r['why']=(er or repr(x))[-300:]   # no answer counts as if nothing moved: 0 for this recording
    if os.path.exists(f'{P}/{n}/scale.npz'):   # peas: mean error of the mass in the tray, in grams, and the same if the tray stays empty
        g=np.load(f'{P}/{n}/scale.npz')['grams']; r['grams_still']=float(np.abs(g).mean())
        try: r['grams']=float(np.abs(np.load(f'{o}/scale.npz',allow_pickle=False)['grams']-g).mean())
        except Exception as x: r['grams']=None
    if os.path.exists(f'{o}/masks.npz') and '--keep' not in sys.argv: os.remove(f'{o}/masks.npz')
    return r
if __name__=='__main__':
    N=sorted(x for x in os.listdir(P) if os.path.isdir(f'{P}/{x}')); n=int(sys.argv[4]) if len(sys.argv)>4 and sys.argv[4].isdigit() else len(N); N=N[::max(1,len(N)//n)][:n]; os.makedirs(O,exist_ok=True); t=time.time()
    with Pool(7) as p: R=p.map(job,N,chunksize=1)
    a=np.array([list(r['err'].values()) for r in R]); b=np.array([list(r['still'].values()) for r in R]); s=dict(cases=len(R),skill=round(float(1-a.sum()/b.sum()),3),median_px=round(float(np.median(a)),2),still_median_px=round(float(np.median(b)),2),better_than_still=round(float((a<b).mean()),3),failed=sum('why' in r for r in R),wall_s=round(time.time()-t))
    if 'grams' in R[0]: s['grams_error']=[r['grams'] and round(r['grams'],1) for r in R]; s['grams_error_if_empty']=[round(r['grams_still'],1) for r in R]
    json.dump(dict(summary=s,cases=R),open(f'{O}/result.json','w')); print(s); [print(r['case'],r['rc'],r['why']) for r in R if 'why' in r][:3]
