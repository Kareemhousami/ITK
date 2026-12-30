import SimpleITK as s,subprocess,sys,collections
from concurrent.futures import ThreadPoolExecutor
N=[n for n in dir(s) if n[0].isupper() and callable(getattr(s,n)) and not isinstance(getattr(s,n),type) and not n.startswith(('Read','Write','Show','Get','sitk','Version','Extract','Hash','Physical','Gaussian_','Grid','Gabor','GaussianSource'))]
R=collections.defaultdict(list)
def f(a):
    try: p=subprocess.run([sys.executable,'one.py',a[0],str(a[1])],capture_output=True,text=True,timeout=60); return a,p.returncode,p.stdout+('' if p.returncode in(0,1) else '')
    except subprocess.TimeoutExpired: return a,'timeout',''
with ThreadPoolExecutor(4) as ex:
    for a,rc,o in ex.map(f,[(n,k) for n in N for k in range(12)]):
        if rc not in (0,1): R[a[0],'EXIT '+str(rc)].append(a[1])
        for l in o.splitlines():
            q=l.split(' ',2)
            if q[0]=='R': 
                w=l.split(')',1)[1].split(); R[a[0],w[1]].append(l.split(')',1)[1][1:])
            elif q[0]=='OK': R['_','ok'].append(a)
            elif q[0]=='N': R['_','none'].append(a[0])
print('CASE filters',len(N),'runs ok',len(R['_','ok']),'not runnable',sorted(set(R['_','none'])-{x[0] for x in R['_','ok']}).__len__())
for k,v in sorted(R.items()):
    if k[0]!='_': print('CASE',k[0],k[1],len(v),'|',str(v[0])[:95])
