import sys,SimpleITK as s,numpy as np,inspect
name=sys.argv[1]; seed=int(sys.argv[2]); F=getattr(s,name); g=np.random.default_rng(seed)
s.ProcessObject.SetGlobalWarningDisplay(False)
def smooth(a):
    im=s.GetImageFromArray(a.astype(np.float32)); return s.GetArrayFromImage(s.SmoothingRecursiveGaussian(im,1.0)) if min(a.shape)>=4 else a
shape=[(12,17,14),(3,19,16),(1,20,18),(18,15,2)][seed%4]
base=g.integers(0,120,shape); 
if seed%3==1: base=(base>70)*1
if seed%3==2: base=np.clip(smooth(base*3.0),0,250).round().astype(int)
def im(a,perm=(0,1,2),t=np.uint8,sp=(1.0,1.5,2.0)):
    i=s.GetImageFromArray(np.ascontiguousarray(np.transpose(a,perm)).astype(t)); z=[sp[p] for p in perm]; i.SetSpacing([float(q) for q in z[::-1]]); return i
def run(i,n=1):
    s.ProcessObject.SetGlobalDefaultNumberOfThreads(n); o=F(i); return o
def arr(o):
    if isinstance(o,s.Image): return s.GetArrayFromImage(o)
    if isinstance(o,(tuple,list)): return np.array([np.nan if not isinstance(x,(int,float)) else x for x in o],float)
    return np.array(o,float)
def cmp(a,b,what,tol=1e-4):
    if a.shape!=b.shape: print('R',name,shape,seed,what,'shape',a.shape,b.shape); return
    A=a.astype(float); B=b.astype(float); f=np.isfinite(A)&np.isfinite(B); d=np.where(f,np.abs(np.where(f,A,0)-np.where(f,B,0)),(np.isfinite(A)!=np.isfinite(B))*1e9); r=np.ptp(A[np.isfinite(A)]) if np.isfinite(A).any() else 1; bad=int((d>tol*(1e-9+r)).sum())
    if bad: print('R',name,shape,seed,what,f'{bad}/{A.size} differ, max {d.max():.4g} of range {r:.4g}')
T=None
for t in (np.uint8,np.float32,np.int16):
    try: o=run(im(base,t=t)); T=t; break
    except Exception as e: err=str(e).split('\n')[-1][-110:]
if T is None: print('N',name,seed,err); sys.exit()
a=arr(o); print('OK',name,seed)
try:
    for n in (2,5,16): cmp(a,arr(run(im(base,t=T),n)),f'threads {n}',1e-6)
    cmp(a,arr(run(im(base,t=T))),'repeat',0)
except Exception as e: print('R',name,shape,seed,'threads raise',str(e)[-90:])
if a.shape==shape and o.GetNumberOfComponentsPerPixel()==1:
    for p in ((0,2,1),(2,1,0),(1,2,0)):
        try: b=arr(run(im(base,p,T))); cmp(np.transpose(a,p),b,f'axes {p}')
        except Exception as e: print('R',name,shape,seed,'axes',p,'raise',str(e)[-90:])
    for fl in (0,1,2):
        try: b=arr(run(im(np.flip(base,fl),t=T))); cmp(np.flip(a,fl),b,f'flip {fl}')
        except Exception as e: print('R',name,shape,seed,'flip raise')
for t in (np.int16,np.uint16,np.int32,np.float32,np.float64):
    try: b=arr(run(im(base,t=t)))
    except Exception: continue
    if b.shape==a.shape: cmp(a,b,f'type {T.__name__}->{t.__name__}',.02 if a.dtype.kind in 'ui' and b.dtype.kind=='f' else 2e-3)
