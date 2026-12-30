import subprocess,sys,itertools,collections
if len(sys.argv)>1:
    import SimpleITK as sitk,numpy as np
    f,k,size,r,sb,t=eval(sys.argv[1]); v=np.random.default_rng(1).integers(0,50,size[::-1]).astype(t); im=sitk.GetImageFromArray(v)
    F=dict(open=sitk.GrayscaleMorphologicalOpening,close=sitk.GrayscaleMorphologicalClosing); K=dict(box=sitk.sitkBox,cross=sitk.sitkCross,ball=sitk.sitkBall)[k]
    for _ in range(20): o=F[f](im,r,K,sb)
    e=dict(open=lambda x:sitk.GrayscaleDilate(sitk.GrayscaleErode(x,r,K),r,K),close=lambda x:sitk.GrayscaleErode(sitk.GrayscaleDilate(x,r,K),r,K))[f](im)
    print('same' if np.array_equal(sitk.GetArrayFromImage(o),sitk.GetArrayFromImage(e)) else 'DIFFERENT'); sys.exit()
from concurrent.futures import ThreadPoolExecutor
C=[(f,k,s,r,sb,t) for f in('open','close') for k in('box','cross','ball') for sb in(True,False) for t in('uint8','int16','float32') for s,r in (((8,8),(1,1)),((8,8),(0,1)),((8,8),(1,0)),((8,8),(0,0)),((8,8),(3,3)),((1,8),(1,1)),((8,1),(1,1)),((2,2),(3,3)),((64,64,1),(1,1,1)),((64,64,1),(1,1,0)),((64,64,30),(1,1,0)),((64,64,30),(2,2,2)),((5,64,64),(3,3,3)))]
def run(c):
    p=subprocess.run([sys.executable,'cr.py',repr(c)],capture_output=True,text=True); return c,p.returncode,(p.stdout.strip() or p.stderr.strip()[-100:])
R=collections.defaultdict(list)
with ThreadPoolExecutor(5) as ex:
    for c,rc,o in ex.map(run,C): R[(rc,o,c[0],c[1],'safe' if c[4] else 'unsafe')].append((c[2],c[3],c[5]))
for k,v in sorted(R.items(),key=str): print('CASE',*k,len(v),sorted(set((a,b) for a,b,_ in v)),sorted(set(t for *_,t in v)))
