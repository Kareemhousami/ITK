# polygon (slanted line) structuring elements in ITK 6.0rc1
import subprocess,sys,collections
if len(sys.argv)>1:
    import itk,numpy as np
    f,al,rad,nl,size,t=eval(sys.argv[1]); v=np.random.default_rng(1).integers(0,50,size[::-1]).astype(t); im=itk.image_from_array(v); I=type(im); d=len(size)
    K=itk.FlatStructuringElement[d]; r=itk.Size[d](); r.Fill(rad); k=K.Polygon(r,nl)
    F=dict(open=itk.GrayscaleMorphologicalOpeningImageFilter,close=itk.GrayscaleMorphologicalClosingImageFilter,dil=itk.GrayscaleDilateImageFilter,ero=itk.GrayscaleErodeImageFilter)[f][I,I,K]
    def go(a):
        o=F.New(Input=im,Kernel=k); o.SetAlgorithm(a); o.Update(); return itk.array_from_image(o.GetOutput())
    E=itk.MathematicalMorphologyEnums; a=go(getattr(E,'Algorithm_'+al)); b=go(E.Algorithm_BASIC); w=int((a!=b).sum()); print('same' if not w else f'DIFFERENT'); sys.exit()
from concurrent.futures import ThreadPoolExecutor
C=[(f,al,rad,nl,s,t) for f in('open','close','dil','ero') for al in('ANCHOR','VHGW') for rad in(1,2,3,5,8) for nl,s in((2,(40,30)),(3,(40,30)),(4,(40,30)),(5,(40,30)),(8,(40,30)),(4,(9,7)),(7,(20,18,16)),(16,(20,18,16))) for t in(['uint8','float32'] if rad==3 else ['uint8'])]
def run(c):
    p=subprocess.run([sys.executable,'pg.py',repr(c)],capture_output=True,text=True); return c,p.returncode,((p.stdout.strip() or p.stderr.strip()).splitlines() or [''])[-1][-90:]
R=collections.defaultdict(list)
with ThreadPoolExecutor(5) as ex:
    for c,rc,o in ex.map(run,C): R[(rc,o,c[0],c[1])].append((c[2],c[3],len(c[4]),c[4][0]))
for k,v in sorted(R.items(),key=str): print('CASE',*k,len(v),v[:14])
