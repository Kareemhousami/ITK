# SimpleITK against direct calculations on small random images with scan-like geometry
import sys,random,time,json,math,itertools,collections,traceback
import numpy as np, SimpleITK as sitk
from scipy import ndimage as ndi, stats
seed,secs=int(sys.argv[1]),float(sys.argv[2]); only=sys.argv[3:] ; R=random.Random(seed); N=np.random.default_rng(seed); t0=time.time()
bad=collections.OrderedDict(); cnt=collections.Counter()
def rep(k,sz,*a):
    b=bad.setdefault(k,[0,'',10**9]); b[0]+=1
    if sz<b[2]: b[1],b[2]=' | '.join(map(str,a))[:900],sz
def rot(d):
    r=R.random()
    if r<.35: return np.eye(d)
    if r<.6:
        p=list(range(d)); R.shuffle(p); m=np.zeros((d,d))
        for i,j in enumerate(p): m[i,j]=R.choice((1,-1))
        return m
    q,_=np.linalg.qr(N.normal(size=(d,d)));
    if np.linalg.det(q)<0 and R.random()<.8: q[:,0]*=-1
    return q
def geo(im,d=None):
    d=im.GetDimension(); im.SetSpacing([R.choice((1,1,.5,2,.7,3.3,.9765625)) for _ in range(d)]); im.SetOrigin([R.choice((0,-12.5,100.25)) for _ in range(d)]); im.SetDirection(list(rot(d).flatten())); return im
def shp(d=None,mx=9):
    d=d or R.choice((2,2,3)); m=mx if d==2 else max(3,mx-3); return tuple(R.choice((1,2,R.randint(1,m),R.randint(2,m),R.randint(2,m))) for _ in range(d))
def binary(s): 
    a=(N.random(s)<R.choice((.1,.3,.5,.7,.9))).astype(np.uint8)
    if R.random()<.3 and min(s)>2: a=ndi.binary_opening(a).astype(np.uint8)
    return a
def grey(s,t=None): 
    t=t or R.choice((np.uint8,np.int16,np.float32,np.float64)); 
    a=N.integers(-0 if t==np.uint8 else -20,R.choice((3,8,60)),s)
    return (a+(N.random(s) if t in(np.float32,np.float64) and R.random()<.6 else 0)).astype(t)
def I(a): return geo(sitk.GetImageFromArray(a))
A=sitk.GetArrayFromImage
def desc(im): return f'size {im.GetSize()} sp {im.GetSpacing()} dir {np.round(im.GetDirection(),2).tolist()}'
def pts(im,idx): # idx array (n,d) in x,y,z order
    d=im.GetDimension(); return np.array(im.GetOrigin())+(np.array(im.GetDirection()).reshape(d,d)@(np.asarray(idx,float)*np.array(im.GetSpacing())).T).T
def xyz(mask): return np.argwhere(mask)[:,::-1]
def close(a,b,tol=1e-6): 
    a,b=np.asarray(a,float),np.asarray(b,float); return a.shape==b.shape and np.all((np.abs(a-b)<=tol*(1+np.abs(b)))|(np.isnan(a)&np.isnan(b))|(a==b))
def struct(d,full): return ndi.generate_binary_structure(d,d if full else 1)
C={}
def chk(f): C[f.__name__]=f; return f
def contour(o,full): # object pixels with a background neighbour inside the image
    s=struct(o.ndim,full); return o & ndi.binary_dilation(~o,s)
@chk
def maurer():
    a=binary(shp()); 
    if not a.any() or a.all(): return
    im=I(a); sp=R.random()<.7; sq=R.random()<.4; ins=R.random()<.3
    o=A(sitk.SignedMaurerDistanceMap(im,ins,sq,sp)); 
    P=np.indices(a.shape).reshape(a.ndim,-1).T*(np.array(im.GetSpacing())[::-1] if sp else 1.0)
    f=a.astype(bool).reshape(-1); best=None
    for full in (False,True):
        c=contour(a.astype(bool),full).reshape(-1); D=((P[:,None]-P[None])**2).sum(-1); e=np.where(f,-D[:,c].min(1),D[:,f].min(1))
        if not sq: e=np.sign(e)*np.sqrt(abs(e))
        if ins: e=-e
        if np.allclose(o.reshape(-1),e,rtol=1e-4,atol=1e-4): return
    rep(f'maurer sq{sq} ins{ins} sp{sp}',a.size,desc(im),a.tolist(),o.tolist(),e.reshape(a.shape).round(3).tolist())
@chk
def overlap():
    s=shp(); a=(binary(s)*N.integers(1,3,s)).astype(np.uint8); b=np.where(N.random(s)<.7,a,binary(s)*N.integers(1,3,s)).astype(np.uint8); x=I(a); y=sitk.GetImageFromArray(b); y.CopyInformation(x)
    f=sitk.LabelOverlapMeasuresImageFilter(); f.Execute(x,y)
    for l in (1,2):
        p,q=(a==l),(b==l); n,m,i,u=p.sum(),q.sum(),(p&q).sum(),(p|q).sum()
        if n==0 or m==0: continue
        for nm,g,e in (('dice',f.GetDiceCoefficient(l),2*i/(n+m)),('jaccard',f.GetJaccardCoefficient(l),i/u),('volsim',f.GetVolumeSimilarity(l),2*(n-m)/(n+m)),('fn',f.GetFalseNegativeError(l),(q&~p).sum()/m),('fp',f.GetFalsePositiveError(l),(p&~q).sum()/n)):
            if not close(g,e): rep('overlap '+nm,a.size,l,g,e,a.tolist(),b.tolist())
@chk
def hausdorff():
    s=shp(); a,b=binary(s),binary(s)
    if not a.any() or not b.any(): return
    x=I(a); y=sitk.GetImageFromArray(b); y.CopyInformation(x); f=sitk.HausdorffDistanceImageFilter(); f.Execute(x,y)
    p,q=pts(x,xyz(a)),pts(x,xyz(b)); D=np.sqrt(((p[:,None]-q[None])**2).sum(-1)); e=max(D.min(1).max(),D.min(0).max()); v=(D.min(1).mean()+D.min(0).mean())/2
    if not close(f.GetHausdorffDistance(),e,1e-4): rep('hausdorff max',a.size,f.GetHausdorffDistance(),e,desc(x),a.tolist(),b.tolist())
    if not close(f.GetAverageHausdorffDistance(),v,1e-4): rep('hausdorff avg',a.size,f.GetAverageHausdorffDistance(),v,desc(x),a.tolist(),b.tolist())
@chk
def shape():
    s=shp(); a=(binary(s)*N.integers(1,3,s)).astype(np.uint8); im=I(a); f=sitk.LabelShapeStatisticsImageFilter(); f.ComputeFeretDiameterOn(); f.ComputePerimeterOn(); f.ComputeOrientedBoundingBoxOn(); f.Execute(im); d=a.ndim; vox=np.prod(im.GetSpacing())
    if sorted(f.GetLabels())!=sorted(set(a.flat)-{0}): rep('shape labels',a.size,f.GetLabels(),a.tolist())
    for l in f.GetLabels():
        m=a==l; ix=xyz(m); P=pts(im,ix); n=len(ix); c=P.mean(0); T=lambda k,g,e,tol=1e-5: close(g,e,tol) or rep('shape '+k,a.size,'label',l,'got',g,'expected',e,desc(im),a.tolist())
        T('n',f.GetNumberOfPixels(l),n); T('size',f.GetPhysicalSize(l),n*vox); T('centroid',f.GetCentroid(l),c)
        T('bbox',f.GetBoundingBox(l),list(ix.min(0))+list(np.ptp(ix,0)+1))
        T('feret',f.GetFeretDiameter(l),math.sqrt(((P[:,None]-P[None])**2).sum(-1).max()))
        cov=(P-c).T@(P-c)/n; cov2=cov+np.zeros((d,d)); w=np.linalg.eigvalsh(cov); g=np.array(f.GetPrincipalMoments(l))
        # ITK adds the spread inside a voxel
        dd=np.array(im.GetDirection()).reshape(d,d); inner=dd@np.diag(np.array(im.GetSpacing())**2/12)@dd.T; w2=np.linalg.eigvalsh(cov+inner)
        if not close(g,w,1e-4) and not close(g,w2,1e-4): rep('shape moments',a.size,'label',l,g,w,w2,desc(im),a.tolist())
        T('radius',f.GetEquivalentSphericalRadius(l),(n*vox*math.gamma(d/2+1)/math.pi**(d/2))**(1/d))
        bd=np.zeros(s,bool)
        for k in range(d): sl=[slice(None)]*d; sl[k]=0; bd[tuple(sl)]=1; sl[k]=-1; bd[tuple(sl)]=1
        T('border',f.GetNumberOfPixelsOnBorder(l),(m&bd).sum())
        # oriented box must hold every voxel corner and its origin/axes must be consistent
        try:
            o,z=np.array(f.GetOrientedBoundingBoxOrigin(l)),np.array(f.GetOrientedBoundingBoxSize(l)); M=np.array(f.GetOrientedBoundingBoxDirection(l)).reshape(d,d)
            cs=np.concatenate([pts(im,ix+np.array(h)) for h in itertools.product((-.5,.5),repeat=d)]); loc=(cs-o)@M.T; loc2=(cs-o)@M
            ok=any(np.all(L.min(0)>-1e-4) and np.all(L.max(0)<z+1e-4) for L in (loc,loc2)); 
            if not ok: rep('shape obb does not hold object',a.size,'label',l,o,z,M.round(3).tolist(),loc.min(0),loc.max(0),desc(im),a.tolist())
            elif not any(close(L.max(0)-L.min(0),z,1e-4) for L in (loc,loc2)): rep('shape obb not tight',a.size,'label',l,z,np.ptp(loc,0),desc(im),a.tolist())
        except RuntimeError as e: rep('shape obb exc',a.size,str(e)[-150:])
@chk
def intensity():
    s=shp(); a=(binary(s)*N.integers(1,3,s)).astype(np.uint8); v=grey(s); im=I(a); vi=sitk.GetImageFromArray(v); vi.CopyInformation(im); f=sitk.LabelIntensityStatisticsImageFilter(); f.Execute(im,vi)
    for l in f.GetLabels():
        m=a==l; x=v[m].astype(float); n=len(x); T=lambda k,g,e,tol=1e-4: close(g,e,tol) or rep('intensity '+k,a.size,v.dtype,'label',l,'got',g,'expected',e,desc(im),a.tolist(),v.tolist())
        T('min',f.GetMinimum(l),x.min()); T('max',f.GetMaximum(l),x.max()); T('mean',f.GetMean(l),x.mean()); T('sum',f.GetSum(l),x.sum())
        if n>1: T('var',f.GetVariance(l),x.var(ddof=1)); T('std',f.GetStandardDeviation(l),x.std(ddof=1))
        if v[tuple(f.GetMinimumIndex(l)[::-1])]!=x.min(): rep('intensity minindex',a.size)
        if v[tuple(f.GetMaximumIndex(l)[::-1])]!=x.max(): rep('intensity maxindex',a.size)
        if x.sum()>1e-3 and x.min()>=0: T('cog',f.GetCenterOfGravity(l),(pts(im,xyz(m))*x[:,None]).sum(0)/x.sum())
        if v.dtype!=np.float64 and v.dtype!=np.float32: 
            lo,hi=np.sort(x)[(n-1)//2],np.sort(x)[n//2]; g=f.GetMedian(l)
            if not lo-1<=g<=hi+1: rep('intensity median',a.size,v.dtype,g,lo,hi,x.tolist())
@chk
def lstats():
    s=shp(); a=(binary(s)*N.integers(1,3,s)).astype(np.uint8); v=grey(s); im=I(a); vi=sitk.GetImageFromArray(v); vi.CopyInformation(im); f=sitk.LabelStatisticsImageFilter(); f.UseHistogramsOff(); f.Execute(vi,im)
    for l in f.GetLabels():
        x=v[a==l].astype(float); ix=xyz(a==l); T=lambda k,g,e: close(g,e,1e-4) or rep('lstats '+k,a.size,v.dtype,l,g,e,a.tolist(),v.tolist())
        T('count',f.GetCount(l),len(x)); T('mean',f.GetMean(l),x.mean()); T('sum',f.GetSum(l),x.sum()); T('min',f.GetMinimum(l),x.min()); T('max',f.GetMaximum(l),x.max()); T('bbox',f.GetBoundingBox(l),[z for i in range(a.ndim) for z in (ix[:,i].min(),ix[:,i].max())])
        if len(x)>1: T('var',f.GetVariance(l),x.var(ddof=1))
    g=sitk.StatisticsImageFilter(); g.Execute(vi); x=v.astype(float)
    if not close([g.GetMean(),g.GetSum(),g.GetMinimum(),g.GetMaximum()],[x.mean(),x.sum(),x.min(),x.max()],1e-5) or (x.size>1 and not close(g.GetVariance(),x.var(ddof=1),1e-4)): rep('stats',a.size,v.tolist())
def same(p,q): # same partition
    p,q=p.reshape(-1),q.reshape(-1); return np.array_equal(p==0,q==0) and len(set(zip(p.tolist(),q.tolist())))==len(set(p.tolist()))==len(set(q.tolist()))
@chk
def cc():
    a=binary(shp()); full=R.random()<.5; im=I(a); o=A(sitk.ConnectedComponent(im,full)); e,_=ndi.label(a,struct(a.ndim,full))
    if not same(o,e): rep(f'cc full{full}',a.size,a.tolist(),o.tolist())
    mn=R.choice((0,2,3)); q=sitk.RelabelComponent(sitk.GetImageFromArray(e.astype(np.uint32)),mn,True); w=A(q); c=np.bincount(w.reshape(-1))[1:]
    if list(c)!=sorted([z for z in np.bincount(e.reshape(-1))[1:] if z>=mn],reverse=True): rep('relabel',a.size,mn,e.tolist(),w.tolist())
    v=grey(a.shape,np.int16); z=R.choice((0,1,2)); o=A(sitk.ScalarConnectedComponent(I(v),z,full)); e=np.zeros(v.shape,int); k=0; st=[tuple(x) for x in np.argwhere(struct(a.ndim,full))-1]
    for i in np.ndindex(v.shape):
        if e[i]: continue
        k+=1; e[i]=k; Q=[i]
        while Q:
            p=Q.pop()
            for h in st:
                y=tuple(np.add(p,h))
                if all(0<=y[j]<v.shape[j] for j in range(v.ndim)) and not e[y] and abs(int(v[y])-int(v[p]))<=z: e[y]=k; Q.append(y)
    if len(set(zip(o.reshape(-1).tolist(),e.reshape(-1).tolist())))!=k or len(set(o.reshape(-1).tolist()))!=k: rep(f'scalarcc full{full}',a.size,z,v.tolist(),o.tolist())
KT=dict(ball=sitk.sitkBall,box=sitk.sitkBox,cross=sitk.sitkCross)
def foot(k,r): # r in x,y,z order
    d=len(r); g=np.indices([2*x+1 for x in r[::-1]])-np.array(r[::-1]).reshape((-1,)+(1,)*d); rr=np.array(r[::-1]).reshape((-1,)+(1,)*d)
    if k=='box': return np.ones(g.shape[1:],bool)
    if k=='cross': return (g!=0).sum(0)<=1
@chk
def morph():
    s=shp(); k=R.choice(('box','cross')); r=[R.choice((0,1,1,2,3)) for _ in s]; F=foot(k,r); v=grey(s,R.choice((np.uint8,np.int16,np.float32))); im=I(v); lo,hi=(-1e30,1e30)
    dil=lambda x: ndi.maximum_filter(x.astype(float),footprint=F,mode='constant',cval=lo); ero=lambda x: ndi.minimum_filter(x.astype(float),footprint=F,mode='constant',cval=hi)
    for n,g,e in (('dilate',sitk.GrayscaleDilate(im,r,KT[k]),dil(v)),('erode',sitk.GrayscaleErode(im,r,KT[k]),ero(v)),('open',sitk.GrayscaleMorphologicalOpening(im,r,KT[k],True),dil(ero(v))),('close',sitk.GrayscaleMorphologicalClosing(im,r,KT[k],True),ero(dil(v)))):
        if not close(A(g),e,1e-4): rep(f'grey {n} {k}',v.size,r,v.dtype,v.tolist(),A(g).tolist(),e.tolist())
    b=binary(s); im=I(b); t=b.astype(bool)
    for bf in (True,False):
        g=A(sitk.BinaryErode(im,r,KT[k],0,1,bf)); e=ndi.binary_erosion(t,F,border_value=1 if bf else 0)
        if not np.array_equal(g,e): rep(f'bin erode {k} bf{bf}',b.size,r,b.tolist(),g.tolist(),e.astype(int).tolist())
        g=A(sitk.BinaryDilate(im,r,KT[k],0,1,bf)); e=ndi.binary_dilation(t,F,border_value=1 if bf else 0)
        if not np.array_equal(g,e): rep(f'bin dilate {k} bf{bf}',b.size,r,b.tolist(),g.tolist(),e.astype(int).tolist())
    g=A(sitk.BinaryMorphologicalOpening(im,r,KT[k])); e=ndi.binary_dilation(ndi.binary_erosion(t,F,border_value=1),F)
    e0=ndi.binary_dilation(ndi.binary_erosion(t,F,border_value=0),F)
    if not np.array_equal(g,e) and not np.array_equal(g,e0): rep(f'bin open {k}',b.size,r,b.tolist(),g.tolist(),e.astype(int).tolist())
    g=A(sitk.BinaryMorphologicalClosing(im,r,KT[k],1,True)); pw=[(3*max(r)+1,)*2]*b.ndim; e=ndi.binary_erosion(ndi.binary_dilation(np.pad(t,pw),F),F)[tuple(slice(p[0],-p[0]) for p in pw)]
    if not np.array_equal(g,e): rep(f'bin close {k}',b.size,r,b.tolist(),g.tolist(),e.astype(int).tolist())
def recon(m,k,st): # by dilation
    m=np.minimum(m,k)
    while 1:
        n=np.minimum(ndi.maximum_filter(m,footprint=st,mode='nearest'),k)
        if np.array_equal(n,m): return m
        m=n
@chk
def geodesic():
    s=shp(); v=grey(s,np.int16); full=R.random()<.5; st=struct(len(s),full); im=I(v); f=v.astype(float); h=R.choice((1,2,5)); T=lambda n,g,e: np.array_equal(A(g).astype(float),e) or rep(f'{n} full{full}',v.size,h,v.tolist(),A(g).tolist(),e.tolist())
    bd=np.ones(s,bool)
    if min(s)>2: bd[tuple(slice(1,-1) for _ in s)]=0
    T('fillhole',sitk.GrayscaleFillhole(im,full),-recon(np.where(bd,-f,-1e9),-f,st)); T('grindpeak',sitk.GrayscaleGrindPeak(im,full),recon(np.where(bd,f,-1e9),f,st))
    T('hmax',sitk.HMaxima(im,h,full) if 0 else sitk.HMaxima(im,h),recon(f-h,f,struct(len(s),False))); T('hmin',sitk.HMinima(im,h,full),-recon(-f-h,-f,st))
    m=np.minimum(f-N.integers(0,6,s),f); mi=sitk.GetImageFromArray(m.astype(np.int16)); mi.CopyInformation(im); T('recdil',sitk.ReconstructionByDilation(mi,im,full),recon(m,f,st))
    m=f+N.integers(0,6,s); mi=sitk.GetImageFromArray(m.astype(np.int16)); mi.CopyInformation(im); T('recero',sitk.ReconstructionByErosion(mi,im,full),-recon(-m,-f,st))
    if v.min()!=v.max():
        T('regmax',sitk.RegionalMaxima(im,0,1,full,True),(f-recon(f-.5,f,st)>0).astype(float)); T('regmin',sitk.RegionalMinima(im,0,1,full,True),(-f-recon(-f-.5,-f,st)>0).astype(float))
    b=binary(s); bi=I(b); T('binfill',sitk.BinaryFillhole(bi,full,1),(~(recon(np.where(bd,1-b,0).astype(float),(1-b).astype(float),st)>0)).astype(float))
    mk=(b & binary(s)).astype(np.uint8); mi=sitk.GetImageFromArray(mk); mi.CopyInformation(bi); T('binrec',sitk.BinaryReconstructionByDilation(mi,bi,0,1,full),recon(mk.astype(float),b.astype(float),st))
@chk
def ranks():
    s=shp(); v=grey(s); r=[R.choice((0,1,2)) for _ in s]; im=I(v); F=[2*x+1 for x in r[::-1]]
    g=A(sitk.Median(im,r)); e=ndi.median_filter(v,size=F,mode='nearest')
    if not close(g,e): rep('median',v.size,r,v.dtype,v.tolist(),g.tolist(),e.tolist())
    p=[(x,x) for x in r[::-1]]; w=np.lib.stride_tricks.sliding_window_view(np.pad(v.astype(float),p,constant_values=np.nan),F).reshape(s+(-1,))
    z=v.astype(np.float32); q=I(z); w=np.lib.stride_tricks.sliding_window_view(np.pad(z.astype(float),p,constant_values=np.nan),F).reshape(s+(-1,))
    g=A(sitk.BoxMean(q,r)); 
    if not close(g,np.nanmean(w,-1),1e-3): rep('boxmean',v.size,r,z.tolist(),g.tolist(),np.nanmean(w,-1).tolist())
    g=A(sitk.Mean(q,r)); e=ndi.uniform_filter(z.astype(float),size=F,mode='nearest')
    if not close(g,e,1e-3): rep('mean',v.size,r,z.tolist(),g.tolist(),e.tolist())
@chk
def resample():
    d=R.choice((2,3)); s=shp(d); v=grey(s,np.float64); im=I(v); out=geo(sitk.Image([R.randint(1,7) for _ in range(d)],sitk.sitkFloat64)); 
    if R.random()<.7: out.SetSpacing([z*R.choice((1,.5,.8)) for z in im.GetSpacing()]); out.SetOrigin(pts(im,[[R.choice((0,.5,-1,1.25)) for _ in range(d)]])[0].tolist()); 
    if R.random()<.5: out.SetDirection(im.GetDirection())
    M=np.eye(d)+R.choice((0,.2))*N.normal(size=(d,d)); tr=sitk.AffineTransform(d); tr.SetMatrix(M.flatten().tolist()); tr.SetTranslation((R.choice((0,1))*N.normal(size=d)).tolist()); tr.SetCenter(pts(im,[[0]*d])[0].tolist())
    ix=np.array([i[::-1] for i in np.ndindex(out.GetSize()[::-1])]); P=pts(out,ix); c=np.array(tr.GetCenter()); Q=(P-c)@M.T+c+np.array(tr.GetTranslation())
    D=np.array(im.GetDirection()).reshape(d,d); ci=((Q-np.array(im.GetOrigin()))@D)/np.array(im.GetSpacing()); sz=np.array(im.GetSize()); edge=np.any(np.minimum(abs(ci+.5),abs(ci-sz+.5))<1e-5,1); ins=np.all((ci>=-.5)&(ci<sz-.5),1)
    cl=np.clip(ci,0,sz-1); lin=ndi.map_coordinates(v,cl.T[::-1],order=1,mode='nearest'); half=np.any(abs(ci-np.floor(ci)-.5)<1e-5,1); nn=v[tuple(np.clip(np.floor(ci+.5).astype(int),0,sz-1).T[::-1])]
    for n,it,e,sk in (('linear',sitk.sitkLinear,lin,edge),('nearest',sitk.sitkNearestNeighbor,nn,edge|half)):
        g=A(sitk.Resample(im,out,tr,it,-999.0)).reshape(-1); e=np.where(ins,e,-999.0); w=(~sk)&(abs(g-e)>1e-3*(1+abs(e)))
        if w.any(): i=int(np.argmax(w)); rep('resample '+n,v.size,'in',desc(im),'at index',ci[i].tolist(),'got',g[i],'expected',e[i],v.tolist() if v.size<12 else '')
@chk
def grids():
    d=R.choice((2,3)); s=shp(d); v=grey(s,np.int16)+100; im=I(v.astype(np.int16)); L={}
    P=pts(im,[i[::-1] for i in np.ndindex(s)]); key=lambda p: tuple(np.round(p,3)+0.0)
    for p,x in zip(P,v.reshape(-1)): L[key(p)]=x
    lo,hi=[R.randint(0,3) for _ in s],[R.randint(0,3) for _ in s]; o=list(range(d)); R.shuffle(o)
    T=[('flip',sitk.Flip(im,[R.random()<.5 for _ in s])),('permute',sitk.PermuteAxes(im,o)),('pad',sitk.ConstantPad(im,lo,hi,0)),('dicomorient',sitk.DICOMOrient(im,R.choice(('LPS','RAS','LAS','SPL','AIR')))) if d==3 else ('flip0',sitk.Flip(im,[True]*d)),('flipabout',None)]
    sz=np.array(s[::-1]); a=[R.randint(0,z-1) for z in sz]; b=[R.randint(1,z-x) for z,x in zip(sz,a)]; T.append(('roi',sitk.RegionOfInterest(im,b,a))); T.append(('crop',sitk.Crop(im,a,[int(z-x-y) for z,x,y in zip(sz,a,b)])))
    st=[R.choice((1,2,3)) for _ in s]; T.append(('slice',im[tuple(slice(None,None,x*R.choice((1,-1)) if z>1 else 1) for x,z in zip(st,sz))]))
    for n,g in T:
        if g is None: continue
        ga=A(g); Pg=pts(g,[i[::-1] for i in np.ndindex(ga.shape)]); w=[(p.tolist(),int(x),int(L.get(key(p),0))) for p,x in zip(Pg,ga.reshape(-1)) if L.get(key(p),0)!=x]
        if w: rep('grid '+n,v.size,desc(im),desc(g),lo,hi,a,b,st,w[:2])
        if n in('flip','permute','dicomorient','flip0','pad') and (ga!=0).sum()!=v.size: rep('grid lost '+n,v.size,desc(im))
    fac=[R.choice((1,2,3)) for _ in s]
    if all(z>=x for z,x in zip(sz,fac)):
        f=I(v.astype(np.float64)); g=sitk.BinShrink(f,fac); ga=A(g); os=[z//x for z,x in zip(sz,fac)]
        e=np.zeros(os[::-1]); 
        for i in np.ndindex(tuple(os[::-1])): e[i]=v[tuple(slice(i[k]*fac[::-1][k],(i[k]+1)*fac[::-1][k]) for k in range(d))].mean()
        if not close(ga,e,1e-4): rep('binshrink',v.size,fac,v.tolist(),ga.tolist(),e.tolist())
        c0=pts(f,[[(x-1)/2 for x in fac]])[0]
        if not close(g.GetOrigin(),c0,1e-6): rep('binshrink origin',v.size,fac,desc(f),g.GetOrigin(),c0)
        g=sitk.Shrink(im,fac); ga=A(g); Pg=pts(g,[i[::-1] for i in np.ndindex(ga.shape)]); 
        # every output value must come from the input pixel nearest to its position (within half a step)
        w=[(p.tolist(),int(x)) for p,x in zip(Pg,ga.reshape(-1)) if x not in v.reshape(-1)[np.max(abs((P-p)@np.array(im.GetDirection()).reshape(d,d)/np.array(im.GetSpacing())),1)<=.5+1e-6]]
        if w: rep('shrink',v.size,fac,desc(im),w[:2],v.tolist())
@chk
def diffs():
    s=shp(); v=grey(s,np.float64); im=I(v); sp=np.array(im.GetSpacing())[::-1]; p=np.pad(v,1,mode='edge'); d=v.ndim; c=tuple(slice(1,-1) for _ in s); G=[];L=0
    for k in range(d):
        u=[slice(1,-1)]*d; w=[slice(1,-1)]*d; u[k]=slice(2,None); w[k]=slice(None,-2); G.append((p[tuple(u)]-p[tuple(w)])/2/sp[k]); L=L+(p[tuple(u)]+p[tuple(w)]-2*v)/sp[k]**2
    g=A(sitk.GradientMagnitude(im)); e=np.sqrt(sum(x*x for x in G))
    if not close(g,e,1e-4): rep('gradmag',v.size,desc(im),v.tolist(),g.tolist(),e.tolist())
    g=A(sitk.Laplacian(im)); 
    if not close(g,L,1e-4): rep('laplacian',v.size,desc(im),v.tolist(),g.tolist(),np.asarray(L).tolist())
    D=np.array(im.GetDirection()).reshape(d,d); g=A(sitk.Gradient(im,True,True)); e=np.stack(G[::-1],-1)@D.T
    if not close(g,e,1e-3): rep('gradient',v.size,desc(im),v.tolist(),g.tolist(),e.tolist())
    k=R.randrange(d); g=A(sitk.Derivative(im,k,1,True)); e=G[d-1-k]
    if not close(g,e,1e-4) and not close(g,-e,1e-4): rep('derivative',v.size,k,desc(im),v.tolist(),g.tolist(),e.tolist())
@chk
def points():
    s=shp(); v=grey(s); im=I(v); d=v.ndim; k=R.randrange(d); ax=d-1-k; f=v.astype(float)
    for n,g,e in (('max',sitk.MaximumProjection(im,k),f.max(ax,keepdims=1)),('min',sitk.MinimumProjection(im,k),f.min(ax,keepdims=1)),('mean',sitk.MeanProjection(im,k),f.mean(ax,keepdims=1)),('sum',sitk.SumProjection(im,k),f.sum(ax,keepdims=1)),('median',sitk.MedianProjection(im,k),None)):
        if e is None: q=np.sort(f,ax); e=np.take(q,[s[ax]//2],ax)
        if not close(A(g),e,1e-4): rep('proj '+n,v.size,v.dtype,k,v.tolist(),A(g).tolist(),e.tolist())
    a,b=sorted((float(R.randint(-5,40)),float(R.randint(-5,40)))); g=A(sitk.BinaryThreshold(im,a,b,1,0)) if not(v.dtype==np.uint8 and a<0) else None
    if g is not None and not np.array_equal(g,(f>=a)&(f<=b)): rep('threshold',v.size,v.dtype,a,b,v.tolist(),g.tolist())
    l=(binary(s)*N.integers(1,4,s)).astype(np.uint8); li=I(l); full=R.random()<.5; st=struct(d,full); g=A(sitk.LabelContour(li,full,0)); e=np.zeros(s,int)
    pl=np.pad(l.astype(int),1,constant_values=-1); w=np.lib.stride_tricks.sliding_window_view(pl,(3,)*d)[...,st]; e=np.where(np.any((w!=l[...,None])&(w>=0),-1),l,0)
    if not np.array_equal(g,e): rep(f'labelcontour full{full}',l.size,l.tolist(),g.tolist(),e.tolist())
    b=binary(s); g=A(sitk.BinaryContour(I(b),full,0,1)); e=contour(b.astype(bool),full)
    if not np.array_equal(g,e): rep(f'binarycontour full{full}',b.size,b.tolist(),g.tolist(),e.astype(int).tolist())
@chk
def conv():
    d=2; s=shp(d,8); v=grey(s,np.float64); ks=tuple(R.choice((1,3,2,5)) for _ in s); k=N.integers(0,4,ks).astype(float); k[0,0]+=1; im=I(v); ki=sitk.GetImageFromArray(k)
    for bn,b,m in (('zero',sitk.ConvolutionImageFilter.ZERO_PAD,'constant'),('neumann',sitk.ConvolutionImageFilter.ZERO_FLUX_NEUMANN_PAD,'nearest')):
        r=[]
        for F in (sitk.Convolution,sitk.FFTConvolution):
            r.append(A(F(im,ki,False,b,sitk.ConvolutionImageFilter.SAME)))
        if not close(r[0],r[1],1e-6): rep('conv differs from fftconv '+bn,v.size+k.size,v.tolist(),k.tolist(),r[0].tolist(),r[1].tolist())
        e=ndi.convolve(v,k,mode=m,origin=[0 if z%2 else 0 for z in ks])
        if all(z%2 for z in ks) and not close(r[0],e,1e-6): rep('conv '+bn,v.size+k.size,v.tolist(),k.tolist(),r[0].tolist(),e.tolist())
names=[n for n in C if not only or n in only]; i=0
while time.time()-t0<secs:
    n=names[i%len(names)]; i+=1; cnt[n]+=1
    try: C[n]()
    except Exception as e: rep('EXC '+n+' '+repr(e)[-160:],1,traceback.format_exc()[-300:])
print(json.dumps(dict(n=cnt,bad=bad),default=str))
