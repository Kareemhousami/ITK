# second batch, SimpleITK: thresholds, splines, smoothing, arithmetic, FFT, correlation, region growing, files
import sys; A0=sys.argv; exec(open('fz.py').read().split("names=[n for n in C")[0]); C.clear(); import os,tempfile
from scipy import signal
td=tempfile.mkdtemp()
@chk
def files():
    d=R.choice((2,3)); s=shp(d,7); T=R.choice((np.uint8,np.int8,np.int16,np.uint16,np.int32,np.uint32,np.float32,np.float64)); a=(N.random(s)*200-(0 if T in(np.uint8,np.uint16,np.uint32) else 90)).astype(T); im=I(a); ext=R.choice(('nii','nii.gz','nrrd','mha','mhd','nhdr','gipl','vtk','hdf5','mrc')) ; f=f'{td}/x.{ext}'
    try: sitk.WriteImage(im,f); o=sitk.ReadImage(f)
    except RuntimeError as e: return rep(f'EXC file {ext} {T.__name__} '+str(e)[-120:].replace('\n',' '),a.size)
    if o.GetSize()!=im.GetSize(): 
        if not(d==2 and o.GetSize()[:2]==im.GetSize()): rep(f'file {ext} size',a.size,im.GetSize(),o.GetSize())
        return
    if not np.array_equal(A(o),a): rep(f'file {ext} {T.__name__} values',a.size,a.tolist(),A(o).tolist())
    if ext not in('gipl','vtk','mrc'):
        for n,g,e in (('spacing',o.GetSpacing(),im.GetSpacing()),('origin',o.GetOrigin(),im.GetOrigin()),('direction',o.GetDirection(),im.GetDirection())):
            if not close(g,e,1e-4): rep(f'file {ext} {d}D {n}',a.size,'det',round(np.linalg.det(np.array(im.GetDirection()).reshape(d,d))),np.round(e,4).tolist(),np.round(g,4).tolist())
@chk
def bspline():
    d=R.choice((2,3)); s=tuple(R.randint(5,9) for _ in range(d)); v=N.integers(0,50,s).astype(float); im=I(v); o=R.choice((1,2,3,4,5)); it={1:sitk.sitkBSpline1,2:sitk.sitkBSpline2,3:sitk.sitkBSpline3,4:sitk.sitkBSpline4,5:sitk.sitkBSpline5}[o]
    ci=np.array([[R.uniform(0,z-1) for z in im.GetSize()] for _ in range(4)]); P=pts(im,ci); e=ndi.map_coordinates(v,ci.T[::-1],order=o,mode='mirror')
    for p,x,c in zip(P,e,ci):
        g=im.EvaluateAtPhysicalPoint(p.tolist(),it)
        if abs(g-x)>1e-3*(1+abs(x)): rep(f'bspline{o}',v.size,c.tolist(),g,x,im.GetSize())
@chk
def arith():
    s=shp(); T=R.choice((np.uint8,np.int16,np.uint16,np.int32,np.float32)); lo=0 if T in(np.uint8,np.uint16) else -50; a=N.integers(lo,60,s).astype(T); b=N.integers(lo,60,s).astype(T); x=I(a); y=sitk.GetImageFromArray(b); y.CopyInformation(x); p,q=a.astype(float),b.astype(float)
    t=lambda n,g,e: close(A(g),e,1e-4) or rep(f'arith {n} {T.__name__}',a.size,a.tolist(),b.tolist(),A(g).tolist())
    t('absdiff',sitk.AbsoluteValueDifference(x,y),abs(p-q)); t('sqdiff',sitk.SquaredDifference(x,y),(p-q)**2) if T!=np.uint8 else 0; t('max',sitk.Maximum(x,y),np.maximum(p,q)); t('min',sitk.Minimum(x,y),np.minimum(p,q)); t('abs',sitk.Abs(x),abs(p))
    if T!=np.float32 and (b!=0).all(): t('divfloor',sitk.DivideFloor(x,y),np.floor(p/q)); t('mod',sitk.Modulus(x,y),np.fmod(p,q))
    l,h=sorted((R.randint(0,30),R.randint(31,60))); t('clamp',sitk.Clamp(x,x.GetPixelID(),l,h),np.clip(p,l,h)); mk=(b>10).astype(np.uint8); m=sitk.GetImageFromArray(mk); m.CopyInformation(x); t('mask',sitk.Mask(x,m,7.0),np.where(mk,p,7)); t('maskneg',sitk.MaskNegated(x,m,7.0),np.where(mk,7,p))
    f=x if T==np.float32 else sitk.Cast(x,sitk.sitkFloat32)
    if p.max()>p.min(): t('rescale',sitk.RescaleIntensity(f,-3,11),(p-p.min())/(p.max()-p.min())*14-3); t('window',sitk.IntensityWindowing(f,l,h,0,10),np.clip((p-l)/(h-l),0,1)*10)
    if p.size>1 and p.std()>0: t('normalize',sitk.Normalize(f),(p-p.mean())/p.std(ddof=1))
    t('sqrt',sitk.Sqrt(sitk.Abs(f)),np.sqrt(abs(p))); t('atan2',sitk.Atan2(f,sitk.Cast(y,sitk.sitkFloat32)),np.arctan2(p,q))
@chk
def grow():
    s=shp(); v=N.integers(0,6,s).astype(np.int16); im=I(v); sd=tuple(R.randrange(z) for z in im.GetSize()); lo,hi=sorted((R.randint(0,5),R.randint(0,5))); full=R.random()<.5; m=(v>=lo)&(v<=hi); l,_=ndi.label(m,struct(v.ndim,full)); k=l[sd[::-1]]; e=(l==k)&(k>0)
    g=A(sitk.ConnectedThreshold(im,[sd],lo,hi,1,sitk.ConnectedThresholdImageFilter.FullConnectivity if full else sitk.ConnectedThresholdImageFilter.FaceConnectivity))
    if not np.array_equal(g,e): rep(f'connthr full{full}',v.size,sd,lo,hi,v.tolist(),g.tolist())
@chk
def otsu():
    s=shp(2,9); v=N.integers(0,R.choice((4,20,256)),s).astype(np.uint8)
    if v.max()-v.min()<2: return
    f=sitk.OtsuThresholdImageFilter(); f.SetNumberOfHistogramBins(256); f.SetInsideValue(0); f.SetOutsideValue(1); g=A(f.Execute(I(v))).astype(bool); x=v.reshape(-1).astype(float); best=-1
    for t in np.unique(x)[:-1]: w=(x<=t); q=w.mean()*(1-w.mean())*(x[w].mean()-x[~w].mean())**2; best=max(best,q)
    w=~g.reshape(-1)
    if w.all() or not w.any(): return rep('otsu one class',v.size,f.GetThreshold(),v.tolist())
    q=w.mean()*(1-w.mean())*(x[w].mean()-x[~w].mean())**2
    if q<best*(1-.02): rep('otsu not optimal',v.size,f.GetThreshold(),q,best,v.tolist())
@chk
def gauss():
    d=2; s=tuple(R.randint(20,34) for _ in range(d)); v=N.integers(0,50,s).astype(np.float64); im=I(v); sg=[R.uniform(1.2,2.5)*z for z in im.GetSpacing()]; e=ndi.gaussian_filter(v,[a/b for a,b in zip(sg,im.GetSpacing())][::-1],mode='nearest',truncate=8)
    for n,g,t in (('recursive',sitk.SmoothingRecursiveGaussian(im,sg),.35),('discrete',sitk.DiscreteGaussian(im,[z*z for z in sg],64,.0001,True),.35)):
        w=abs(A(g)-e)[8:-8,8:-8].max(); 
        if w>t*3: rep('gauss '+n,v.size,desc(im),sg,w)
@chk
def fft():
    s=tuple(R.choice((1,2,3,4,5,6,8,9,10,15,16)) for _ in range(R.choice((2,3)))); v=N.normal(size=s); im=I(v); g=sitk.ForwardFFT(im); e=np.fft.fftn(v)
    if not np.allclose(A(g),e,atol=1e-6*v.size): rep('fft fwd',v.size,s)
    r=A(sitk.InverseFFT(g)); 
    if not np.allclose(r,v,atol=1e-6*v.size): rep('fft inv',v.size,s)
    h=sitk.RealToHalfHermitianForwardFFT(im); r=A(sitk.HalfHermitianToRealInverseFFT(h,s[-1]%2==1))
    if not np.allclose(r,v,atol=1e-6*v.size): rep('fft half',v.size,s)
    if not np.allclose(A(sitk.FFTShift(im)),np.fft.fftshift(v)): rep('fftshift',v.size,s)
    if not np.allclose(A(sitk.FFTShift(im,True)),np.fft.ifftshift(v)): rep('ifftshift',v.size,s)
@chk
def ncc():
    a=N.random((R.randint(3,9),R.randint(3,9))); b=N.random((R.randint(2,5),R.randint(2,5))); g=A(sitk.FFTNormalizedCorrelation(sitk.GetImageFromArray(a),sitk.GetImageFromArray(b))); H=a.shape[0]+b.shape[0]-1,a.shape[1]+b.shape[1]-1
    if g.shape!=H: return rep('ncc size',a.size,g.shape,H)
    e=np.zeros(H); 
    for i in np.ndindex(H):
        X=[];Y=[]
        for u in np.ndindex(b.shape):
            p=i[0]-b.shape[0]+1+u[0],i[1]-b.shape[1]+1+u[1]
            if 0<=p[0]<a.shape[0] and 0<=p[1]<a.shape[1]: X.append(a[p]);Y.append(b[u])
        X,Y=np.array(X),np.array(Y); X=X-X.mean();Y=Y-Y.mean(); q=np.sqrt((X@X)*(Y@Y)); e[i]=X@Y/q if q>1e-9 else 0
    if not np.allclose(g,e,atol=1e-4): rep('ncc',a.size+b.size,np.abs(g-e).max(),np.argwhere(abs(g-e)>1e-4)[:5].tolist(),a.shape,b.shape)
@chk
def fields():
    d=R.choice((2,3)); s=tuple(R.randint(5,8) for _ in range(d)); G=N.normal(size=(d,d))*.2; im=geo(sitk.Image(list(s[::-1]),sitk.sitkVectorFloat64,d)); ix=np.array([i[::-1] for i in np.ndindex(s)]); P=pts(im,ix); F=(P@G.T).reshape(s+(d,)); f=sitk.GetImageFromArray(F,isVector=True); f.CopyInformation(im)
    g=A(sitk.DisplacementFieldJacobianDeterminant(f)); e=np.linalg.det(np.eye(d)+G); c=g[tuple(slice(1,-1) for _ in s)]
    if not np.allclose(c,e,atol=1e-4): rep(f'jacdet {d}D',c.size,desc(im),'field = G*x',G.round(3).tolist(),'got',c.reshape(-1)[0],'expected',e)
    t=sitk.DisplacementFieldTransform(sitk.Image(f)); x=pts(im,[[R.uniform(1,z-2) for z in im.GetSize()]])[0]; y=np.array(t.TransformPoint(x.tolist()))
    if not close(y,x+G@x,1e-5): rep('disp transform',c.size,x,y,x+G@x)
    y=np.array(sitk.TransformToDisplacementField(sitk.AffineTransform((np.eye(d)+G).flatten().tolist(),[0]*d),sitk.sitkVectorFloat64,im.GetSize(),im.GetOrigin(),im.GetSpacing(),im.GetDirection())[tuple(ix[-1].tolist())])
    if not close(y,G@P[-1],1e-5): rep('to field',c.size)
    q=sitk.InvertDisplacementField(f,60,1e-6,1e-6,True); inv=np.linalg.inv(np.eye(d)+G)
@chk
def labels():
    s=shp(); L=[N.integers(0,3,s).astype(np.uint8) for _ in range(3)]; o=A(sitk.LabelVoting([sitk.GetImageFromArray(l) for l in L],9)); w=np.stack(L); c=np.stack([(w==k).sum(0) for k in range(3)]); m=c.max(0); e=np.where((c==m).sum(0)>1,9,c.argmax(0))
    if not np.array_equal(o,e): rep('labelvoting',L[0].size,[l.tolist() for l in L],o.tolist())
    a=L[0]; im=I(a); lm=sitk.LabelImageToLabelMap(im,0); v=grey(s,np.int16); vi=sitk.GetImageFromArray(v); vi.CopyInformation(im); b=A(sitk.LabelMapMask(lm,vi,1,3,False))
    if not np.array_equal(b,np.where(a==1,v,3)): rep('labelmapmask',a.size)
    mp={0:5,1:0,2:7}; b=A(sitk.ChangeLabel(im,mp)); 
    if not np.array_equal(b,np.vectorize(mp.get)(a)): rep('changelabel',a.size)
    r=A(sitk.RelabelLabelMap(lm)) if 0 else None
    p=1 if s[0]>1 else 0; K=[R.choice((0,1,2)) for _ in s]; g=A(sitk.LabelSetDilate(im,K,False) if hasattr(sitk,'LabelSetDilate') else im)
@chk
def march():
    s=tuple(R.randint(9,14) for _ in range(2)); im=geo(sitk.Image(list(s[::-1]),sitk.sitkFloat64))+1.0; sd=[R.randrange(z) for z in im.GetSize()]; g=A(sitk.FastMarching(im,[sd],1.0,1e9)); D=np.linalg.norm(pts(im,[i[::-1] for i in np.ndindex(s)])-pts(im,[sd])[0],axis=1).reshape(s); h=max(im.GetSpacing())
    if np.any(g<D-1e-6*(1+D)) or np.any(g>D*1.25+1.0*h): rep('fastmarching',g.size,desc(im),sd,np.max(g-D),np.min(g-D))
names=[n for n in C if len(A0)<4 or n in A0[3:]]; i=0; t0=time.time()
while time.time()-t0<secs:
    n=names[i%len(names)]; i+=1; cnt[n]+=1
    try: C[n]()
    except Exception as e: rep('EXC '+n+' '+repr(e)[-200:].replace('\\n',' '),1,traceback.format_exc()[-200:])
print('RUNS',dict(cnt))
for k,v in sorted(bad.items(),key=lambda t:-t[1][0]): print('BAD',v[0],k,'::',v[1][:520])
