import SimpleITK as s,numpy as np,sys,subprocess
if len(sys.argv)>1:
    k=sys.argv[1]; P=lambda *x:print(*x,end=' ',flush=True); a=s.AffineTransform([1.1,.1,0,0,.9,.2,.05,0,1.],[3.,4,5],[1.,2,3])
    f=s.GetImageFromArray(np.random.default_rng(1).normal(0,2,(9,10,11,3)),isVector=True); f.SetSpacing((5,5,5)); f.SetOrigin((-20,-20,-20))
    if k.startswith('mnc'): d=int(k[3]); im=s.GetImageFromArray(np.random.default_rng(1).integers(0,200,(3,5,9,7)[4-d:],dtype=np.uint8)); s.WriteImage(im,'x.mnc'); P('written'); r=s.ReadImage('x.mnc'); P('read',r.GetSize()); P(np.array_equal(s.GetArrayFromImage(r),s.GetArrayFromImage(im)))
    else:
        t={'affine':a,'translation':s.TranslationTransform(3,[1.,2,3]),'euler':s.Euler3DTransform((1.,2,3),.1,.2,.3,(4.,5,6)),'field':s.DisplacementFieldTransform(s.Image(f)),'composite':s.CompositeTransform([a,s.Euler3DTransform((1.,2,3),.1,.2,.3,(4.,5,6))]),'mixed':s.CompositeTransform([a,s.DisplacementFieldTransform(s.Image(f))])}[k]; s.WriteTransform(t,'x.xfm'); P('written'); r=s.ReadTransform('x.xfm'); P('read'); p=np.random.default_rng(2).uniform(-15,20,(50,3)); P('max error',max(np.abs(np.array(t.TransformPoint(q.tolist()))-r.TransformPoint(q.tolist())).max() for q in p))
    sys.exit()
print('CASE',s.Version().VersionString(),s.Version().ITKVersionString(),sys.platform)
for k in ('mnc2','mnc3','mnc4','affine','translation','euler','field','composite','mixed'):
    p=subprocess.run([sys.executable,__file__,k],capture_output=True,text=True,timeout=100); print('CASE',k,'exit',p.returncode,p.stdout,p.stderr.strip().split('\n')[-1][:110])
