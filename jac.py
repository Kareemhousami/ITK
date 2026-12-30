# analytic parameter derivatives against central differences, and the effect on a registration
import itk, numpy as np, sys
rng=np.random.default_rng(5); D=itk.D
def P(v): 
    p=itk.Point[D,len(v)]()
    for i,x in enumerate(v): p[i]=float(x)
    return p
def jac(t,x):
    J=itk.Array2D[D](); t.ComputeJacobianWithRespectToParameters(P(x),J); return np.array([[J.GetElement(i,j) if hasattr(J,'GetElement') else J(i,j) for j in range(t.GetNumberOfParameters())] for i in range(3)])
def num(t,x):
    p=np.array([t.GetParameters().GetElement(i) for i in range(t.GetNumberOfParameters())]); R=[]
    for k in range(len(p)):
        o=[]
        for s in(1,-1):
            q=itk.OptimizerParameters[D](len(p)); 
            for i in range(len(p)): q.SetElement(i,float(p[i]+(s*1e-6 if i==k else 0)))
            t.SetParameters(q); y=t.TransformPoint(P(x)); o.append([y[i] for i in range(3)])
        R.append((np.array(o[0])-o[1])/2e-6)
    q=itk.OptimizerParameters[D](len(p)); [q.SetElement(i,float(p[i])) for i in range(len(p))]; t.SetParameters(q); return np.array(R).T
def setp(t,v):
    q=itk.OptimizerParameters[D](len(v)); [q.SetElement(i,float(v[i])) for i in range(len(v))]; t.SetParameters(q)
for name,mk in dict(CenteredAffineTransform=lambda:(itk.CenteredAffineTransform[D,3].New(),np.r_[(np.eye(3)+rng.normal(0,.1,(3,3))).ravel(),rng.uniform(80,120,3),rng.normal(0,5,3)]),
  CenteredEuler3DTransform=lambda:(itk.CenteredEuler3DTransform[D].New(),np.r_[rng.normal(0,.2,3),rng.uniform(80,120,3),rng.normal(0,5,3)]),
  ComposeScaleSkewVersor3DTransform=lambda:(itk.ComposeScaleSkewVersor3DTransform[D].New(),np.r_[rng.normal(0,.12,3),rng.normal(0,5,3),rng.uniform(.8,1.2,3),rng.normal(0,.1,3)]),
  ScaleSkewVersor3DTransform=lambda:(itk.ScaleSkewVersor3DTransform[D].New(),np.r_[rng.normal(0,.12,3),rng.normal(0,5,3),rng.uniform(.8,1.2,3),rng.normal(0,.1,6)]),
  Similarity3DTransform=lambda:(itk.Similarity3DTransform[D].New(),np.r_[rng.normal(0,.12,3),rng.normal(0,5,3),1.1]),
  VersorRigid3DTransform=lambda:(itk.VersorRigid3DTransform[D].New(),np.r_[rng.normal(0,.12,3),rng.normal(0,5,3)]),
  AffineTransform=lambda:(itk.AffineTransform[D,3].New(),np.r_[(np.eye(3)+rng.normal(0,.1,(3,3))).ravel(),rng.normal(0,5,3)]),
  Euler3DTransform=lambda:(itk.Euler3DTransform[D].New(),np.r_[rng.normal(0,.2,3),rng.normal(0,5,3)]),
  CenteredSimilarity2D=None or (lambda:(None,None))).items():
    try:
        w=0; col=set(); mx=0
        for _ in range(20):
            t,v=mk()
            if t is None: break
            if 'Centered' not in name: t.SetCenter(P(rng.uniform(80,120,3)))
            setp(t,v); x=rng.uniform(0,200,3); a=jac(t,x); b=num(t,x); d=np.abs(a-b); bad=d>1e-3*(1+np.abs(b)); w+=bad.any(); col|=set(np.where(bad.any(0))[0].tolist()); rel=np.linalg.norm(a-b,axis=0)/(np.linalg.norm(b,axis=0)+1e-9); mx=max(mx,rel.max())
        if t is not None: print('CASE',name,'wrong in',w,'of 20, columns',sorted(col),'largest relative error of a column %.3g'%mx)
    except Exception as e: print('CASE',name,'ERR',repr(e)[:200])
