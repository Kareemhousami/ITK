# ITK 6.0rc1 transforms: Jacobians against finite differences, inverses, vectors, parameter round trips
import itk,numpy as np,sys,collections,traceback
rng=np.random.default_rng(int(sys.argv[1])); bad=collections.OrderedDict(); cnt=collections.Counter()
def rep(k,*a):
    b=bad.setdefault(k,[0,'']); b[0]+=1; b[1]=b[1] or ' | '.join(str(x) for x in a)[:600]
D=itk.D; L={}
def add(n,f,d):
    try: L[n]=(f(),d)
    except Exception as e: print('ITK missing',n,repr(e)[:120])
for n in ('Euler3DTransform','VersorTransform','VersorRigid3DTransform','Similarity3DTransform','ScaleVersor3DTransform','ScaleSkewVersor3DTransform','ComposeScaleSkewVersor3DTransform','QuaternionRigidTransform','CenteredEuler3DTransform','Rigid3DTransform'): add(n,lambda n=n:getattr(itk,n)[D],3)
for n in ('Euler2DTransform','Rigid2DTransform','CenteredRigid2DTransform','Similarity2DTransform','CenteredSimilarity2DTransform'): add(n,lambda n=n:getattr(itk,n)[D],2)
for n in ('AffineTransform','CenteredAffineTransform','ScalableAffineTransform','FixedCenterOfRotationAffineTransform','ScaleTransform','ScaleLogarithmicTransform','TranslationTransform','AzimuthElevationToCartesianTransform','IdentityTransform'):
    for d in (2,3): add(f'{n}{d}',lambda n=n,d=d:getattr(itk,n)[D,d],d)
def mk(n,T,d):
    t=T.New(); c=rng.normal(size=d)*20
    if hasattr(t,'SetCenter') : t.SetCenter(c.tolist())
    if n=='Euler3DTransform': t.SetComputeZYX(bool(rng.integers(2)))
    p=np.array([t.GetParameters()[i] for i in range(t.GetNumberOfParameters())]); q=p+rng.normal(size=len(p))*(.25 if 'Trans' in n and 'Translation' not in n else 3)
    if n=='QuaternionRigidTransform': q[:4]/=np.linalg.norm(q[:4])
    if 'Versor' in n: q[:3]=rng.normal(size=3)*.3
    return t,q
def setp(t,q):
    P=itk.OptimizerParameters[D](len(q)) if hasattr(itk,'OptimizerParameters') else None
    for i,x in enumerate(q): P[i]=float(x)
    t.SetParameters(P)
def getp(t): p=t.GetParameters(); return np.array([p[i] for i in range(t.GetNumberOfParameters())])
def tp(t,x): return np.array(list(t.TransformPoint([float(a) for a in x])))
def mat(m,r,c): return np.array([[m.get(i,j) if hasattr(m,'get') else m(i,j) for j in range(c)] for i in range(r)])
for n,(T,d) in L.items():
    for it in range(12):
        cnt[n]+=1
        try:
            t,q=mk(n,T,d)
            if len(q): setp(t,q)
            q2=getp(t)
            if len(q) and not np.allclose(q2,q,atol=1e-9): rep(n+' params change in round trip',q.round(4),q2.round(4))
            x=rng.normal(size=d)*15; h=1e-5
            if n.startswith('Azimuth'): x=np.abs(x)+1
            N=len(q)
            if N:
                J=itk.Array2D[D](); t.ComputeJacobianWithRespectToParameters([float(a) for a in x],J); J=mat(J,d,N); F=np.zeros((d,N))
                for k in range(N):
                    a,b=q.copy(),q.copy(); a[k]+=h; b[k]-=h; setp(t,a); u=tp(t,x); setp(t,b); F[:,k]=(u-tp(t,x))/2/h
                setp(t,q)
                if not np.allclose(J,F,atol=2e-3*(1+abs(F).max())): rep(n+' parameter jacobian','params',q.round(3),'x',x.round(2),'got',J.round(3).tolist(),'expected',F.round(3).tolist())
            try:
                M=itk.vnl_matrix_fixed[D,d,d]() ; r=t.ComputeJacobianWithRespectToPosition([float(a) for a in x],M); 
            except TypeError:
                M=None
            G=np.stack([(tp(t,x+h*np.eye(d)[k])-tp(t,x-h*np.eye(d)[k]))/2/h for k in range(d)],1)
            if M is not None:
                m=mat(M,d,d)
                if not np.allclose(m,G,atol=1e-3*(1+abs(G).max())): rep(n+' position jacobian',m.round(3).tolist(),G.round(3).tolist())
            v=rng.normal(size=d)
            for nm,VT,e in (('vector',itk.Vector[D,d],G@v),('covariant',itk.CovariantVector[D,d],np.linalg.inv(G).T@v)):
                V=VT()
                for i in range(d): V[i]=float(v[i])
                for how,ar in (('at point',(V,[float(a) for a in x])),('',(V,))):
                    try: r=(t.TransformVector if nm=='vector' else t.TransformCovariantVector)(*ar)
                    except Exception as e2: continue
                    r=np.array([r[i] for i in range(d)])
                    if not np.allclose(r,e,atol=1e-3*(1+abs(e).max())): rep(f'{n} {nm} {how}',q.round(3),v.round(3),'got',r.round(4),'expected',e.round(4))
            try: inv=t.GetInverseTransform()
            except Exception: inv=None
            if inv is not None:
                y=tp(t,x); z=np.array(list(inv.TransformPoint([float(a) for a in y])))
                if not np.allclose(z,x,atol=1e-4*(1+abs(x).max())): rep(n+' inverse',q.round(3),x.round(3),z.round(3))
            if N and hasattr(t,'Clone'):
                c=t.Clone(); 
                if not np.allclose(np.array(list(c.TransformPoint([float(a) for a in x]))),tp(t,x)): rep(n+' clone',q.round(3))
        except Exception as e: rep('EXC '+n+' '+repr(e)[:200],traceback.format_exc()[-200:])
print('RUNS',dict(cnt))
for k,v in bad.items(): print('BAD',v[0],k,'::',v[1])
