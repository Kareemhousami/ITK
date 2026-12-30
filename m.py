import QuantLib as q,numpy as np,scipy.stats as st,scipy.special as sp,scipy.interpolate as si,math,random
rng=np.random.default_rng(1); print('INFO',[x for x in dir(q) if any(k in x for k in('Distribution','Interpolation','Spline','Integr','Cubic','Bessel','Matrix','Normal'))])
def T(n,f,g,args,tol=1e-6,rel=True):
    bad=[];er=0
    for a in args:
        try: x=f(*a)
        except Exception as e: er+=1; m=repr(e)[:80]; continue
        y=g(*a); d=abs(x-y)/(max(abs(y),1e-3) if rel else 1)
        if not d<=tol: bad.append((d if d==d else 1e99,a,x,y))
    if bad: b=max(bad); print('CASE BAD',n,f'{len(bad)}/{len(args)}',b[1],'got',b[2],'ref',b[3])
    if er: print('CASE ERR',n,er,m)
U=lambda lo,hi:float(rng.uniform(lo,hi)); I=lambda a,b:int(rng.integers(a,b))
try: T('CumNormal',lambda x:q.CumulativeNormalDistribution()(x),st.norm.cdf,[(U(-9,9),) for _ in range(500)],1e-9)
except Exception as e: print('CASE ERR cn',e)
T('InvCumNormal',lambda x:q.InverseCumulativeNormal()(x),st.norm.ppf,[(10**U(-12,0),) for _ in range(300)]+[(1-10**U(-10,-1),) for _ in range(300)],1e-7)
T('MoroInvCumNormal',lambda x:q.MoroInverseCumulativeNormal()(x),st.norm.ppf,[(U(1e-6,1-1e-6),) for _ in range(300)],1e-5)
bv=lambda r,x,y:st.multivariate_normal.cdf([x,y],cov=[[1,r],[r,1]],abseps=1e-10,releps=1e-10)
A=[(r,U(-4,4),U(-4,4)) for r in (-1+1e-9,-.9999,-.97,-.93,-.9,-.75,-.4,0.,.2,.5,.75,.9,.925,.93,.97,.9999) for _ in range(40)]
for n in ('BivariateCumulativeNormalDistribution','BivariateCumulativeNormalDistributionWe04DP','BivariateCumulativeNormalDistributionDr78'):
    if hasattr(q,n): T(n,lambda r,x,y,n=n:getattr(q,n)(r)(x,y),bv,A,1e-4 if 'Dr' in n else 1e-7,False)
T('NonCentralChi2',lambda d,l,x:q.NonCentralCumulativeChiSquareDistribution(d,l)(x),lambda d,l,x:st.ncx2.cdf(x,d,l),[(U(.3,40),U(.1,60),U(.01,120)) for _ in range(400)],1e-5,False)
for n,g in (('CumulativeStudentDistribution',lambda k,x:st.t.cdf(x,k)),('InverseCumulativeStudent',lambda k,x:st.t.ppf(x,k)),('StudentDistribution',lambda k,x:st.t.pdf(x,k))):
    if hasattr(q,n): T(n,lambda k,x,n=n:getattr(q,n)(k)(x),g,[(I(1,40),U(.001,.999) if 'Inv' in n else U(-8,8)) for _ in range(300)],1e-5)
for n,g in (('CumulativePoissonDistribution',lambda m,k:st.poisson.cdf(k,m)),('PoissonDistribution',lambda m,k:st.poisson.pmf(k,m))):
    if hasattr(q,n): T(n,lambda m,k,n=n:getattr(q,n)(m)(k),g,[(U(.01,60),I(0,90)) for _ in range(300)],1e-6)
for n,g in (('CumulativeGammaDistribution',lambda a,x:st.gamma.cdf(x,a)),('GammaDistribution',lambda a,x:st.gamma.pdf(x,a)),('CumulativeChiSquareDistribution',lambda a,x:st.chi2.cdf(x,a))):
    if hasattr(q,n): T(n,lambda a,x,n=n:getattr(q,n)(a)(x),g,[(U(.2,50),U(.01,90)) for _ in range(300)],1e-5)
if hasattr(q,'BinomialDistribution'): T('Binomial',lambda p,n,k:q.BinomialDistribution(p,n)(k),lambda p,n,k:st.binom.pmf(k,n,p),[(U(.01,.99),I(1,90),I(0,90)) for _ in range(300)],1e-6)
if hasattr(q,'CumulativeBinomialDistribution'): T('CumBinomial',lambda p,n,k:q.CumulativeBinomialDistribution(p,n)(k),lambda p,n,k:st.binom.cdf(k,n,p),[(U(.01,.99),I(1,90),I(0,90)) for _ in range(300)],1e-6)
T('GammaLog',lambda x:q.GammaFunction().logValue(x),sp.gammaln,[(U(.05,200),) for _ in range(300)],1e-8); T('Gamma',lambda x:q.GammaFunction().value(x),sp.gamma,[(U(-6.9,20),) for _ in range(300)],1e-6)
for n,g in (('modifiedBesselFunction_i',sp.iv),('modifiedBesselFunction_k',sp.kv),('modifiedBesselFunction_i_exponentiallyWeighted',sp.ive),('modifiedBesselFunction_k_exponentiallyWeighted',lambda a,b:sp.kv(a,b)*math.exp(-b))):
    if hasattr(q,n): T(n,getattr(q,n),g,[(U(0,8),U(.01,40)) for _ in range(300)],1e-6)
for k in range(12):
    N=I(4,12); x=np.sort(rng.uniform(0,10,N)); 
    if min(np.diff(x))<.05: continue
    y=rng.normal(0,1,N); X=[(U(x[0],x[-1]),) for _ in range(60)]; xl,yl=list(map(float,x)),list(map(float,y)); yp=[abs(v)+.1 for v in yl]
    pos=lambda f:lambda t:float(np.exp(f(np.log(yp)))(t))
    for n,g in (('LinearInterpolation',lambda t:np.interp(t,x,y)),('CubicNaturalSpline',si.CubicSpline(x,y,bc_type='natural')),('AkimaCubicInterpolation',si.Akima1DInterpolator(x,y)),('ForwardFlatInterpolation',lambda t:y[np.searchsorted(x,t,'right')-1]),('BackwardFlatInterpolation',lambda t:y[np.searchsorted(x,t,'left')])):
        if hasattr(q,n): T(n+f' #{k}',lambda t,n=n:getattr(q,n)(xl,yl)(t),lambda t,g=g:float(g(t)),X,1e-8,False)
    if hasattr(q,'LogLinearInterpolation'): T('LogLinear',lambda t:q.LogLinearInterpolation(xl,yp)(t),lambda t:math.exp(np.interp(t,x,np.log(yp))),X,1e-8)
    if hasattr(q,'LogCubicNaturalSpline'): f=si.CubicSpline(x,np.log(yp),bc_type='natural'); T('LogCubicNatural',lambda t:q.LogCubicNaturalSpline(xl,yp)(t),lambda t:math.exp(f(t)),X,1e-8)
    if hasattr(q,'CubicNaturalSpline'):
        f=si.CubicSpline(x,y,bc_type='natural'); c=q.CubicNaturalSpline(xl,yl)
        for n,nu in (('derivative',1),('secondDerivative',2)): T('spline '+n,lambda t:getattr(c,n)(t,True),lambda t:float(f(t,nu)),X,1e-6,False)
        if hasattr(c,'primitive'): T('spline primitive',lambda t:c.primitive(t,True),lambda t:float(f.integrate(x[0],t)),X,1e-7,False)
def mat(a): m=q.Matrix(*a.shape); [m.__getitem__(i).__setitem__(j,float(a[i,j])) for i in range(a.shape[0]) for j in range(a.shape[1])]; return m
arr=lambda m:np.array([[m[i][j] for j in range(m.columns())] for i in range(m.rows())])
for k in range(30):
    n=I(2,7); a=rng.normal(0,1,(n,n+2)); c=a@a.T; 
    if k%3==0: a=rng.normal(0,1,(n,max(1,n-1))); c=a@a.T
    d=np.sqrt(np.diag(c)); c=c/np.outer(d,d)
    for nm in ('CholeskyDecomposition','pseudoSqrt'):
        if hasattr(q,nm) and not(nm[0]=='C' and k%3==0):
            try: r=arr(getattr(q,nm)(mat(c))); e=abs(r@r.T-c).max(); e>1e-8 and print('CASE BAD',nm,k,n,e)
            except Exception as x: print('CASE ERR',nm,repr(x)[:90])
    b=rng.normal(0,1,(n+I(0,4),n)); s=q.SVD(mat(b)); e=abs(arr(s.U())@arr(s.S())@arr(s.V()).T-b).max(); e>1e-9 and print('CASE BAD SVD',b.shape,e)
    try: e=abs(arr(q.inverse(mat(b[:n])))@b[:n]-np.eye(n)).max(); e>1e-7 and print('CASE BAD inverse',e)
    except AttributeError: pass
h=q.IncrementalStatistics() if hasattr(q,'IncrementalStatistics') else None
for nm in ('Statistics','IncrementalStatistics','RiskStatistics'):
    if not hasattr(q,nm): continue
    for w in (0,1):
        s=getattr(q,nm)(); v=rng.gamma(2,1,40); W=rng.uniform(.1,2,40) if w else np.ones(40); [s.add(float(a),float(b)) for a,b in zip(v,W)]; mu=(v*W).sum()/W.sum(); N=40; var=((v-mu)**2*W).sum()/W.sum()*N/(N-1)
        for n,r in (('mean',mu),('variance',var),('min',v.min()),('max',v.max()),('skewness',st.skew(v,bias=False) if not w else None),('kurtosis',st.kurtosis(v,bias=False) if not w else None),('errorEstimate',math.sqrt(var/N))):
            if r is None or not hasattr(s,n): continue
            g=getattr(s,n)(); abs(g-r)>1e-8 and print('CASE BAD stat',nm,n,'weights' if w else '',g,r)
print('CASE math done')
