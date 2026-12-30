# exotic prices against an independent simulation (GBM on exact dates, Brownian bridge for continuous barriers) 
import QuantLib as q,numpy as np,math
D0=q.Date(15,6,2026); q.Settings.instance().evaluationDate=D0; dc=q.Actual365Fixed(); C,P=q.Option.Call,q.Option.Put; E=lambda n:D0+n; N=400000; rng=np.random.default_rng(7)
def proc(S,r,d,v): h=lambda x:q.YieldTermStructureHandle(q.FlatForward(D0,x,dc)); return q.BlackScholesMertonProcess(q.QuoteHandle(q.SimpleQuote(S)),h(d),h(r),q.BlackVolTermStructureHandle(q.BlackConstantVol(D0,q.NullCalendar(),v,dc)))
pay=lambda t,x,K:np.maximum(x-K if t==C else K-x,0)
def cum(d1,d2): return
def bs(t,S,K,r,d,v,T):
    from scipy.stats import norm
    a=(np.log(S/K)+(r-d+v*v/2)*T)/v/math.sqrt(T); w=1 if t==C else -1; return w*(S*math.exp(-d*T)*norm.cdf(w*a)-K*math.exp(-r*T)*norm.cdf(w*(a-v*math.sqrt(T))))
def step(x,mu,v,T): z=rng.normal(size=x.size//2); return x+(mu-v*v/2)*T+v*math.sqrt(T)*np.concatenate([z,-z])
def rmax(a,b,v,T): return .5*(a+b+np.sqrt((b-a)**2-2*v*v*T*np.log(rng.uniform(size=a.size))))
def rmin(a,b,v,T): return .5*(a+b-np.sqrt((b-a)**2-2*v*v*T*np.log(rng.uniform(size=a.size))))
BAD={}
def chk(n,mk,x,df,a):
    x=x*df; m,se=x.mean(),x.std()/math.sqrt(x.size)
    try: o=mk()
    except Exception as e: BAD.setdefault((n,'ERR'),[]).append((0,repr(e)[:120],a)); return
    z=abs(o-m)/(se+1e-6); BAD.setdefault((n,'n'),[]).append(0)
    if z>5: BAD.setdefault((n,'BAD'),[]).append((z,f'{o:.5f} sim {m:.5f} +- {se:.5f}',a))
def V(o,e): o.setPricingEngine(e); return o.NPV()
par=[(100.,.05,.02,.25,365),(100.,.02,.06,.4,500),(100.,-.01,.01,.2,730),(100.,.09,.0,.3,200)]
van=lambda t,K:q.PlainVanillaPayoff(t,K); eu=lambda n:q.EuropeanExercise(E(n))
for S,r,d,v,n in par:
    p=proc(S,r,d,v); T=n/365; mu=r-d; l=math.log
    for t in (C,P):
        for K in (90.,100.,112.):
            a=('C' if t==C else 'P',K,r,d,v,n); n1=n//3; T1=n1/365; x0=np.full(N,l(S)); x1=step(x0,mu,v,T1); M1,m1=rmax(x0,x1,v,T1),rmin(x0,x1,v,T1); x2=step(x1,mu,v,T-T1); M2,m2=rmax(x1,x2,v,T-T1),rmin(x1,x2,v,T-T1); X1,X2=np.exp(x1),np.exp(x2); df=math.exp(-r*T); py=pay(t,X2,K); Mx,Mn=np.exp(np.maximum(M1,M2)),np.exp(np.minimum(m1,m2))
            for bt,B,hit in (('DownOut',85.,Mn<=85),('DownIn',85.,Mn<=85),('UpOut',125.,Mx>=125),('UpIn',125.,Mx>=125),('DownOut',99.,Mn<=99),('UpIn',101.,Mx>=101)):
                y=np.where(hit==('In' in bt),py,0.); o=lambda e:V(q.BarrierOption(getattr(q.Barrier,bt),B,0.,van(t,K),eu(n)),e); chk('AnalyticBarrier '+bt,lambda:o(q.AnalyticBarrierEngine(p)),y,df,a+(B,)); 
                ci=np.where(hit==('In' in bt),np.where((X2>K)==(t==C),10.,0),0.); chk('AnalyticBinaryBarrier '+bt,lambda:V(q.BarrierOption(getattr(q.Barrier,bt),B,0.,q.CashOrNothingPayoff(t,K,10.),q.AmericanExercise(D0,E(n),True)),q.AnalyticBinaryBarrierEngine(p)),ci,df,a+(B,))
                h1=np.exp(m1)<=B if 'Down' in bt else np.exp(M1)>=B; y=np.where(h1==('In' in bt),py,0.); chk('PartialBarrier start '+bt,lambda:V(q.PartialTimeBarrierOption(getattr(q.Barrier,bt),q.PartialBarrier.Start,B,0.,E(n1),van(t,K),eu(n)),q.AnalyticPartialTimeBarrierOptionEngine(p)),y,df,a+(B,))
                if 'Out' in bt:
                    h2=np.exp(m2)<=B if 'Down' in bt else np.exp(M2)>=B; chk('PartialBarrier EndB2 '+bt,lambda:V(q.PartialTimeBarrierOption(getattr(q.Barrier,bt),q.PartialBarrier.EndB2,B,0.,E(n1),van(t,K),eu(n)),q.AnalyticPartialTimeBarrierOptionEngine(p)),np.where(h2,0.,py),df,a+(B,))
                    cr=(M2>=l(B))&(m2<=l(B)); chk('PartialBarrier EndB1 '+bt,lambda:V(q.PartialTimeBarrierOption(getattr(q.Barrier,bt),q.PartialBarrier.EndB1,B,0.,E(n1),van(t,K),eu(n)),q.AnalyticPartialTimeBarrierOptionEngine(p)),np.where(cr,0.,py),df,a+(B,))
            for L_,U_ in ((95.,85.),(90.,80.)):
                chk('SoftBarrier DownOut',lambda:V(q.SoftBarrierOption(q.Barrier.DownOut,U_,L_,van(t,K),eu(n)),q.AnalyticSoftBarrierEngine(p)),py*np.clip((Mn-U_)/(L_-U_),0,1),df,a+(L_,U_))
                chk('SoftBarrier DownIn',lambda:V(q.SoftBarrierOption(q.Barrier.DownIn,U_,L_,van(t,K),eu(n)),q.AnalyticSoftBarrierEngine(p)),py*(1-np.clip((Mn-U_)/(L_-U_),0,1)),df,a+(L_,U_))
            mm=112. if t==P else 90.; chk('Lookback floating',lambda:V(q.ContinuousFloatingLookbackOption(mm,q.FloatingTypePayoff(t),eu(n)),q.AnalyticContinuousFloatingLookbackEngine(p)),X2-np.minimum(Mn,mm) if t==C else np.maximum(Mx,mm)-X2,df,a)
            mm=112. if t==C else 90.; chk('Lookback fixed',lambda:V(q.ContinuousFixedLookbackOption(mm,van(t,K),eu(n)),q.AnalyticContinuousFixedLookbackEngine(p)),np.maximum(np.maximum(Mx,mm)-K,0) if t==C else np.maximum(K-np.minimum(Mn,mm),0),df,a)
            chk('Lookback partial fixed',lambda:V(q.ContinuousPartialFixedLookbackOption(E(n1),van(t,K),eu(n)),q.AnalyticContinuousPartialFixedLookbackEngine(p)),np.maximum(np.exp(M2)-K,0) if t==C else np.maximum(K-np.exp(m2),0),df,a)
            for lam in (1.,1.1 if t==C else .9):
                chk(f'Lookback partial floating lambda {"1" if lam==1 else "not 1"}',lambda:V(q.ContinuousPartialFloatingLookbackOption(S,lam,E(n1),q.FloatingTypePayoff(t),eu(n)),q.AnalyticContinuousPartialFloatingLookbackEngine(p)),np.maximum(X2-lam*np.exp(m1),0) if t==C else np.maximum(lam*np.exp(M1)-X2,0),df,a+(lam,))
            d1=math.exp(-r*T1); c1,p1=bs(C,X1,K,r,d,v,T-T1),bs(P,X1,K,r,d,v,T-T1); u=c1 if t==C else p1
            for t2 in (C,P): chk('Compound',lambda:V(q.CompoundOption(van(t2,6.),eu(n1),van(t,K),eu(n)),q.AnalyticCompoundOptionEngine(p)),pay(t2,u,6.),d1,a)
            chk('Simple chooser',lambda:V(q.SimpleChooserOption(E(n1),K,eu(n)),q.AnalyticSimpleChooserEngine(p)),np.maximum(c1,p1),d1,a)
            T3=(n+60)/365; chk('Complex chooser',lambda:V(q.ComplexChooserOption(E(n1),K,K*1.05,eu(n),eu(n+60)),q.AnalyticComplexChooserEngine(p)),np.maximum(c1,bs(P,X1,K*1.05,r,d,v,T3-T1)),d1,a)
            T4=(n+90)/365; K2=K*1.05; ex=bs(t,X2,K2,r,d,v,T4-T); chk('Holder extensible',lambda:V(q.HolderExtensibleOption(t,1.,E(n+90),K2,van(t,K),eu(n)),q.AnalyticHolderExtensibleOptionEngine(p)),np.maximum(np.maximum(py,ex-1.),0),df,a)
            chk('Writer extensible',lambda:V(q.WriterExtensibleOption(van(t,K),eu(n),van(t,K2),eu(n+90)),q.AnalyticWriterExtensibleOptionEngine(p)),np.where(py>0,py,ex),df,a)
            chk('Forward start',lambda:V(q.ForwardVanillaOption(K/100,E(n1),van(t,0.),eu(n)),q.ForwardEuropeanEngine(p)),pay(t,X2,K/100*X1),df,a)
            chk('Cliquet',lambda:V(q.CliquetOption(q.PercentageStrikePayoff(t,K/100),eu(n),[E(n1)]),q.AnalyticCliquetEngine(p)),pay(t,X1,K/100*S)*math.exp(-r*T1)/df+pay(t,X2,K/100*X1),df,a)
            chk('Performance',lambda:V(q.CliquetOption(q.PercentageStrikePayoff(t,K/100),eu(n),[E(n1)]),q.AnalyticPerformanceEngine(p)),pay(t,X1/S,K/100)*math.exp(-r*T1)/df+pay(t,X2/X1,K/100),df,a)
            # two assets
            for rho in (.6,-.4):
                z=rng.normal(size=(2,N)); s2,dd2=.35,.03; w1=v*math.sqrt(T)*z[0]; w2=s2*math.sqrt(T)*(rho*z[0]+math.sqrt(1-rho*rho)*z[1]); A,B=S*np.exp((mu-v*v/2)*T+w1),95*np.exp((r-dd2-s2*s2/2)*T+w2); p2=proc(95.,r,dd2,s2); eng=q.StulzEngine(p,p2,rho); mk=lambda po:V(q.BasketOption(po,eu(n)),eng)
                chk('Stulz min',lambda:mk(q.MinBasketPayoff(van(t,K))),pay(t,np.minimum(A,B),K),df,a+(rho,)); chk('Stulz max',lambda:mk(q.MaxBasketPayoff(van(t,K))),pay(t,np.maximum(A,B),K),df,a+(rho,)); chk('Margrabe',lambda:V(q.MargrabeOption(2,3,eu(n)),q.AnalyticEuropeanMargrabeEngine(p,p2,rho)),np.maximum(2*A-3*B,0),df,a+(rho,))
                if hasattr(q,'TwoAssetCorrelationOption'): chk('Two asset correlation',lambda:V(q.TwoAssetCorrelationOption(t,K,97.,eu(n)),q.AnalyticTwoAssetCorrelationEngine(p,p2,q.QuoteHandle(q.SimpleQuote(rho)))),np.where((A>K)==(t==C),pay(t,B,97.),0),df,a+(rho,))
for (n,k),x in sorted(BAD.items()):
    if k!='n': b=max(x,key=lambda y:y[0]); print('CASE',k,n,f'{len(x)}/{len(BAD.get((n,"n"),x))}',b[1],b[2])
print('CASE prices done',len([1 for k in BAD if k[1]=='n']))
