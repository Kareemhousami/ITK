# every greek an engine reports, compared with the change of the price of the same engine
import QuantLib as q,random,collections,math,traceback
D0=q.Date(15,6,2026); q.Settings.instance().evaluationDate=D0; dc=q.Actual365Fixed(); print('CASE QuantLib',q.__version__)
C,P=q.Option.Call,q.Option.Put; OFF=[0]
E=lambda n:D0+n+OFF[0]
print('INFO',[x for x in dir(q) if x.endswith('Engine')])
class M:
    def __init__(s,S,r,d,v,**k):
        s.S,s.r,s.d,s.v=S,r,d,v; s.qs,s.qr,s.qd,s.qv=[q.SimpleQuote(x) for x in (S,r,d,v)]
        ts=lambda x:q.YieldTermStructureHandle(q.FlatForward(D0,q.QuoteHandle(x),dc)); s.R,s.D=ts(s.qr),ts(s.qd); s.V=q.BlackVolTermStructureHandle(q.BlackConstantVol(D0,q.NullCalendar(),q.QuoteHandle(s.qv),dc))
        s.p=q.BlackScholesMertonProcess(q.QuoteHandle(s.qs),s.D,s.R,s.V); s.fr=q.YieldTermStructureHandle(q.FlatForward(D0,0.03,dc)); s.fv=q.BlackVolTermStructureHandle(q.BlackConstantVol(D0,q.NullCalendar(),0.12,dc)); s.co=q.QuoteHandle(q.SimpleQuote(0.3)); s.x=k
van=lambda t,K:q.PlainVanillaPayoff(t,K)
def V(o,e): o.setPricingEngine(e); return o
F={}
def add(n,f,**k): F[n]=(f,k)
eu=lambda m,t,K,n:q.VanillaOption(van(t,K),q.EuropeanExercise(E(n))); am=lambda m,t,K,n:q.VanillaOption(van(t,K),q.AmericanExercise(D0,E(n)))
add('AnalyticEuropean',lambda m,t,K,n:V(eu(m,t,K,n),q.AnalyticEuropeanEngine(m.p)))
for nm,pf in (('CashOrNothing',lambda t,K:q.CashOrNothingPayoff(t,K,10.)),('AssetOrNothing',lambda t,K:q.AssetOrNothingPayoff(t,K)),('Gap',lambda t,K:q.GapPayoff(t,K,K*1.05))):
    add('AnalyticEuropean '+nm,lambda m,t,K,n,pf=pf:V(q.VanillaOption(pf(t,K),q.EuropeanExercise(E(n))),q.AnalyticEuropeanEngine(m.p)))
add('BinomialCRR eu',lambda m,t,K,n:V(eu(m,t,K,n),q.BinomialCRRVanillaEngine(m.p,801)),tol=2e-2); add('BinomialLR am',lambda m,t,K,n:V(am(m,t,K,n),q.BinomialLRVanillaEngine(m.p,801)),tol=2e-2)
add('FD eu',lambda m,t,K,n:V(eu(m,t,K,n),q.FdBlackScholesVanillaEngine(m.p,200,400)),tol=1e-2); add('FD am',lambda m,t,K,n:V(am(m,t,K,n),q.FdBlackScholesVanillaEngine(m.p,200,400)),tol=1e-2)
dv=lambda n:q.DividendVector([E(max(2,n//4)),E(max(3,n//2))],[1.5,2.0])
add('AnalyticDividendEuropean',lambda m,t,K,n:V(eu(m,t,K,n),q.AnalyticDividendEuropeanEngine(m.p,dv(400))),nmin=420,fixeddiv=1); add('FD eu dividends',lambda m,t,K,n:V(eu(m,t,K,n),q.FdBlackScholesVanillaEngine(m.p,dv(400),200,400)),tol=1e-2,nmin=420)
add('BaroneAdesiWhaley',lambda m,t,K,n:V(am(m,t,K,n),q.BaroneAdesiWhaleyApproximationEngine(m.p))); add('BjerksundStensland',lambda m,t,K,n:V(am(m,t,K,n),q.BjerksundStenslandApproximationEngine(m.p))); add('JuQuadratic',lambda m,t,K,n:V(am(m,t,K,n),q.JuQuadraticApproximationEngine(m.p)))
for nm,ex in (('at hit',False),('at expiry',True)):
    for pn,pf in (('Cash',lambda t,K:q.CashOrNothingPayoff(t,K,10.)),('Asset',lambda t,K:q.AssetOrNothingPayoff(t,K))):
        for en,eng in (('KI','AnalyticDigitalAmericanEngine'),('KO','AnalyticDigitalAmericanKOEngine')):
            add(f'DigitalAmerican {en} {pn} {nm}',lambda m,t,K,n,ex=ex,pf=pf,eng=eng:V(q.VanillaOption(pf(t,K),q.AmericanExercise(D0,E(n),ex)),getattr(q,eng)(m.p)))
for bt in ('DownIn','UpIn','DownOut','UpOut'):
    lv=0.85 if 'Down' in bt else 1.2
    b=lambda m,t,K,n,bt=bt,lv=lv:q.BarrierOption(getattr(q.Barrier,bt),100*lv,3.0,van(t,K),q.EuropeanExercise(E(n)))
    add('AnalyticBarrier '+bt,lambda m,t,K,n,b=b:V(b(m,t,K,n),q.AnalyticBarrierEngine(m.p))); add('FD barrier '+bt,lambda m,t,K,n,b=b:V(b(m,t,K,n),q.FdBlackScholesBarrierEngine(m.p,200,400)),tol=2e-2)
    add('BinomialBarrier '+bt,lambda m,t,K,n,b=b:V(b(m,t,K,n),q.BinomialBarrierEngine(m.p,'crr',400)),tol=8e-2)
    add('AnalyticBinaryBarrier '+bt,lambda m,t,K,n,bt=bt,lv=lv:V(q.BarrierOption(getattr(q.Barrier,bt),100*lv,0.,q.CashOrNothingPayoff(t,K,10.),q.AmericanExercise(D0,E(n),True)),q.AnalyticBinaryBarrierEngine(m.p)))
for bt in ('KnockIn','KnockOut'):
    add('AnalyticDoubleBarrier '+bt,lambda m,t,K,n,bt=bt:V(q.DoubleBarrierOption(getattr(q.DoubleBarrier,bt),75,130,0.,van(t,K),q.EuropeanExercise(E(n))),q.AnalyticDoubleBarrierEngine(m.p,8)))
    add('FD double barrier '+bt,lambda m,t,K,n,bt=bt:V(q.DoubleBarrierOption(getattr(q.DoubleBarrier,bt),75,130,0.,van(t,K),q.EuropeanExercise(E(n))),q.FdHestonDoubleBarrierEngine(m.p)),tol=2e-2)
geo,ari=q.Average.Geometric,q.Average.Arithmetic; fx=lambda n:[E(int(n*k/10)) for k in range(1,11)]
add('Asian cont. geometric',lambda m,t,K,n:V(q.ContinuousAveragingAsianOption(geo,van(t,K),q.EuropeanExercise(E(n))),q.AnalyticContinuousGeometricAveragePriceAsianEngine(m.p)))
for nm,a,run,pf in (('new',geo,1.0,0),('seasoned',geo,100.**3,3)):
    add('Asian discrete geometric '+nm,lambda m,t,K,n,run=run,pf=pf:V(q.DiscreteAveragingAsianOption(geo,run,pf,fx(n),van(t,K),q.EuropeanExercise(E(n))),q.AnalyticDiscreteGeometricAveragePriceAsianEngine(m.p)))
    add('Asian geometric strike '+nm,lambda m,t,K,n,run=run,pf=pf:V(q.DiscreteAveragingAsianOption(geo,run,pf,fx(n),van(t,K),q.EuropeanExercise(E(n))),q.AnalyticDiscreteGeometricAverageStrikeAsianEngine(m.p)))
for nm,run,pf in (('new',0.0,0),('seasoned',300.,3),('seasoned ITM',900.,7)):
    add('TurnbullWakeman '+nm,lambda m,t,K,n,run=run,pf=pf:V(q.DiscreteAveragingAsianOption(ari,run,pf,fx(n),van(t,K),q.EuropeanExercise(E(n))),q.TurnbullWakemanAsianEngine(m.p)))
    add('FD Asian '+nm,lambda m,t,K,n,run=run,pf=pf:V(q.DiscreteAveragingAsianOption(ari,run,pf,fx(n),van(t,K),q.EuropeanExercise(E(n))),q.FdBlackScholesAsianEngine(m.p,100,100,50)),tol=5e-2,few=1)
add('Asian Levy',lambda m,t,K,n:V(q.ContinuousAveragingAsianOption(ari,van(t,K),q.EuropeanExercise(E(n))),q.ContinuousArithmeticAsianLevyEngine(m.p,q.QuoteHandle(q.SimpleQuote(100.)),D0-30)))
add('Lookback floating',lambda m,t,K,n:V(q.ContinuousFloatingLookbackOption(90. if t==C else 112.,q.FloatingTypePayoff(t),q.EuropeanExercise(E(n))),q.AnalyticContinuousFloatingLookbackEngine(m.p)))
add('Lookback fixed',lambda m,t,K,n:V(q.ContinuousFixedLookbackOption(112. if t==C else 90.,van(t,K),q.EuropeanExercise(E(n))),q.AnalyticContinuousFixedLookbackEngine(m.p)))
add('Lookback partial floating',lambda m,t,K,n:V(q.ContinuousPartialFloatingLookbackOption(90. if t==C else 112.,1.,E(n//2),q.FloatingTypePayoff(t),q.EuropeanExercise(E(n))),q.AnalyticContinuousPartialFloatingLookbackEngine(m.p)))
add('Lookback partial fixed',lambda m,t,K,n:V(q.ContinuousPartialFixedLookbackOption(E(n//2),van(t,K),q.EuropeanExercise(E(n))),q.AnalyticContinuousPartialFixedLookbackEngine(m.p)))
rs=lambda n:[E(n//3),E(2*n//3)]
add('Cliquet',lambda m,t,K,n:V(q.CliquetOption(q.PercentageStrikePayoff(t,K/100),q.EuropeanExercise(E(n)),rs(n)),q.AnalyticCliquetEngine(m.p))); add('Performance',lambda m,t,K,n:V(q.CliquetOption(q.PercentageStrikePayoff(t,K/100),q.EuropeanExercise(E(n)),rs(n)),q.AnalyticPerformanceEngine(m.p)))
add('Forward start',lambda m,t,K,n:V(q.ForwardVanillaOption(K/100,E(n//3),van(t,0.),q.EuropeanExercise(E(n))),q.ForwardEuropeanEngine(m.p)))
add('Forward performance',lambda m,t,K,n:V(q.ForwardVanillaOption(K/100,E(n//3),van(t,0.),q.EuropeanExercise(E(n))),q.ForwardPerformanceEuropeanEngine(m.p)))
add('Quanto',lambda m,t,K,n:V(q.QuantoVanillaOption(van(t,K),q.EuropeanExercise(E(n))),q.QuantoEuropeanEngine(m.p,m.fr,m.fv,m.co)))
add('Quanto forward',lambda m,t,K,n:V(q.QuantoForwardVanillaOption(K/100,E(n//3),van(t,0.),q.EuropeanExercise(E(n))),q.QuantoForwardEuropeanEngine(m.p,m.fr,m.fv,m.co)))
for t2 in (C,P): add('Compound '+('call' if t2==C else 'put'),lambda m,t,K,n,t2=t2:V(q.CompoundOption(van(t2,6.),q.EuropeanExercise(E(n//2)),van(t,K),q.EuropeanExercise(E(n))),q.AnalyticCompoundOptionEngine(m.p)))
add('Simple chooser',lambda m,t,K,n:V(q.SimpleChooserOption(E(n//2),K,q.EuropeanExercise(E(n))),q.AnalyticSimpleChooserEngine(m.p))); add('Complex chooser',lambda m,t,K,n:V(q.ComplexChooserOption(E(n//3),K,K*1.05,q.EuropeanExercise(E(n)),q.EuropeanExercise(E(n+60))),q.AnalyticComplexChooserEngine(m.p)))
add('Holder extensible',lambda m,t,K,n:V(q.HolderExtensibleOption(t,1.,E(n+90),K*1.05,van(t,K),q.EuropeanExercise(E(n))),q.AnalyticHolderExtensibleOptionEngine(m.p)))
add('Writer extensible',lambda m,t,K,n:V(q.WriterExtensibleOption(van(t,K),q.EuropeanExercise(E(n)),van(t,K*1.05),q.EuropeanExercise(E(n+90))),q.AnalyticWriterExtensibleOptionEngine(m.p)))
add('Margrabe eu',lambda m,t,K,n:V(q.MargrabeOption(1,1,q.EuropeanExercise(E(n))),q.AnalyticEuropeanMargrabeEngine(m.p,M(95,m.r,.02,.3).p,.4))); add('Margrabe am',lambda m,t,K,n:V(q.MargrabeOption(1,1,q.AmericanExercise(D0,E(n))),q.AnalyticAmericanMargrabeEngine(m.p,M(95,m.r,.02,.3).p,.4)))
hp=lambda m:q.HestonModel(q.HestonProcess(m.R,m.D,q.QuoteHandle(m.qs),m.v**2,1.5,m.v**2,.4,-.6))
add('FD Heston eu',lambda m,t,K,n:V(eu(m,t,K,n),q.FdHestonVanillaEngine(hp(m),100,200,50)),tol=3e-2,few=1,novega=1); add('FD Heston am',lambda m,t,K,n:V(am(m,t,K,n),q.FdHestonVanillaEngine(hp(m),100,200,50)),tol=3e-2,few=1,novega=1)
add('FD CEV',lambda m,t,K,n:V(eu(m,t,K,n),q.FdCEVVanillaEngine(m.S,m.v,1.,m.R)),tol=2e-2)
G=['delta','gamma','vega','rho','dividendRho','theta','thetaPerDay','strikeSensitivity','elasticity','deltaForward','itmCashProbability','qvega','qrho','qlambda']
random.seed(4)
par=[(100.,.05,.02,.25,C,101.,365),(100.,.05,.02,.25,P,99.,365),(100.,.02,.06,.4,C,95.,500),(100.,.03,.0,.15,P,108.,450),(100.,-.01,.01,.2,C,103.,730),(100.,.04,.04,.3,P,97.,600),(107.,.05,.03,.2,C,110.,900),(93.,.01,.03,.35,P,90.,430)]
R=collections.OrderedDict(); 
for name,(f,k) in F.items():
    tol=k.get('tol',2e-4)
    for S,r,d,v,t,K,n in par[:3 if k.get('few') else None]:
        def pr(S=S,r=r,d=d,v=v,n=n,K=K): return f(M(S,r,d,v),t,K,n).NPV()
        try: o=f(M(S,r,d,v),t,K,n); p0=o.NPV()
        except Exception as e: R.setdefault((name,'error'),[]).append(repr(e)[:110].replace('\n',' ')); continue
        big=tol>1e-3; hs,hv,hr=(S*1e-2,1e-2,2e-3) if big else (S*1e-3,1e-4,1e-5)
        def num(gk):
            if gk=='delta': return (pr(S=S+hs)-pr(S=S-hs))/2/hs
            if gk=='gamma': return (pr(S=S+hs)-2*p0+pr(S=S-hs))/hs/hs
            if gk=='vega': return (pr(v=v+hv)-pr(v=v-hv))/2/hv
            if gk=='rho': return (pr(r=r+hr)-pr(r=r-hr))/2/hr
            if gk=='dividendRho': return (pr(d=d+hr)-pr(d=d-hr))/2/hr
            if gk=='strikeSensitivity': return (pr(K=K+.05)-pr(K=K-.05))/.1
            if gk in('theta','thetaPerDay'):
                OFF[0]=1; u=pr(); OFF[0]=-1; w=pr(); OFF[0]=0; return -(u-w)/2*(365 if gk=='theta' else 1)
            if gk=='elasticity': return (pr(S=S+hs)-pr(S=S-hs))/2/hs*S/p0
        sc={'delta':1,'gamma':.02,'vega':40,'rho':60,'dividendRho':60,'theta':5,'thetaPerDay':5/365,'strikeSensitivity':1,'elasticity':5}
        for gk in G[:9]:
            if gk=='vega' and k.get('novega'): continue
            if not hasattr(o,gk): continue
            try: a=getattr(o,gk)()
            except Exception: continue
            try: b=num(gk)
            except Exception as e: continue
            tt=tol*(20 if gk[:5]=='theta' and not big else 5 if gk=='gamma' and not big else 3 if gk[:5]=='theta' or gk=='gamma' else 1)
            e=abs(a-b)/sc[gk]; L=R.setdefault((name,gk),[0,0,0,None]); L[1]+=1
            if e>tt or a!=a: L[0]+=1
            if L[3] is None or e>L[2]: L[2]=e; L[3]=(f'{a:.6g} vs {b:.6g}',('C' if t==C else 'P',S,K,r,d,v,n))
for (n_,g_),v in R.items():
    if g_=='error': print('CASE ERR',n_,len(v),v[0])
    elif v[0]: print('CASE BAD',n_,'|',g_,'|',f'{v[0]}/{v[1]}',v[3][0],v[3][1])
print('CASE checked',len([1 for k in R if k[1]!='error']),'greeks,',len(F),'engines')
