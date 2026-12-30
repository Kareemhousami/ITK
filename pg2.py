import itk,numpy as np,sys,collections
E=itk.MathematicalMorphologyEnums; rng=np.random.default_rng(int(sys.argv[1])); np.set_printoptions(linewidth=200)
def flt(f,im,k,a,K):
    I=type(im); o=dict(dil=itk.GrayscaleDilateImageFilter,ero=itk.GrayscaleErodeImageFilter,open=itk.GrayscaleMorphologicalOpeningImageFilter,close=itk.GrayscaleMorphologicalClosingImageFilter)[f][I,I,K].New(Input=im,Kernel=k); d=o.GetAlgorithm(); o.SetAlgorithm(a); o.Update(); return itk.array_from_image(o.GetOutput()),d
# 1. what a single bright point becomes
K=itk.FlatStructuringElement[2]; k=K.Polygon([1,1],4); print('ITK lines',[tuple(l) for l in k.GetLines()],'kernel',[int(k.GetElement(i)) for i in range(k.Size())])
v=np.zeros((9,9),np.uint8); v[4,4]=9; im=itk.image_from_array(v)
for a in('BASIC','VHGW','ANCHOR'): r,d=flt('dil',im,k,getattr(E,'Algorithm_'+a),K); print('ITK',a,'default',d,[(int(y)-4,int(x)-4) for y,x in np.argwhere(r)])
v=rng.integers(0,50,(7,9)).astype(np.uint8); im=itk.image_from_array(v)
for f in('dil','ero'):
    b,_=flt(f,im,k,E.Algorithm_BASIC,K); a,_=flt(f,im,k,E.Algorithm_ANCHOR,K); print('ITK',f,'differs at (y,x)',[(int(y),int(x)) for y,x in np.argwhere(a!=b)]); print('ITK row',v.tolist()); print('ITK got',a.tolist()); print('ITK exp',b.tolist())
# 2. box and polygon kernels, random images: share of wrong pixels, inside and near the border
S=collections.OrderedDict()
for it in range(260):
    d=int(rng.integers(2,4)); K=itk.FlatStructuringElement[d]; s=tuple(int(x) for x in rng.integers(1,20 if d==2 else 12,d)); kd=rng.choice(['box','poly'],p=[.4,.6]); rad=[int(x) for x in rng.integers(0,4,d)]; t=rng.choice(['uint8','int16','float32'])
    if kd=='box': k=K.Box(rad); nm='box'
    else:
        rad=[int(rng.integers(1,4))]*d; nl=int(rng.choice([2,3,4,5,6] if d==2 else [3,4,6,7,9,10])); k=K.Polygon(rad,nl); nm=f'poly{d}d lines{nl} r{rad[0]}'
        if min(s)<8: continue
    hi=int(rng.choice([3,50])); v=rng.integers(0,hi,s).astype(t)+(rng.random(s).astype('float32')*(t=='float32')); v=v.astype(t); im=itk.image_from_array(v)
    for f in('dil','ero','open','close'):
        if kd=='poly' and f in('open','close'): continue
        b,_=flt(f,im,k,E.Algorithm_BASIC,K)
        for al in('ANCHOR','VHGW'):
            a,_=flt(f,im,k,getattr(E,'Algorithm_'+al),K); w=a!=b; c=S.setdefault((nm,f,al),[0,0,0,0,'']); c[0]+=1; c[1]+=bool(w.any()); m=max(rad)*2; inn=w[tuple(slice(m,-m) if z>2*m else slice(0,0) for z in s)]; c[2]+=int(inn.sum()); c[3]+=inn.size
            if w.any() and not c[4]: c[4]=str((s,rad,str(t)))
for q,c in sorted(S.items()):
    if c[1]: print('BAD',*q,'images wrong',c[1],'of',c[0],'inner pixels wrong',c[2],'of',c[3],c[4])
print('RUNS',{q[0] for q in S})
