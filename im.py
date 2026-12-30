# ImageMagick: a result must not depend on threads, cache location, image direction or channel order
import subprocess,numpy as np,sys,os,collections,itertools
from concurrent.futures import ThreadPoolExecutor
M=sys.argv[1]
OPS='''-blur 0x1.5|-blur 3x1|-gaussian-blur 0x1.2|-sharpen 0x1|-unsharp 0x1.5+1+0.02|-median 3|-statistic Median 3x3|-statistic Median 5x3|-statistic Minimum 3x5|-statistic Maximum 4x4|-statistic Mean 3x3|-statistic Mode 3x3|-statistic StandardDeviation 3x3|-statistic RootMeanSquare 3x3|-statistic Nonpeak 3x3|-statistic Gradient 3x3|-statistic Contrast 3x3|-morphology Dilate Disk:2|-morphology Erode Diamond:1|-morphology Open Octagon:2|-morphology Close Square:1|-morphology EdgeOut Diamond|-morphology TopHat Disk:2|-morphology Smooth Diamond:1|-morphology Dilate Rectangle:3x3|-morphology Convolve Gaussian:0x1|-morphology Distance Euclidean:3|-bilateral-blur 5x5|-despeckle|-edge 1|-emboss 0x1|-charcoal 0x1|-canny 0x1+10%+30%|-equalize|-normalize|-contrast-stretch 2%x3%|-linear-stretch 2%x3%|-auto-level|-auto-gamma|-clahe 8x8%+64+2|-clahe 7x5+32+3|-contrast|-sigmoidal-contrast 5,40%|-level 10%,80%,1.3|+level 10%,80%|-gamma 1.7|-negate|-solarize 40%|-posterize 5|-threshold 40%|-auto-threshold otsu|-auto-threshold kapur|-auto-threshold triangle|-black-threshold 30%|-white-threshold 60%|-lat 5x5+3%|-resize 50%|-resize 150%|-resize 13x29!|-filter Lanczos -resize 77%|-filter Mitchell -resize 170%|-adaptive-resize 60%|-scale 60%|-scale 170%|-sample 60%|-interpolative-resize 60%|-magnify|-thumbnail 40%|-liquid-rescale 80%x100%|-rotate 90|-rotate 180|-rotate 270|-transpose|-transverse|-shave 2x1|-border 3x2|-frame 4x4+1+1|-raise 3x3|-roll +3+5|-chop 3x2+4+1|-splice 3x2+4+1|-trim|-deskew 40%|-shear 10x5|-rotate 17|-swirl 40|-implode 0.3|-wave 2x9|-spread 0|-vignette 0x2|-sepia-tone 70%|-modulate 90,120,130|-colorspace Lab|-colorspace HSL|-colorspace YCbCr|-colorspace Gray|-colorspace LinearGray|-colorspace OkLab|-colorize 20%|-grayscale Rec709Luma|-separate -combine|-evaluate Multiply 0.7|-evaluate Log 20|-evaluate Median 3|-function Polynomial 2,-1,0.3|-fx u*0.5+0.1|-kmeans 4|-colors 6 +dither|-mean-shift 5x5+10%|-kuwahara 1.5|-local-contrast 5x30%|-wavelet-denoise 5%|-selective-blur 0x1+20%|-adaptive-blur 0x1|-adaptive-sharpen 0x1|-rotational-blur 5|-motion-blur 0x2+30|-shade 30x30|-paint 2|-integral|-range-threshold 10%,20%,60%,70%|-white-balance|-hough-lines 5x5+20|-convolve 1,2,1,2,4,2,1,2,1|-distort SRT 1.2,20|-distort Affine 0,0,2,1,20,0,22,3,0,20,1,22|-distort Barrel 0.0,0.0,-0.1,1.1|-distort Perspective 0,0,1,1,20,0,18,2,0,20,2,19,20,20,19,18|-repage 0x0+0+0 -virtual-pixel edge -blur 0x3|-polynomial 0.5,1|-evaluate-sequence mean|-connected-components 4|-connected-components 8|-fft +delete|-cycle 0|-segment 1x1|-lowlight-stretch 1x1|-color-threshold red-blue|-channel G -blur 0x1 +channel|-channel A -negate +channel|-channel R -statistic Median 3x3 +channel|-channel RB -evaluate Multiply 0.5 +channel'''.split('|')
g=np.random.default_rng(3)
def img(h,w,ch,kind):
    a=g.integers(0,65536,(h,w,ch)).astype(np.uint16)
    if kind==1: a=(np.cumsum(np.cumsum(g.normal(0,1,(h,w,ch)),0),1)); a=((a-a.min())/(np.ptp(a)+1e-9)*65535).astype(np.uint16)
    if kind==2: a=(g.random((h,w,ch))>.6).astype(np.uint16)*65535
    return a
def run(a,op,env=None,pre=()):
    h,w,ch=a.shape; f={1:'gray',3:'rgb',4:'rgba'}[ch]; e={**os.environ,'MAGICK_THREAD_LIMIT':'1',**(env or {})}
    c=[M,*pre,'-size',f'{w}x{h}','-depth','16','-endian','LSB',f'{f}:-','-set','option:seed','7',*op.split(),'-define','quantum:format=floating-point','-depth','32','-endian','LSB']
    try: p=subprocess.run(c+['miff:-'],input=a.astype('<u2').tobytes(),capture_output=True,timeout=40,env=e)
    except subprocess.TimeoutExpired: return 'timeout',None
    if p.returncode<0 or p.returncode>=128: return 'crash %d'%p.returncode,p.stderr[-160:]
    if p.returncode or not p.stdout: return 'err',p.stderr[-120:]
    q=subprocess.run([M,'miff:-','-define','quantum:format=floating-point','-depth','32','-endian','LSB','rgba:-'],input=p.stdout,capture_output=True,env=e); i=subprocess.run([M,'identify','-format','%w %h\n','miff:-'],input=p.stdout,capture_output=True,text=False,env=e).stdout.split()
    w2,h2=int(i[0]),int(i[1]); v=np.frombuffer(q.stdout,'<f4'); return 'ok',v.reshape(-1,h2,w2,4)[0] if v.size%(w2*h2*4)==0 else v
def d(a,b,tol):
    if a.shape!=b.shape: return f'shape {a.shape} {b.shape}'
    m=np.abs(np.nan_to_num(a,nan=9)-np.nan_to_num(b,nan=9)); n=int((m.max(-1)>tol).sum()); return f'{n}/{m[...,0].size} max {m.max():.3g}' if n else ''
R=collections.defaultdict(list)
def job(t):
    try: return job_(t)
    except Exception as x: return [(t[0],'script error',t[1],repr(x)[:90])]
def job_(t):
    op,(h,w,ch,k)=t; out=[]; a=img(h,w,ch,k) if 0 else IM[(h,w,ch,k)]; s,b=run(a,op)
    if s!='ok': return [(op,s,(h,w,ch,k),str(b))] if s!='err' else [(op,'err',(h,w,ch,k),str(b))]
    def chk(nm,s2,c,tol=2e-4):
        if s2!='ok': out.append((op,nm+' '+s2,(h,w,ch,k),str(c)[:80])); return
        r=d(b,c,tol); 
        if r: out.append((op,nm,(h,w,ch,k),r))
    for n in ('2','5'): s2,c=run(a,op,{'MAGICK_THREAD_LIMIT':n}); chk('threads '+n,s2,c,1e-6)
    s2,c=run(a,op,pre=('-limit','memory','0','-limit','map','0')); chk('disk cache',s2,c,1e-6)
    s2,c=run(a[:,::-1],op); chk('flop',s2,c[:,::-1] if s2=='ok' and c.ndim==3 else c,2e-3)
    s2,c=run(a[::-1],op); chk('flip',s2,c[::-1] if s2=='ok' and c.ndim==3 else c,2e-3)
    s2,c=run(a.transpose(1,0,2),op); chk('transposed',s2,c.transpose(1,0,2) if s2=='ok' and c.ndim==3 else c,2e-3)
    if ch>=3:
        p=[2,0,1]+[3]*(ch==4); s2,c=run(a[:,:,p],op); q=np.argsort(p[:3]).tolist()+[3]; chk('channels',s2,c[...,q] if s2=='ok' and c.ndim==3 else c,2e-3)
    if ch==1: s2,c=run(np.repeat(a,3,2),op); chk('gray=rgb',s2,c,2e-3)
    return out
SH=[(23,31,3,0),(24,17,3,1),(40,33,1,1),(21,26,4,1),(1,30,3,0),(30,1,3,0),(2,19,3,1),(19,3,4,0),(64,70,3,2)]; IM={s:img(*s) for s in SH}
with ThreadPoolExecutor(4) as ex:
    for o in ex.map(job,itertools.product(OPS,SH)):
        for op,nm,s,r in o: R[op,nm].append((s,r))
E_=[k for k in R if k[1]=='err' and len(R[k])==len(SH)]; print('CASE ops',len(OPS),'never ran:',[k[0] for k in E_])
for (op,nm),v in sorted(R.items(),key=lambda x:(x[0][1],x[0][0])):
    if nm!='err': print('CASE',nm,'|',op,'|',len(v),v[0][0],v[0][1][:70])
