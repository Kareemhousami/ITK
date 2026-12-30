# the result must be the same if the pixels are in memory or on disk (magick -limit memory 0 -limit map 0)
import subprocess,numpy as np,sys,os,collections,re
from concurrent.futures import ThreadPoolExecutor
M=sys.argv[1]; os.makedirs('t',exist_ok=True); g=np.random.default_rng(5)
def lst(n): return [l.split()[0] for l in subprocess.run([M,'-list',n],capture_output=True,text=True).stdout.split('\n') if l.strip()]
def mk(n,h,w,ch):
    a=(np.cumsum(np.cumsum(g.normal(0,1,(h,w,ch)),0),1)); a=((a-a.min())/(np.ptp(a)+1e-9)*65535).astype('<u2'); a[::5,::4]=g.integers(0,65536,(len(a[::5]),len(a[0,::4]),ch))
    subprocess.run([M,'-size',f'{w}x{h}','-depth','16','-endian','LSB',{1:'gray',3:'rgb',4:'rgba'}[ch]+':-','-seed','3',f't/{n}.miff'],input=a.tobytes(),check=True)
mk('rgb',37,45,3); mk('rgba',35,41,4); mk('gray',33,39,1); mk('small',17,19,4); mk('b',37,45,3); mk('m',37,45,1)
subprocess.run([M,'t/rgb.miff','-colors','12','-type','Palette','t/pal.miff']); subprocess.run([M,'t/m.miff','-threshold','50%','-type','bilevel','t/bw.miff']); subprocess.run([M,'t/rgb.miff','-colorspace','CMYK','t/cmyk.miff'])
IN=['rgb','rgba','gray','pal','cmyk','bw']
OPS=open('im.py').read().split("OPS='''")[1].split("'''")[0].split('|')
X='''-splice 0x3+4+2|-splice 5x0+4+2|-gravity South -splice 0x5|-gravity Center -splice 4x4|-background none -splice 4x4+2+2|-extent 60x50|-extent 20x20+5+5|-background none -extent 60x50-4-5|-crop 20x15+4+5|-crop 10x10|-gravity center -crop 20x20+0+0 +repage|-shave 3x3|-flip|-flop|-append|+append|-flatten|-mosaic|-background red -flatten|-alpha off|-alpha on|-alpha set|-alpha extract|-alpha opaque|-alpha transparent|-alpha remove|-background blue -alpha remove|-alpha background|-alpha shape|-alpha copy|-alpha associate|-alpha disassociate|-alpha discrete|-fill red -opaque white|-fuzz 20% -fill red -opaque gray50|-fuzz 20% -transparent gray50|-fuzz 30% +transparent gray50|-fuzz 20% -trim +repage|-fill red -draw 'point 3,4'|-fill red -draw 'rectangle 3,4 20,18'|-fill none -stroke blue -draw 'line 2,3 30,20'|-fill rgba(255,0,0,0.5) -draw 'circle 20,20 28,20'|-fill lime -draw 'color 4,5 floodfill'|-fuzz 20% -fill lime -draw 'color 4,5 floodfill'|-fill lime -draw 'color 4,5 replace'|-fill lime -draw 'color 4,5 reset'|-draw 'alpha 4,5 floodfill'|-fuzz 15% -fill red -floodfill +4+5 gray|-region 10x10+4+4 -negate|-region 12x9+4+4 -blur 0x2|-region 12x9+30+30 -fill red -colorize 100%|-tint 40|-monochrome|-type Grayscale|-type Bilevel|-type Palette|-type TrueColorAlpha|-colors 5|-colors 9 -dither FloydSteinberg|-colors 9 -dither Riemersma|-dither FloydSteinberg -posterize 3|-ordered-dither o4x4|-ordered-dither o8x8,4|-ordered-dither checks|-remap t/pal.miff|-dither Riemersma -remap t/pal.miff|-unique-colors|-shadow 60x2+3+3|-polaroid 5|-mattecolor red -frame 5x5+2+1|-bordercolor none -border 3x3|-compose Copy -border 3x3|-stereo 2|-cdl x|-hald-clut t/hald.miff|t/b.miff -clut|t/b.miff -fx u-v|t/b.miff -evaluate-sequence max|t/b.miff -evaluate-sequence median|t/b.miff -average|t/b.miff -morph 2|t/b.miff -compare|t/b.miff -metric RMSE -compare|t/b.miff -metric SSIM -compare|t/b.miff -metric PHASH -compare|t/b.miff -composite|t/b.miff t/m.miff -composite|t/b.miff -layers merge|t/b.miff -layers optimize|t/b.miff -layers coalesce|t/b.miff -layers compare-any|t/b.miff -layers dispose|t/b.miff -layers trim-bounds|t/b.miff -combine|-separate|-separate +append|-channel RGB -separate -combine|-channel R -separate|-channel-fx R=G|-channel-fx red<=>blue|-channel-fx gray=>alpha|t/m.miff -alpha off -compose CopyAlpha -composite|t/small.miff -geometry +5+6 -composite|t/small.miff -gravity southeast -composite|t/small.miff -geometry -5-6 -composite|t/b.miff -compose displace -define compose:args=5x5 -composite|t/b.miff -compose distort -define compose:args=5x5 -composite|t/b.miff -compose blur -define compose:args=3x3 -composite|t/small.miff -tile t/small.miff -draw 'color 0,0 reset' +swap|-complex conjugate|-sparse-color Barycentric '3,3 red 30,5 blue 9,30 lime'|-sparse-color Voronoi '3,3 red 30,5 blue 9,30 lime'|-sparse-color Shepards '3,3 red 30,5 blue 9,30 lime'|-sparse-color Bilinear '3,3 red 30,5 blue 9,30 lime 30,30 black'|-write mpr:x +delete mpr:x|-size 60x50 tile:t/small.miff|-size 40x30 xc:red|-size 40x30 gradient:red-blue|-size 40x30 radial-gradient:red-blue|-size 40x30 plasma:red-blue|-size 40x30 pattern:checkerboard|-size 40x30 canvas:none|-affine 1,0.2,0.1,1,2,3 -transform|-affinity x|-encipher t/k|-encipher t/k -decipher t/k|-stegano 3|-random-threshold 30x60%|-attenuate .5 +noise Gaussian|+noise Impulse|-sketch 0x1+30|-noise 2|-blue-shift 1.5|-auto-orient|-orient RightTop -auto-orient|-orient LeftBottom -auto-orient|-orient BottomRight -auto-orient|-density 72 -resample 50|-set colorspace RGB -colorspace sRGB|-color-matrix '1.2 0.1 0 0 1 0.3 0 0 0.8'|-recolor '1 0 0 0 1 0 0 0 1'|-gamma 0.5,1,2|-strip|-clamp|-depth 4|-depth 1|-quiet -interpolate Bicubic -resize 90x|-interpolate Nearest -distort SRT 30|-virtual-pixel Tile -distort SRT 30|-virtual-pixel Mirror +distort SRT 30|-distort Polar 0|-distort DePolar 0|-distort Arc 60|-distort Shepards '3,3 5,5 30,30 28,29'|-montage'''.split('|')
L=[(i,o) for i in IN for o in OPS+X]+[(i,'-colorspace '+c) for i in ('rgb','rgba','gray') for c in lst('colorspace')]+[(i,f't/{b} -compose {c} -composite') for i in ('rgb','rgba') for b in ('small.miff','b.miff') for c in lst('compose')]+[(i,'-evaluate %s %s'%(e,v)) for i in ('rgb','rgba') for e in lst('evaluate') for v in ('3','30%')]+[(i,f'-intensity {c} -colorspace gray') for i in ('rgb',) for c in lst('intensity')]+[('rgb',f'-virtual-pixel {c} -blur 0x3') for c in lst('virtual-pixel')]
FM=[l.split()[0].rstrip('*') for l in subprocess.run([M,'-list','format'],capture_output=True,text=True).stdout.split('\n') if re.search(r'\srw[-+]\s',l)]
FM=[f for f in FM if f.lower() not in ('mpr','mpri','inline','clipmask','mask','fd','x','null')]
B=['-define','quantum:format=floating-point','-depth','32']
import shlex
def go(cmd,dk):
    e={**os.environ,'MAGICK_THREAD_LIMIT':'1','SOURCE_DATE_EPOCH':'1'}; c=[M]+(['-limit','memory','0','-limit','map','0'] if dk else [])+cmd
    try: p=subprocess.run(c,capture_output=True,timeout=60,env=e)
    except subprocess.TimeoutExpired: return 'timeout',b'',''
    return p.returncode,p.stdout,p.stderr.decode('latin1')[-150:].replace('\n',' ')
def show(x): 
    p=subprocess.run([M,'miff:-','-define','quantum:format=floating-point','-depth','32','-endian','LSB','rgba:-'],input=x,capture_output=True).stdout; return np.frombuffer(p,'<f4')
def cmpm(a,b):
    x,y=show(a),show(b)
    if x.size!=y.size: return f'size {x.size//4} {y.size//4}'
    d=np.abs(np.nan_to_num(x,nan=9)-np.nan_to_num(y,nan=9)).reshape(-1,4).max(1); return f'{int((d>1e-6).sum())}/{d.size} max {d.max():.3g}' if (d>1e-6).any() else ''
def job(t):
    i,o=t
    c=[f't/{i}.miff','-seed','7',*shlex.split(o),*B,'miff:-']; a=go(c,0); b=go(c,1)
    if a[0] in (1,) and not a[1]: return 'norun',i,o,a[2]
    if a[0]!=b[0]: return 'exit',i,o,f'{a[0]} {b[0]} {b[2]}'
    r=cmpm(a[1],b[1])
    if not r: return None
    a2=go(c,0); return ('random' if cmpm(a[1],a2[1]) else 'DIFF'),i,o,r
def jobf(t):
    i,f=t; p=f't/f_{i}_{f}'.replace(' ','')
    a=go([f't/{i}.miff',f'{f}:{p}_0'],0); b=go([f't/{i}.miff',f'{f}:{p}_1'],1)
    if a[0]!=b[0]: return 'write exit',i,f,f'{a[0]} {b[0]} {b[2]}'
    if not os.path.exists(p+'_0'): return 'norun',i,f,a[2]
    A,B_=open(p+'_0','rb').read(),open(p+'_1','rb').read() if os.path.exists(p+'_1') else b''
    out=[]
    rd=lambda q,dk: go([f'{f}:{q}',*B,'miff:-'] if f.upper() not in ('RGB','RGBA','GRAY','CMYK','BGR','BGRA','RGBO','BGRO','GRAYA','CMYKA','YCBCR','YCBCRA','UYVY','PAL','YUV','MONO','R','G','B','A','C','M','Y','K','O','BAYER','BAYERA','RGB565','MAP') else ['-size','45x37' if i in('rgb','pal','cmyk','bw') else '41x35' if i=='rgba' else '39x33','-depth','16' if 1 else '8',f'{f}:{q}',*B,'miff:-'],dk)
    x,y=rd(p+'_0',0),rd(p+'_0',1)
    if x[0]!=y[0]: out.append(('read exit',i,f,f'{x[0]} {y[0]} {y[2]}'))
    elif x[1] and (r:=cmpm(x[1],y[1])): out.append(('READ',i,f,r))
    if A!=B_:
        z=rd(p+'_1',0); r=cmpm(x[1],z[1]) if x[1] and z[1] else 'unreadable'
        if r: out.append(('WRITE',i,f,r))
    return out
R=collections.defaultdict(list)
with ThreadPoolExecutor(4) as ex:
    for r in list(ex.map(job,L)):
        if r: R[r[0],r[2]].append((r[1],r[3]))
    for l in ex.map(jobf,[(i,f) for i in IN for f in FM]):
        for r in ([l] if isinstance(l,tuple) else l or []): R[r[0],'format '+r[2]].append((r[1],r[3]))
print('CASE',len(L),'operations,',len(FM)*len(IN),'format cases')
nr=[k[1]+' ('+v[0][1][:60]+')' for k,v in R.items() if k[0]=='norun' and len(v)>=5]; print('CASE never ran',len(nr)); [print('INFO',x) for x in nr]
print('CASE random:',[k[1] for k in R if k[0]=='random'])
for k,v in sorted(R.items()):
    if k[0] not in ('norun','random'): print('CASE',k[0],'|',k[1],'|',', '.join(a+' '+b[:60] for a,b in v[:4]))
