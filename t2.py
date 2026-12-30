import SimpleITK as s,numpy as np,sys,subprocess
if len(sys.argv)>1:
    z,y,x,r=map(int,sys.argv[1:]); a=np.random.default_rng(1).integers(0,250,(z,y,x),dtype=np.uint8); f=lambda i:s.GetArrayFromImage(s.AdaptiveHistogramEqualization(i,[r]*3)); o=f(s.GetImageFromArray(a)); q=f(s.GetImageFromArray(np.ascontiguousarray(a.transpose(1,0,2)))).transpose(1,0,2); print((abs(o.astype(int)-q)>1).sum(),'of',o.size,'differ if y and z are swapped'); sys.exit()
print('CASE',s.Version().VersionString())
for sh in ((50,2,50),(20,2,20),(100,2,100),(50,1,50),(50,50,1),(1,50,50),(50,50,2),(50,50,50)):
    for r in (2,5):
        try: p=subprocess.run([sys.executable,__file__,*map(str,sh),str(r)],capture_output=True,text=True,timeout=60); e=p.returncode; o=p.stdout.strip()
        except subprocess.TimeoutExpired: e='timeout after 60 s'; o=''
        print('CASE x,y,z',sh[::-1],'radius',r,'exit',e,o)
