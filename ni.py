# which file does ITK 6.0rc1 really read when several NIfTI files share a base name?
import itk,numpy as np,itertools,os,shutil,tempfile,gzip
def wr(v,f): itk.imwrite(itk.image_from_array(np.full((4,5,6),v,np.int16)),f)
N=['A.nii','A.nii.gz','A.hdr','A.img.gz','A.hdr.gz']
val={}
for a,b in itertools.permutations(['A.nii','A.nii.gz','A.hdr','A.img.gz','A.NII','A.ia','A.nia'],2):
    d=tempfile.mkdtemp(); 
    try: wr(11,f'{d}/{a}')
    except Exception as e: print('ITK cannot write',a,str(e)[-80:].replace('\n',' ')); continue
    before=set(os.listdir(d))
    try: wr(22,f'{d}/{b}')
    except Exception as e: continue
    for f,e in ((a,11),(b,22)):
        try: x=np.unique(itk.array_from_image(itk.imread(f'{d}/{f}'))).tolist()
        except Exception as ex: x=str(ex).strip().splitlines()[-1][:80]
        print('CASE',a,'+',b,': read',f,'->','ok' if x==[e] else f'WRONG {x}, expected {e}',sorted(os.listdir(d)))
