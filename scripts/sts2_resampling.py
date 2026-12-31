"""Check action stability under 16:9 resampling, no game interaction."""
from io import BytesIO
import json
import numpy as np
from PIL import Image
from sts2_mouse_infer import predictor,decode
from sts2_ground_cache import BASE,DATA,rows_for,atomic


def edges(a):
    result=decode(a,[0,0,1920,1080])
    if 'rejected' in result:return None
    return np.array([[s['x'],s['y']] for s in result['events'] if s['kind']!='move'])


def main():
    predict=predictor('focus',42)
    rows=rows_for('val')
    results=[]
    for i in np.random.default_rng(42).choice(len(rows),size=64,replace=False):
        row=rows[i]
        p=DATA/row['image']
        base=edges(predict(p))
        ref=edges(row['action'])
        if ref is None:raise ValueError('Invalid label')
        drag=bool(np.linalg.norm(ref[0]-ref[1])>200)
        with Image.open(p) as im:
            for w,h in [(1920,1080),(1280,720),(2560,1440)]:
                if (w,h)==im.size:xy=base
                else:
                    buf=BytesIO()
                    im.resize((w,h),Image.Resampling.LANCZOS).save(buf,format='BMP')
                    buf.seek(0)
                    xy=edges(predict(buf))
                def error(t):
                    if xy is None or t is None:return None
                    return round(float(np.linalg.norm(xy-t,axis=1).max()),3)
                results.append(dict(image=row['image'],drag=drag,width=w,vs_base=error(base),vs_teacher=error(ref)))
    summary=[]
    for w in [1920,1280,2560]:
        group=[r for r in results if r['width']==w]
        hit=lambda k:sum(r[k]!=None and r[k]<=64 for r in group)
        summary.append(dict(width=w,n=len(group),consistent=hit('vs_base'),accurate=hit('vs_teacher'),
                            rejected=sum(r['vs_teacher']==None for r in group)))
    atomic(BASE/'focus'/'resampling.json',json.dumps(dict(summary=summary,results=results),indent=2))
    print(summary)


if __name__=='__main__':main()
