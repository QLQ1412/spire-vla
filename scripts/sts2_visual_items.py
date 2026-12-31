"""Explicit visual assistance, only for one demonstration seed. No game state access."""
from sts2_hp_pixels import health
import numpy as np
from PIL import Image
from sts2_visual_examples import DATA

def image(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB').resize((320,180)),dtype=np.float32)


def camp_buttons(x):
    bed=x[45:68,114:149]
    forge=x[45:68,171:206]
    green=(bed[:,:,1]>1.15*bed[:,:,0]) & (bed[:,:,1]>1.25*bed[:,:,2])
    return green.mean()>.25 and (forge[:,:,0]>1.5*forge[:,:,1]).mean()>.30


class Items:
    def __init__(self):
        directory=DATA/'teacher-639333701136443469'
        self.camp_hp=None
        self.bank=[]
        for group in [('1797773664667946800','1797773668691108300','1797773676025284800'),
                      ('1797774131165408300','1797774135196873900'),
                      ('1797774589158035100','1797774593340366600')]:
            points=[]
            for key in group:
                last=(directory/(key+'.csv')).read_text().splitlines()[-1].split(',')
                assert last[1]=='up'
                points.append([float(last[2])/1920,float(last[3])/1080])
            self.bank.append((image(directory/(group[0]+'.png')),points))
        self.pending=[]
        self.used=set()

    def point(self,path):
        x=image(path)
        self.in_camp=camp_buttons(x)
        self.camp_hp=health(path) if self.in_camp else None
        if self.in_camp:
            self.pending=[]
            if self.camp_hp and self.camp_hp[0]<=.60*self.camp_hp[1]:
                return [787/1920,336/1080],'rest'
            return None,None
        if self.pending:
            ref,points,before=self.pending
            self.pending=[]
            # Never issue a follow-up on an unchanged popup region.
            changed=abs(x[18:55,68:122]-before[18:55,68:122]).mean()
            if changed>8 and abs(x[25:120,180:295]-ref[25:120,180:295]).mean()<14:
                if len(points)>1:self.pending=(ref,points[1:],x)
                return points[0],'potion_followup'
        for i,(ref,points) in enumerate(self.bank):
            if i in self.used:continue
            u=round(points[0][0]*320)
            delta=abs(x-ref)
            if delta[2:11,u-4:u+4].mean()>17:continue
            if delta[25:123,181:296].mean()>9:continue
            if delta[25:116,36:159].mean()>9:continue
            if i==0:
                # Fire potion targets the enemy independently of the drawn cards.
                # Require the matching encounter, health bars and active energy orb.
                if delta[59:132,189:288].mean()>5:continue
                if delta[116:130,189:240].mean()>8:continue
                if delta[140:157,18:37].mean()>8:continue
            elif delta[143:177,72:248].mean()>15:continue
            self.used.add(i)
            self.pending=(ref,points[1:],x)
            return points[0],'potion'
        return None,None
