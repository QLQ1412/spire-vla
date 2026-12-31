"""Render the isolated in-game frame stream, mouse receipts and telemetry. No desktop capture."""
import argparse,csv,json,subprocess,os,math,bisect,time
from collections import defaultdict
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/sts2-film'
OUT.mkdir(exist_ok=True)
FONTS=Path('C:/Windows/Fonts')
FF=next((ROOT/'.runtime/sts2-video/imageio_ffmpeg/binaries').glob('ffmpeg*.exe'))
BG='#0B111A'
CARD='#121E2D'
WHITE='#ECF3F9'
MUTE='#98ABB9'
MINT='#62E8C5'
GOLD='#FFCD73'
CORAL='#FF8374'
LINE='#273749'
fonts={}
def font(n,style='cn'):
    if (n,style) not in fonts:
        path={'cn':'msyh.ttc','bold':'msyhbd.ttc','num':'bahnschrift.ttf','mono':'consolab.ttf'}[style]
        fonts[n,style]=ImageFont.truetype(str(FONTS/path),n)
    return fonts[n,style]


def timer(t):
    t=max(0,int(t))
    return f'{t//60:02}:{t%60:02}'


class Film:
    def __init__(self,d,speed):
        self.d=d
        self.speed=speed
        src=list(csv.reader((d/'video/frames.csv').read_text().splitlines()))
        self.frames=[(int(n),int(t),int(f),int(hp),float(x),float(y)) for n,t,f,hp,x,y in src if n and y]
        self.times=[row[1] for row in self.frames]
        self.length=(self.times[-1]-self.times[0])/1e6
        self.events=[]
        report=d/'film-result.json'
        self.report=json.loads(report.read_bytes()) if report.exists() else {}
        receipts=d/self.report.get('receipts','receipts')
        self.online=receipts.is_dir()
        if self.online:
            for path in sorted(receipts.glob('*.csv')):
                state=json.loads(path.with_suffix('.env').read_bytes())
                sig=state['signature'].split('|')
                turn=int(sig[0].split()[5])
                panel='地图' if state['map'] else ''
                if any(k.startswith(('reward:','NProceed')) for k in sig[1:]):panel='奖励'
                elif any(k.startswith('card:') for k in sig[1:]) and not any(k.startswith(('hand:','enemy:')) for k in sig[1:]):
                    panel='选牌'
                ev=list(csv.reader(path.read_text().splitlines()))
                down,up=[row for row in ev if row[1] in ('down','up')]
                dist=math.dist(list(map(float,down[2:4])),list(map(float,up[2:4])))
                self.events.append((int(ev[0][0]),int(down[0]),int(up[0]),'拖拽' if dist>80 else '点击',
                                    round((int(up[0])-int(down[0]))/1000),turn,state['floor'],panel,'游戏截图',state['room']))
        for path in sorted(d.glob('[0-9]*.csv')):
            if not path.with_suffix('.ack').exists():continue
            a=json.loads(path.with_suffix('.json').read_bytes())
            lines=path.with_suffix('.state').read_text().splitlines()
            state=lines[0].split()
            panel=''
            if any(s.startswith('map:') for s in lines):panel='地图'
            elif any(s.startswith(('reward:','NCardRewardAlternativeButton:')) for s in lines):panel='奖励'
            elif state[2]=='CombatRoom' and not any(s.startswith('enemy:') for s in lines):panel='结算'
            ev=list(csv.reader(path.read_text().splitlines()))
            edges=[r for r in ev if r[1] in ('down','up')]
            if len(edges)!=2:continue
            dist=math.hypot(float(edges[0][2])-float(edges[1][2]),float(edges[0][3])-float(edges[1][3]))
            aid=a.get('retrieval',{})
            source={'rest':'营火辅助','potion':'药水辅助','potion_followup':'药水辅助'}.get(aid.get('assistance'),
                    '地图检索' if aid.get('map') else '示范检索' if aid else '游戏截图')
            self.events.append((int(ev[0][0]),int(edges[0][0]),int(edges[1][0]),'拖拽' if dist>80 else '点击',
                                round(a['latency_ms']),int(state[5]),int(state[1]),panel,source,state[2]))
        self.starts=[r[0] for r in self.events]
        self.room={int(f):r for f,r in (p.read_text().splitlines()[0].split()[1:3] for p in sorted(d.glob('*.state')) if p.stem.isdigit())}
        self.base=Image.new('RGB',(1600,900),BG)
        dr=ImageDraw.Draw(self.base)
        def text(x,y,s,n,c=WHITE,k='cn'):dr.text((x,y),s,font=font(n,k),fill=c,anchor='lm')
        dr.rounded_rectangle((26,23,32,63),3,fill=MINT)
        text(50,41,'杀戮尖塔 2',31,WHITE,'bold')
        text(232,43,'/   第一幕',21,MUTE)
        text(390,43,'QWEN 3.5   ·   VISION TO ACTION',20,MINT,'num')
        settings={} if self.online else json.loads((d.parent/'settings.json').read_bytes())
        if self.online:text(767,43,'首领战复测  /  无教师辅助',18,GOLD)
        if settings.get('training_seed'):
            tag={'night_memory':'训练种子  /  地图视觉检索','night_blend':'训练种子  /  示范视觉检索','night_items':'训练种子  /  检索与操作辅助'}.get(settings['model'],'训练种子')
            if settings['model'] in ('night_pure','night_reward','night_aligned','night_loop'):
                assert all(ev[8]=='游戏截图' for ev in self.events)
                tag='训练种子  /  无辅助'
            text(767,43,tag,18,GOLD)
        text(1080,43,'SEED   '+(self.report.get('seed','…') if self.online else d.name),20,MUTE,'mono')
        text(1392,43,'REPLAY',18,GOLD,'num')
        text(1495,43,f'{speed:g}×',24,WHITE,'num')
        dr.rectangle((23,87,1304,808),outline=LINE)
        for y,h in [(88,157),(259,154),(427,222),(663,145)]:
            dr.rounded_rectangle((1324,y,1576,y+h),14,fill=CARD)
        text(1345,117,'楼层',18,MUTE)
        text(1345,289,'当前生命',18,MUTE)
        text(1345,458,'鼠标动作',18,MUTE)
        text(1345,569,'按住时长' if self.online else '推理耗时',17,MUTE)
        text(1345,616,'动作计数',17,MUTE)
        text(1345,694,'决策依据',17,MUTE)
        text(1345,775,'FLOW MATCHING',19,MINT,'num')
        text(24,853,'ACT  01',21,MINT,'num')
        text(1330,853,'实录用时',16,MUTE)
        self.prev=None
    def render(self,i):
        n,t,f,hp,x,y=self.frames[i]
        im=self.base.copy()
        with Image.open(self.d/'video'/f'{n:06d}.jpg') as view:im.paste(view,(24,88))
        dr=ImageDraw.Draw(im)
        def text(x,y,s,n,c=WHITE,k='cn',a='lm'):dr.text((x,y),s,font=font(n,k),fill=c,anchor=a)
        j=bisect.bisect_right(self.starts,t)-1
        ev=self.events[j] if j>=0 else None
        hold=bool(ev and ev[1]<=t<=ev[2])
        live=bool(ev and ev[0]<=t<=ev[2]+300000)
        text(1344,169,f'{f:02}',52,WHITE,'num')
        text(1417,176,'/ 17' if self.online else '/ 18',21,MUTE,'num')
        room={'CombatRoom':'战斗','MapRoom':'地图','EventRoom':'事件','TreasureRoom':'宝箱','RestSiteRoom':'营火','MerchantRoom':'商店'}.get(ev[9] if ev and ev[6]==f else self.room.get(f),'探索')
        if ev and ev[6]==f and ev[7]:room=ev[7]
        text(1345,729,ev[8] if ev else '游戏截图',19,GOLD if ev and ev[8]!='游戏截图' else WHITE,'bold')
        if (not self.online and f>=18) or (self.report.get('terminal',{}).get('complete') and t>=self.times[-1]-900000):
            room='第一幕完成'
        text(1345,218,room,18,MINT,'bold')
        if ev and ev[5] and ev[6]==f and room=='战斗':text(1553,218,f'回合 {ev[5]}',16,MUTE,'cn','rm')
        text(1345,338,str(hp),45,CORAL if hp<=20 else WHITE,'num')
        lo=max(0,i-480)
        if i>lo:
            line=[(1346+205*(k-lo)/(i-lo),391-min(100,self.frames[k][3])*.24) for k in range(lo,i+1,4)]
            if len(line)>1:dr.line(line,fill=CORAL,width=3)
        text(1345,510,ev[3] if live else '观察',29,GOLD if hold else WHITE,'bold')
        text(1553,510,'LMB' if hold else '●',16,GOLD if hold else MINT,'num' if hold else 'cn','rm')
        text(1553,569,f'{ev[4]} ms' if ev else '—',21,WHITE,'num','rm')
        text(1553,616,f'{j+1:03}',21,WHITE,'num','rm')
        for k in range(17 if self.online else 18):
            xx=145+k*64
            dr.rounded_rectangle((xx,850,xx+54,856),3,fill=MINT if k<f else LINE)
        text(1575,853,timer((t-self.times[0])/1e6),25,WHITE,'mono','rm')
        if live:
            def pt(v):return 24+v[4]*2/3,88+v[5]*2/3
            trail=[pt(v) for v in self.frames[max(i-5,0):i+1] if ev[0]<=v[1]]
            if len(trail)>1:dr.line(trail,fill=GOLD if hold else MINT,width=3)
            u,v=pt(self.frames[i])
            for r,c,w in [(13,BG,3),(11,GOLD if hold else MINT,3),(3,WHITE,3)]:
                dr.ellipse((u-r,v-r,u+r,v+r),outline=c,width=w)
        return im


def export(f,tag):
    if f.online:
        end=f.report['terminal']
        if not (f.report['result']['reason']=='act1_complete' and end['actIndex']==1 and end['hp']>0
                and end['complete'] and not end['dead'] and len(f.events)==f.report['result']['steps']
                and f.frames[-1][3]==end['hp'] and f.times[-1]>f.events[-1][2]):
            raise ValueError('Unverified boss recording')
    elif (f.d/'ended').read_text().strip()!='act1_complete' or max(v[2] for v in f.frames)<18:
        raise ValueError('No first-act completion')
    dest=OUT/(tag+'.mp4')
    tmp=dest.with_suffix('.tmp.mp4')
    fps=24 if f.speed>=3 else 8
    args=[str(FF),'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1600x900','-r',str(fps),
          '-i','-','-an','-c:v','libx264','-preset','veryfast','-threads','5','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
    proc=subprocess.Popen(args,stdin=subprocess.PIPE,creationflags=subprocess.CREATE_NO_WINDOW)
    last=-1
    try:
        for k in range(math.ceil(f.length/f.speed*fps)+2*fps):
            t=f.times[0]+1e6*k*f.speed/fps
            idx=min(len(f.frames)-1,max(0,bisect.bisect_right(f.times,t)-1))
            if idx!=last:frame=f.render(idx).tobytes();last=idx
            proc.stdin.write(frame)
            if k%500==0:print(k,idx,len(f.frames),flush=True)
    finally:
        proc.stdin.close()
        proc.wait()
    if proc.returncode:raise RuntimeError('Encoding failed')
    subprocess.run([str(FF),'-v','error','-xerror','-i',str(tmp),'-f','null','-'],check=True,creationflags=subprocess.CREATE_NO_WINDOW)
    os.replace(tmp,dest)
    with dest.with_suffix('.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        rows=csv.writer(fp)
        rows.writerow(['动作','视频秒','实录秒','楼层','回合','鼠标','按住毫秒' if f.online else '推理毫秒','决策依据'])
        for j,ev in enumerate(f.events,1):
            t=(ev[0]-f.times[0])/1e6
            rows.writerow([j,round(t/f.speed,3),round(t,3),ev[6],ev[5],ev[3],ev[4],ev[8]])
    print(dest,dest.stat().st_size)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('directory',type=Path)
    p.add_argument('--speed',type=float,choices=[1,4],default=4)
    p.add_argument('--tag')
    p.add_argument('--preview',type=int)
    a=p.parse_args()
    f=Film(a.directory,a.speed)
    if a.preview is not None:f.render(a.preview).save(OUT/'preview.jpg',quality=94)
    else:export(f,a.tag or f'act1-{a.directory.name}-{a.speed:g}x')
