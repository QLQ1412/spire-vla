"""Render a standalone local status page. No server, external assets or game access."""
from datetime import datetime
from html import escape
import sys,time
from sts2_online_env import OUT,read,atomic

STAGES={'new':'新对局','resume':'正在恢复','restore':'恢复节点','play':'主线游玩','grpo':'分支探索',
        'update':'更新策略','verify':'实战对照','verify_restore':'恢复对照','paused':'已暂停',
        'committed':'已存档','error':'已中断','boss_retest':'首领战复测'}
RESULT={'map_return':'返回地图','act1_complete':'第一幕完成','death':'死亡','limit':'步数上限','stuck':'无进展',
        'invalid':'无有效动作','better':'更优','worse':'更差','equal':'持平','both_failed':'均失败'}

def safe(v):
    return escape(str(v if v is not None else '—'))

def render(s,timing,report,probe):
    hist=s.get('history',[])
    trial=s.get('trials',[])
    last=s.get('last_verify') or {}
    def card(label,value,desc):
        return f'<section><small>{safe(label)}</small><strong>{safe(value)}</strong><span>{safe(desc)}</span></section>'
    def bar(label,value,maximum,tail):
        w=max(0,min(100,100*value/max(1,maximum)))
        return f'<p>{safe(label)}<b>{safe(tail)}</b></p><div class="track"><i style="width:{w:.1f}%"></i></div>'
    def hp(result):
        return f"{result['hp_in']} → {result['hp_out']}"
    rows=''
    for x in reversed(hist):
        tag=x['event']
        if tag=='play':cells=['主线',x['floor'],RESULT.get(x['reason'],x['reason']),hp(x),str(x['steps'])+' 步']
        elif tag=='group':
            count=sum(o in ('map_return','act1_complete') for o in x['outcomes'])
            cells=['探索',x['floor'],f"{count}/{len(x['outcomes'])} 完成",x.get('skipped') or '已更新',f"{x.get('samples',0)} 个动作"]
        elif tag=='verify':
            cells=['对照',x['floor'],'已接纳' if x['adopted'] else '未接纳',hp(x['after']),x['variant']]
            if (x.get('proposal') or {}).get('source')=='risk_probe':
                cells[0]={'visual_effect':'出牌效果','state_credit':'同局面偏好','consensus':'分支投票',
                          'local_return':'历史收益','attack':'攻击尝试'}.get(x['proposal'].get('matcher'),'风险换牌')
                cells[-1]=('未换牌' if not x.get('switches') else '无法配对' if not x.get('matched_state')
                           else f"对照剩 {x['baseline']['hp_out']} HP，候选剩 {x['after']['hp_out']} HP")
        else:continue
        rows+='<tr>'+''.join(f'<td>{safe(v)}</td>' for v in [x.get('seed'),*cells])+'</tr>'
    if timing.get('session')!=s.get('session'):timing={}
    summary=timing.get('summary',{})
    delays=''
    for key,label in [('fast_drag','快速拖牌'),('drag','普通拖牌'),('click','点击'),('end_turn','结束回合'),('boost_turn','加速结算')]:
        r=summary.get(key)
        if r and r.get('median_ms') is not None:
            delays+=bar(label+' · '+str(r['total'])+' 次',r['median_ms'],12000,f"{r['median_ms']/1000:.2f} 秒")
    rejected=sum(v['rejected'] for v in summary.values())
    mismatch=sum(v['mismatch'] for v in summary.values())
    inference=''
    for key,label in [('student','轻量策略'),('qwen','Qwen 视觉策略')]:
        data=s.get('inference_ms',{}).get(key,{})
        if data.get('n'):
            inference+=bar(label+' · '+str(data['n'])+' 次',data['p50'],250,
                           f"{data['p50']:.1f} ms　P90 {data['p90']:.1f} ms")
    channel=s.get('frame_channel') or {}
    if channel:
        inference+='<p><span>'+safe(f"共享 {channel['shared']} 帧　像素抽检 {channel['checked']} 次　不一致 {channel['mismatch']} 次")+'</span></p>'
    deployment=s.get('deployment') or {}
    transfer=''
    if deployment:
        transfer+='<p>主线实际换牌<b>'+safe(deployment['switches'])+' 次</b></p>'
        transfer+='<span>'+safe(f"已跟踪 {deployment['nodes']} 个节点，{deployment['frames']} 个决策")+'</span>'
    credit=report.get('state_credit')
    if credit:
        transfer+='<p>同局面偏好<b>'+safe(credit['pairs'])+' 对</b></p>'
        transfer+='<span>'+safe(f"覆盖 {credit['states']} 个局面，排序头在离线回放中更改 {credit['changed_drags']} 次拖拽")+'</span>'
    wins=sum(t['result']['reason']=='act1_complete' for t in probe.get('trials',[]))
    latest=s.get('branch')
    progress=f"第 {latest} / {s.get('group')} 条分支" if latest else f"已执行 {s.get('actions',0)} 个动作"
    stamp=datetime.fromtimestamp(s['time']).strftime('%m-%d %H:%M:%S')
    status=STAGES.get(s['phase'],s['phase'])
    if s.get('source')=='risk_probe':status+=' · 风险换牌'
    stats=report.get('risk_interventions',{})
    risk=''
    if stats:
        risk='<section><h2>风险换牌实测</h2><p>'+safe(
            f"尝试 {stats['attempts']} 次，触发 {stats['changed']} 次，状态匹配 {stats['matched']} 次，"
            f"结果更优 {stats['better']} 次，重复验证后采纳 {stats['adopted']} 次")+'</p></section>'
    note=''
    if s.get('error'):note='<pre>'+safe(s['error'])+'</pre>'
    detail=''.join(bar(f"分支 {n} · "+RESULT.get(t['reason'],t['reason']),t['hp_out'],t['hp_in'],hp(t))
                   for n,t in enumerate(trial,1))
    if not detail:
        detail='<p>最近对照<b>'+('已接纳' if last.get('adopted') else '未接纳' if last else '—')+'</b></p>'
        for label,k in [('对照','baseline'),('候选','after')]:
            if last.get(k):
                t=last[k]
                detail+=bar(label+' · '+RESULT.get(t['reason'],t['reason']),t['hp_out'],t['hp_in'],hp(t))
    return f"""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<meta http-equiv="refresh" content="12"><title>第一幕 · 训练看板</title>
<style>
*{{box-sizing:border-box}}body{{margin:0 auto;padding:4vw;max-width:1220px;font:15px/1.6 "Microsoft YaHei UI",sans-serif;background:#0b111a;color:#eff5fb;font-variant-numeric:tabular-nums}}
header,footer,p{{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap}}
header{{border-bottom:1px solid #344454;padding-bottom:18px}}h1{{font-size:26px;margin:0}}h2{{font-size:16px;margin:0 0 18px}}
a,b,#stage{{color:#62e8c5}}a{{text-decoration:none;padding:8px 16px;border:1px solid #37635f;border-radius:8px}}a:hover{{background:#183935}}
small,span,th,footer{{font-size:13px;color:#a7bacb}}strong{{display:block;font:600 34px/1.55 'Segoe UI',sans-serif}}
main,article{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:18px 0}}article{{grid-template-columns:1fr 1fr}}
section{{border-radius:14px;background:#131f2e;padding:20px;overflow:auto}}
.track{{height:6px;border-radius:6px;background:#2c3d50}}i{{display:block;background:#62e8c5;height:100%;border-radius:6px}}p{{margin:14px 0 6px}}
table{{width:100%;text-align:left;border-collapse:collapse;white-space:nowrap}}td,th{{padding:10px;border-bottom:1px solid #253647}}td:first-child{{font-family:Consolas,monospace;color:#ffcd73}}
footer{{margin-top:18px}}pre{{white-space:pre-wrap;color:#ff988d}}@media(max-width:800px){{main{{grid-template-columns:1fr 1fr}}article{{grid-template-columns:1fr}}strong{{font-size:26px}}}}
</style><body><header><h1>杀戮尖塔 2　<span>第一幕　/　在线训练</span></h1>
<a href="../../sts2-film/boss-04446C2577D-73f01a-4x.mp4" target="_blank" rel="noopener">▶　首领战通关录像　4×</a></header>
<p><b id="stage">{safe(status)}　·　{safe(s.get('seed'))}</b><span>{stamp}　每 12 秒刷新</span></p>{note}
<main>{card('楼层 / 当前生命',safe(s.get('floor'))+' / '+safe(s.get('hp')),progress)}
{card('主线节点',s['nodes'],f"训练器记账通关 {s['completed']} 次")}
{card('GRPO 更新 / 完成组数',str(s['updates'])+' / '+str(s['groups']),f"已接纳视觉经验 {s.get('verified_pairs',0)} 条")}
{card('独立通关复测',wins,'探索分支已通关 '+str(report.get('exploration_act1_completions',0))+' 次')}</main>
<article><section><h2>插件耗时中位数</h2>{delays or '等待回执'}<p><span>过期动作 {rejected}　序号错误 {mismatch}</span></p></section>
<section><h2>{'当前分支 · 生命变化' if trial else '最近实战对照'}</h2>{detail}</section></article>
<article><section><h2>推理耗时中位数</h2>{inference or '等待模型决策'}</section>
<section><h2>经验迁移</h2>{transfer or '等待主线记录'}</section></article>
{risk}<section><h2>最近节点与训练记录</h2><table><thead><tr><th>种子</th><th>阶段</th><th>楼层</th><th>结果</th><th>生命 / 更新</th><th>详情</th></tr></thead><tbody>{rows}</tbody></table></section>
<footer>主线、探索与独立复测分开统计。<a href="../../../docs/VISUAL-EFFECTS.md" target="_blank" rel="noopener">方法与评估 ↗</a></footer>
<script>if(Date.now()/1000-{float(s['time'])}>240)document.getElementById('stage').textContent+='　·　超过 4 分钟未更新'</script></body></html>"""

def refresh(s):
    def optional(name):
        p=OUT/name
        return read(p) if p.exists() else {}
    page=render(s,optional('protocol-audit.json'),optional('learning-report.json'),optional('boss-retest-done.json'))
    atomic(OUT/'dashboard.html',page)

if __name__=='__main__':
    token=read(OUT/'live.json')['session']
    while True:
        s=read(OUT/'live.json')
        if s['session']!=token:break
        refresh(s)
        if '--follow' not in sys.argv or s['phase'] in ('paused','error') or time.time()-s['time']>240:break
        time.sleep(6)
