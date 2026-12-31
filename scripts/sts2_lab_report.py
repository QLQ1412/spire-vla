"""Render the decision memo from the recorded measurements and remaining trial receipts."""
import argparse,json,os,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]/'outputs'
LAB=ROOT/'sts2-unified/small-lab'
def get(p):
    return json.loads(p.read_bytes())

def render():
    bench=get(LAB/'switch-bench.json')
    sw=get(LAB/'switch.json')
    assert bench['sha']==sw['sha']
    key=str(get(LAB/'switch.policy.json')['threshold'])
    res=sw['test'][key]
    rows=[]
    for title,k in [('Qwen 原版','qwen'),('条件调用','eager'),('条件调用与 CUDA Graph','optimized')]:
        s=bench[k]
        rows.append(f"| {title} | {s['hit']}/{s['n']} | {s['mean']:.1f} | {s['p50']:.1f} | {s['p90']:.1f} |")
    games=[]
    for group in ('lab-v1','hybrid-v1','retry-v1'):
        j=get(ROOT/'sts2-selfplay'/group/'journal.json')
        for g in j['games']:
            result={'gameover':'战败','unchanged':'无进展','rejected':'保护拒绝','act1_complete':'通过第一幕'}.get(g['outcome'],g['outcome'])
            games.append(f"| {g['model']} | {g['seed']} | {g['floor']} | {g['actions']} | {result} |")
    trials=len(j['games'])
    phase='已结束' if j['phase']=='done' else '未完成'
    online=ROOT/'sts2-selfplay/online-grpo/live.json'
    if online.exists() and trials<len(j['plan']):
        phase='已在对局边界暂停，现已转入[在线 GRPO](../../sts2-selfplay/online-grpo/README.md)'
    if j.get('error'):phase='出现错误，见对局日志'
    m=get(ROOT/'sts2-selfplay/continuous-v1/journal.json')
    wins=sum(t['won'] for t in m['totals'].values())
    doc=f"""# 第一幕模型选择与实测结果

## 决定

下一版使用 Qwen3.5-2B 冻结视觉骨干、蒸馏小模型、五候选动作排序和 Flow Matching。小模型先出提案，只对分数差达到 {key} 的高置信向上拖拽走快速分支。其他画面和疑似循环交给 Qwen 混合策略。两条路径都只使用截图及模型内部短期记忆。已接入游戏预测入口，保留主线权重，等待独立实战验证后再晋级。

| 同一批验证截图 | 双端命中 | 平均毫秒 | 中位毫秒 | P90 毫秒 |
|---|---:|---:|---:|---:|
{chr(10).join(rows)}

预热后逐张读取 514 张 PNG，计入文件解码、视觉编码、轨迹生成与鼠标事件解码。未计游戏动画、动作执行和轮询等待。快速分支处理 {bench['optimized']['fast']} 张。优化包括 CUDA Graph 和避免 RGB 重复转换。优化前后同一条件策略的完整鼠标事件有 {bench['changed_events']} 条变化。平均比原版节省 {(1-bench['optimized']['mean']/bench['qwen']['mean'])*100:.1f}%，P90 略慢。低延迟配置单独将轮询间隔从 90 改为 15 毫秒，此项未计入上表。

历史测试中，按下和松开都在示范 64 像素内的比例，原版为 1,205/1,736，校准混合版为 {res['baseline']}/1,736，条件调用为 {res['hit']}/1,736。与校准混合版相比挽回 {res['saved']} 次、损失 {res['lost']} 次。{res['foreign']} 条教师未示范向上拖拽的样本也走了快速路径。该项采用批量离线回放，不包含在线重试。历史集已多次用于研究，且 48 个地图分岔里 47 个存在与答案相符的色环。绝对分数不能解释为独立实战成功率。

## 后续训练

1. 保留原始数据和旧模型。按种子隔离实机无标记画面，隔离含提示的地图帧，优先补充选牌、确认、首领战和模型无进展片段。恢复动作和内部接口操作不进入鼠标示范。
2. 保留视觉与轨迹主干。用教师动作分布和中间视觉特征蒸馏小模型，再训练五候选排序器。更新时混入通用回放并限制新策略偏离原策略。单独强化瞄准和给 Qwen 追加等价动作评分，验证集均没有显示稳定收益。
3. 先按多个相同种子比较自然通关、卡局率和首领战表现。通关以终局 act1_complete 且抵达第 18 层为准。通过这一关之前，不用离线端点分替换后台主模型。后续如果开展 GRPO，优先以完整战斗节点为一次结果，单独报告实战收益。

## 已完成的实机对局

以下是前几版的实机数据。context 是初版混合策略，retry 加入校准和重复动作回退。表中尚无条件调用加速版的通关结论。此前的持续训练另有 {m['counter']} 局，累计通关 {wins} 局。最后一组独立对照完成 {trials}/{len(j['plan'])} 局，{phase}。

| 模型 | 种子 | 楼层 | 动作数 | 结果 |
|---|---|---:|---:|---|
{chr(10).join(games)}

[实验过程及开源参考](README.md) · [速度原始数据](switch-bench.json) · [离线命中](switch.json) · [条件策略配置](switch.policy.json) · [最后一组日志](../../sts2-selfplay/retry-v1/journal.json)

[原版与额外排序头对比](duel.json) · [地图泄漏检验](markers.json) · [逐动作语义评价](semantic.json)

在项目目录中用虚拟环境运行 `scripts/sts2_switch_bench.py` 可复测。游戏推理入口为 `scripts/sts2_flow_pilot.py` 的 `night_loop` 模式，指定 `switch.policy.json` 才启用加速。策略需要同目录中的两份依赖权重，启动时会校验摘要。
"""
    tmp=LAB/'RESULT.md.tmp'
    tmp.write_text(doc,encoding='utf-8')
    os.replace(tmp,LAB/'RESULT.md')
    return online.exists() or j['phase']=='done' or bool(j.get('error'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--follow',action='store_true')
    args=p.parse_args()
    journal=ROOT/'sts2-selfplay/retry-v1/journal.json'
    last=None
    deadline=time.monotonic()+7200
    while time.monotonic()<deadline:
        try:
            mod=journal.stat().st_mtime_ns
            if mod!=last:
                if render() or not args.follow:break
                last=mod
        except (OSError,json.JSONDecodeError):
            if not args.follow:raise
        time.sleep(20)
