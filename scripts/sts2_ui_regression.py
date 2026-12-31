"""Read-only regression checks on locally collected teacher traces."""
import json
from sts2_decision import DATA
from sts2_execution import resolve
from sts2_navigation import Navigation
from sts2_mouse_audit import validate

def final_decision(d):
    lines=(d/'state').read_text().splitlines()
    frame=json.loads(max(d.glob('*.decision')).read_bytes())
    return lines,resolve(frame,lines)

def main():
    runs={ (d/'started').read_text().strip(): d for d in sorted(DATA.glob('teacher-6*'),reverse=True)
           if (d/'started').exists() and (d/'ended').exists() }
    lines,cmd=final_decision(runs['87346788654'])
    assert cmd.startswith('NRestSiteButton:')
    n=Navigation()
    assert n.choose(lines,cmd,1)==cmd
    n.record(cmd)
    assert n.choose(lines,None,4)==cmd
    assert n.choose(lines+['card:BASH 600 410'],None,4)=='card:BASH'
    n.record('card:BASH')
    assert n.choose(lines+['NConfirmButton:Confirm 1 2'],None,5)=='NConfirmButton:Confirm'
    assert final_decision(runs['18EE184D0EF'])[1].startswith('NTreasureRoomRelicHolder:')
    lines,cmd=final_decision(runs['759CE18DB3D'])
    n.arm_potion(lines,cmd)
    assert n.choose(lines,cmd,3)==cmd
    assert n.choose(lines+['NPotionPopupButton:UseButton 595 192'],None,1)=='NPotionPopupButton:UseButton'
    d=DATA/'teacher-639331932037310789'
    assert final_decision(d)[1]=='card:DISCOVERY'
    skip=DATA/'teacher-639331957027266867'
    assert final_decision(skip)[1]=='NCardRewardAlternativeButton:CardRewardAlternativeButton'
    p=next(p for p in d.glob('*.decision') if p.with_suffix('.discard-requested').exists()
           and 'FIRE_POTION' in (p.parent/'1797596804286300000.state').read_text()
           and p.stem<'1797596804286300000')
    popup=(d/'1797596804286300000.state').read_text().splitlines()
    battle=(d/'1797596804286300000.after').read_text().splitlines()
    policy=resolve(json.loads(p.read_bytes()),battle)
    holder,target=policy.split()
    n.arm_potion(battle,policy)
    assert n.choose(battle,holder,1)==holder
    assert n.choose(popup,None,1)=='NPotionPopupButton:UseButton'
    assert n.choose(battle,None,1)==target
    assert n.choose(battle,None,1) is None
    try:validate(d/'1797596804286300000.ack',None,extended=True)
    except ValueError as exc:assert str(exc)=='navigation helper'
    else:raise AssertionError('helper admitted')
    print('Rest, relic, potion, targeting, card overlay and helper checks passed')

if __name__=='__main__':main()
