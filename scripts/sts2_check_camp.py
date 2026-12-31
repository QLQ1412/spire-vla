"""Offline checks only. State labels are used for scoring, never prediction."""
from collections import Counter
from sts2_visual_items import DATA,Items
from sts2_hp_pixels import health

def check():
    counts=Counter()
    rooms=set()
    items=Items()
    for p in sorted((DATA/'flow-pilot').glob('batch-*/*/*.state')):
        lines=p.read_text().splitlines()
        positive=any(s.startswith('NRestSiteButton:') for s in lines)
        if not positive and lines[0].split()[2]!='RestSiteRoom':continue
        path=p.with_suffix('.png')
        if not path.exists():continue
        point,src=items.point(path)
        counts['camp' if positive else 'other']+=1
        if positive:
            rooms.add((p.parent,lines[0].split()[1]))
            hp=health(path)
            if hp and hp[0]==int(lines[0].split()[3]):counts['correct_current']+=1
            if hp and hp[0]<=.60*hp[1]:counts['low']+=1
            if src=='rest':counts['rest']+=1
        if items.in_camp!=positive or (not positive and src=='rest'):
            print('Mismatch',p)
            counts['errors']+=1
    print(len(rooms),'rooms',dict(counts))
    assert counts['correct_current']==counts['camp']>0 and counts['low']==counts['rest'] and not counts['errors']
    for key in ['1797773664667946800','1797774131165408300','1797774589158035100']:
        path=DATA/'teacher-639333701136443469'/(key+'.png')
        assert items.point(path)[1]=='potion'
        assert items.point(path)==(None,None)
    print('Three unchanged popup checks passed')
    pilot=DATA/'flow-pilot/batch-639333881039194949/2A2799E7DB2'
    for i in [75,78,79,82,85,90]:
        assert (Items().point(pilot/f'{i:04}.png')[1]=='potion')==(i in (75,79))
    print('Six potion trigger checks passed')

if __name__=='__main__':check()
