"""Unattended driver for the validated 1f2c436af4af3eda route."""
import time
from sts2_whole import send, state, session, source, fight, root
from sts2_whole_export import export


def click(name):
    for _ in range(50):
        keys=[s.split()[0] for s in state()]
        if any(k.startswith("NFtueConfirmButton") for k in keys):
            send("NFtueConfirmButton")
            continue
        if any(name in k for k in keys):
            time.sleep(.75)
            send(name)
            return
        time.sleep(.35)
    raise RuntimeError((name,state()[:8]))


def route():
    if source!="1f2c436af4af3eda" or list(session.glob("*.cmd")):
        raise RuntimeError("expected a fresh matching session")
    click("SILVER_CRUCIBLE")
    click("event:PROCEED")
    click("map:2,1")
    time.sleep(4)
    fight(2)
    for item in ["GoldReward","PotionReward","reward:CardReward","card:RAGE","NProceedButton",
                 "map:3,2","FIRST_CHEST","event:PROCEED","map:4,3","NMerchantButton"]:
        click(item)
    time.sleep(1)
    click("NClickableControl:Hitbox_4")
    if state()[0].split()[4]!="94":
        raise RuntimeError("shop mismatch")
    click("NBackButton")
    click("NProceedButton")
    for floor,coord,reward in [(5,"3,4","CRUELTY"),(6,"4,5","STONE_ARMOR")]:
        click("map:"+coord)
        time.sleep(4)
        fight(floor)
        for item in ["GoldReward","reward:CardReward","card:"+reward,"NProceedButton"]:
            click(item)
    for item in ["map:3,6","NTreasureButton","NProceedButton","map:4,7"]:
        click(item)
    time.sleep(4)
    fight(8)
    click("NPotionHolder:PotionHolder")
    click("NPotionPopupButton:UseButton")
    click("card:COLOSSUS")
    fight(8,435)
    for _ in range(45):
        if any(x.startswith("NGameOverScreen") for x in state()) and state()[0].split()[3]=="0":
            break
        time.sleep(.5)
    else:
        raise RuntimeError("terminal screen not observed")
    time.sleep(2)
    (session/"request").write_text("finish")
    time.sleep(3)
    export()
    (root/(source+".whole.txt")).write_text(session.name)


if __name__=="__main__":
    try:
        route()
    except Exception as e:
        (session/"stopped.txt").write_text(repr(e),encoding="utf8")
        raise
