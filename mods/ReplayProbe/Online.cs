using System;
using System.IO;
using System.IO.MemoryMappedFiles;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using Godot;
using HarmonyLib;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Characters;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Screens.MainMenu;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;
using MegaCrit.Sts2.Core.Multiplayer;
using MegaCrit.Sts2.Core.Rooms;

namespace ReplayProbe;
static partial class MouseBatch {
    // The snapshot is taken ON the map. Do not play the preceding room a second time.
    static bool loadingOnlineMap;
    [HarmonyPrefix,HarmonyPatch(typeof(RunManager),nameof(RunManager.LoadIntoLatestMapCoord))]
    static bool LoadOnlineMap(RunManager __instance,ref Task __result) {
        if(!loadingOnlineMap || !restoring || !pilotBusy || SaveManager.Instance.CurrentProfileId!=2) return true;
        loadingOnlineMap=false;
        __result=__instance.EnterRoom(new MapRoom());
        return false;
    }

    static async Task OnlineStart(string seed,string raw) {
        var game=NGame.Instance;
        if(game.MainMenu==null) {
            GuardNode();
            await game.ReturnToMainMenu();
            await Wait(1.5);
        }
        if(game.MainMenu==null || SaveManager.Instance.CurrentProfileId!=2) throw new IOException("No training menu");
        if(raw==null) {
            if(seed.Length<4 || seed.Length>20 || !seed.All(char.IsLetterOrDigit)) throw new IOException("Seed");
            var acts=new[]{"UNDERDOCKS","HIVE","GLORY"}.Select(x=>ModelDb.GetById<ActModel>(new ModelId("ACT",x))).ToList();
            await game.Transition.FadeOut();
            active=await game.StartNewSingleplayerRun(ModelDb.Character<Ironclad>(),false,acts,
                Array.Empty<ModifierModel>(),seed,GameMode.Standard,0,null);
        } else {
            var save=JsonSerializationUtility.FromJson<SerializableRun>(raw).SaveData;
            if(save==null || save.GameMode!=GameMode.Standard || save.Players.Count!=1 ||
               save.CurrentActIndex!=0 || save.Players[0].CharacterId.Entry!="IRONCLAD" ||
               save.SerializableRng.Seed!=seed || save.PreFinishedRoom!=null) throw new IOException("Bad map save");
            active=RunState.FromSerializable(save);
            active.ActFloor=save.VisitedMapCoords.Count;
            await RunManager.Instance.SetUpSavedSingleplayer(active,save);
            await game.Transition.FadeOut();
            game.ReactionContainer.InitializeNetworking(new NetSingleplayerGameService());
            loadingOnlineMap=true;
            try {
                await game.LoadRun(active,null);
                if(loadingOnlineMap) throw new IOException("Map restore callback missed");
            } finally {loadingOnlineMap=false;}
            await game.Transition.FadeIn();
        }
        cursor=Tree.Root.GetVisibleRect().Size/2;
        await Wait(2.5);
        GuardNode();
        var m=NMapScreen.Instance;
        if(raw!=null && m!=null && active.CurrentRoom is MapRoom) {
            m.SetTravelEnabled(true);
            if(!m.IsOpen) m.Open(false);
            m.RefreshAllPointVisuals();
            await Wait(.8);
        }
    }

    static string OnlineContext() {
        var p=active.Players.Single();
        var state=MegaCrit.Sts2.Core.Combat.CombatManager.Instance.DebugOnlyGetState();
        var pc=p.PlayerCombatState;
        var map=NMapScreen.Instance;
        string key=$"{active.CurrentActIndex}/{active.TotalFloor}/{active.CurrentRoom?.GetType().Name}/{p.Creature.CurrentHp}/{p.Gold}/{map?.IsOpen}/{map?.IsTraveling}";
        if(pc==null || state==null || !(active.CurrentRoom is CombatRoom)) return key;
        return key+$"/{state.RoundNumber}/{pc.Energy}/{p.Creature.Block}/"+
            string.Join(",",pc.Hand.Cards.Select(c=>c.Id.Entry+"~"+c.CurrentUpgradeLevel))+"/"+
            string.Join(",",state.Enemies.Select(e=>e.CombatId+"~"+e.CurrentHp+"~"+e.Block));
    }

    // Match the 14-observation diagnostic tail retained by the online driver.
    // A new name per frame prevents a late observer from seeing a newer image.
    static readonly MemoryMappedFile[] onlineFrames=new MemoryMappedFile[14];
    static bool ShareFrame(string path,Image image) {
        if(image.GetWidth()!=1920 || image.GetHeight()!=1080 || image.GetFormat()!=Image.Format.Rgb8) return false;
        int seq=int.Parse(Path.GetFileName(path));
        int slot=seq%onlineFrames.Length;
        var data=image.GetData();
        if(data.Length!=1920*1080*3) return false;
        string token=OS.GetEnvironment("STS2_ONLINE_SESSION");
        MemoryMappedFile frame=null;
        try {
            onlineFrames[slot]?.Dispose();
            onlineFrames[slot]=null;
            frame=MemoryMappedFile.CreateNew("SpireVLA-"+token+"-"+seq,data.Length+8);
            using(var view=frame.CreateViewAccessor()) {
                view.WriteArray(8,data,0,data.Length);
                view.Write(0,0x564C4131);
                view.Write(4,seq);
            }
            onlineFrames[slot]=frame;
            return true;
        } catch(Exception e) when(e is IOException || e is UnauthorizedAccessException || e is NotSupportedException) {
            frame?.Dispose();
            return false;
        }
    }

    static async Task OnlineObserve(string path,ulong released=0,string previous=null,bool stale=false,bool boosted=false,int rgb=0) {
        string last=null,lastGate=null;
        int stable=0;
        for(int i=0;i<100;i++) {
            GuardNode();
            await Wait(.14);
            HideAdvisor();
            var p=active.Players.Single();
            bool dead=p.Creature.CurrentHp<=0 || All(Tree.Root).Any(c=>c.GetType().Name=="NGameOverScreen");
            // The next map opens before its first room increments TotalFloor.
            var m=NMapScreen.Instance;
            // Let transition effects settle. Never offer a frame of act 2 as an input.
            if(!dead && active.CurrentActIndex==1 && (m==null || !m.IsOpen || !m.IsTravelEnabled || m.IsTraveling)) continue;
            bool complete=!dead && active.CurrentActIndex==1;
            bool map=!dead && !complete && m!=null && m.IsOpen && m.IsTravelEnabled && !m.IsTraveling;
            string[] keys=Array.Empty<string>();
            string header="";
            if(!dead && !complete) {
                var controls=await TeacherSnapshot();
                keys=controls.Keys.Where(k=>k.StartsWith("hand:") || k.StartsWith("enemy:") ||
                    k.StartsWith("map:") || k.StartsWith("reward:") || k.StartsWith("NEndTurn") ||
                    k.StartsWith("NPeek") || k.StartsWith("NConfirm") || k.StartsWith("event:") ||
                    k.StartsWith("card:") || k.StartsWith("NProceed") || k.StartsWith("NRestSite") ||
                    k.StartsWith("NMerchant") || k.StartsWith("NTreasure")).OrderBy(k=>k).ToArray();
                header=File.ReadLines(dir+"state").First();
                if(map && !keys.Any(k=>k.StartsWith("map:"))) {
                    if(i%10==0) {
                        var pts=All(Tree.Root).OfType<NMapPoint>().Where(n=>n.IsEnabled).Select(n=>Center(n).Y).ToArray();
                        File.AppendAllText(dir+"map.log",active.ActFloor+" "+string.Join(",",pts)+"\n");
                        if(pts.Length>0) {
                            var target=Tree.Root.GetVisibleRect().Size/2;
                            Input.ParseInputEvent(new InputEventMouseMotion {Position=target,GlobalPosition=target,Relative=target-cursor});
                            cursor=target;
                            await Wait(.1);
                            foreach(bool pressed in new[]{true,false})
                                Input.ParseInputEvent(new InputEventMouseButton {Position=target,GlobalPosition=target,
                                    ButtonIndex=pts.Average()<0?MouseButton.WheelUp:MouseButton.WheelDown,Pressed=pressed,Factor=1});
                        }
                    }
                    continue;
                }
                if(!map && active.CurrentRoom is CombatRoom && i<38 && !keys.Any(k=>
                    k.StartsWith("NEndTurn") || k.StartsWith("NPeek") || k.StartsWith("NConfirm") ||
                    k.StartsWith("reward:") || k.StartsWith("NProceed"))) continue;
                string signature=header+"|"+string.Join("|",keys);
                // The transform preview cycles card identities while the two
                // buttons remain fixed. Never expose preview changes as progress.
                string gate=signature;
                if(!map && controls.TryGetValue("NConfirmButton:Confirm",out var confirm)
                    && controls.TryGetValue("NBackButton:Cancel",out var cancel)
                    && All(Tree.Root).Any(c=>c.GetType().Name=="NDeckTransformSelectScreen")) {
                    gate=header+"|transform|"+confirm.Round()+"|"+cancel.Round();
                }
                stable=gate==lastGate?stable+1:0;
                lastGate=gate;
                last=signature;
                if(i>=30 && i%10==0) File.AppendAllText(dir+"observe.log",Path.GetFileName(path)+" "+i+" "+stable+" "+gate+"\n");
                if(stable<2) continue;
                // Fast acknowledgement is allowed only for a changed, actionable combat.
                if(released!=0 && Time.GetTicksUsec()-released<1450000 &&
                    (map || gate==previous || !keys.Any(k=>k.StartsWith("NEndTurn")))) continue;
                last=gate;
            }
            if(map) {
                var snap=RunManager.Instance.ToSave(null);
                string raw=JsonSerializationUtility.ToJson(snap);
                if(snap.VisitedMapCoords.Count!=active.TotalFloor || snap.CurrentActIndex!=0) {
                    File.WriteAllText(path+".mismatch",raw);
                    throw new IOException($"Map floor mismatch act={snap.CurrentActIndex} visited={snap.VisitedMapCoords.Count} total={active.TotalFloor}");
                }
                File.WriteAllText(path+".save",raw);
            }
            RenderingServer.ForceDraw(false);
            using var image=Tree.Root.GetTexture().GetImage();
            if(!HasContent(image) && !dead && !complete) continue;
            bool shared=rgb>0 && !filming && !dead && !complete && !map && !stale
                && active.CurrentRoom is CombatRoom && ShareFrame(path,image);
            if((!shared || rgb==1) && image.SavePng(path+".png")!=Error.Ok) throw new IOException("Image write");
            var coord=active.VisitedMapCoords.LastOrDefault();
            var obs=new {protocol=2,seq=int.Parse(Path.GetFileName(path)),readyForCommand=!dead && !complete,stale,boosted,shared,
                polls=i+1,settleMs=released==0?0:(Time.GetTicksUsec()-released)/1000,
                floor=active.TotalFloor,actIndex=active.CurrentActIndex,actFloor=active.ActFloor,hp=p.Creature.CurrentHp,maxhp=p.Creature.MaxHp,dead,complete,map,
                coord=$"{coord.col},{coord.row}",room=active.CurrentRoom?.GetType().Name,
                signature=last??"",playerGold=p.Gold,potions=p.PotionSlots.Count(v=>v!=null)};
            File.WriteAllText(path+".env",JsonSerializer.Serialize(obs));
            if(complete) File.WriteAllText(dir+"act1-"+Path.GetFileName(path)+".json",JsonSerializer.Serialize(obs));
            File.WriteAllText(path+".ready","ok");
            return;
        }
        Shot("unstable");
        throw new IOException("No stable online frame");
    }

    [HarmonyPostfix,HarmonyPatch(typeof(NMainMenu),"_Ready")]
    static async void RunOnline(NMainMenu __instance) {
        string token=OS.GetEnvironment("STS2_ONLINE_SESSION")??"";
        if(token.Length!=32 || !token.All(c=>"0123456789abcdef".Contains(c)) || busy) return;
        string folder=Root+"online/"+token+"/";
        if(!File.Exists(folder+"arm")) return;
        await Wait(5);
        var game=NGame.Instance;
        if(busy || game.MainMenu!=__instance || SaveManager.Instance.CurrentProfileId!=2 ||
            File.Exists(Root+"teacher.arm") || File.Exists(PilotRoot+"arm") || File.Exists(Jobs+"arm") ||
            File.Exists(Root+"whole.arm") || File.Exists(NodesRoot+"request.json")) return;
        busy=whole=pilotBusy=restoring=true;
        dir=folder;
        unlocked=null;
        Task video=Task.CompletedTask;
        bool accepting=false;
        string previous=null,context=null;
        async Task FinishVideo() {
            filming=false;
            try { await video; } catch(Exception e) { File.WriteAllText(folder+"video-error.log",e.ToString()); }
            video=Task.CompletedTask;
        }
        try {
            File.Move(folder+"arm",folder+"active");
            File.WriteAllText(folder+"pid",OS.GetProcessId().ToString());
            for(int i=0;i<1000000;i++) {
                string path=folder+i.ToString("D7");
                var until=DateTime.UtcNow.AddMinutes(4);
                while(!File.Exists(path+".cmd")) {
                    if(DateTime.UtcNow>until || File.Exists(folder+"stop") || File.Exists(NodesRoot+"stop") ||
                        File.Exists(PilotRoot+"stop")) return;
                    await Wait(.04);
                }
                using var doc=await ReadPilotAction(path+".cmd");
                var req=doc.RootElement;
                var kind=req.S("kind");
                ulong released=0;
                bool stale=false;
                bool boosted=false;
                if(kind=="close") break;
                if(kind=="new" || kind=="restore") {
                    await FinishVideo();
                    await OnlineStart(req.S("seed"),kind=="new"?null:req.GetProperty("snapshot").GetRawText());
                } else if(kind=="act") {
                    GuardNode();
                    if(!accepting || !req.TryGetProperty("after",out var after) || after.GetInt32()!=i-1)
                        throw new IOException("Not ready for this action");
                    accepting=false;
                    if(req.TryGetProperty("recordBoss",out var flag) && flag.GetBoolean()
                       && active.TotalFloor==16 && !filming) {
                        filming=true;
                        video=RecordViewport(folder+"video/");
                    }
                    stale=OnlineContext()!=context;
                    if(!stale) {
                        await PlayPath(path+".json",Tree.Root.GetVisibleRect().Size,req.GetProperty("action"));
                        released=Time.GetTicksUsec();
                        bool fast=!filming && active.CurrentRoom is CombatRoom && req.TryGetProperty("fastDrag",out var speed) && speed.GetBoolean();
                        // Only accelerate the non-interactive interval following an end-turn click.
                        // Restore the clock before observation, capture or any subsequent gesture.
                        if(!filming && !fast && Engine.TimeScale==1.0 && active.CurrentRoom is CombatRoom
                            && previous.Contains("NEndTurnButton:") && req.TryGetProperty("turnTrial",out var trial)
                            && trial.GetBoolean()) {
                            var oldScale=Engine.TimeScale;
                            try {
                                boosted=true;
                                Engine.TimeScale=1.6;
                                await Wait(1.05);
                                for(int poll=0;poll<16;poll++) {
                                    GuardNode();
                                    if(active.Players.Single().Creature.CurrentHp<=0 || !(active.CurrentRoom is CombatRoom)) break;
                                    var controls=await TeacherSnapshot();
                                    if(controls.Keys.Any(k=>k.StartsWith("NEndTurn") || k.StartsWith("NConfirm") ||
                                          k.StartsWith("reward:") || k.StartsWith("NProceed") || k.StartsWith("NPeek"))) break;
                                    await Wait(.14);
                                }
                            } finally {Engine.TimeScale=oldScale;}
                        } else await Wait(fast ? .56 : 1.05);
                    }
                } else throw new IOException("Invalid online command");
                int rgb=req.TryGetProperty("sharedRgb",out var raw) ? raw.GetInt32() : 0;
                try {await OnlineObserve(path,released,previous,stale,boosted,rgb);}
                catch(IOException ex) when(ex.Message=="No stable online frame") {
                    // Wait again, without sending the previous mouse action twice.
                    await Wait(.5);
                    await OnlineObserve(path,released,previous,stale,boosted,rgb);
                }
                using var response=JsonDocument.Parse(File.ReadAllText(path+".env"));
                previous=response.RootElement.S("signature");
                accepting=response.RootElement.GetProperty("readyForCommand").GetBoolean();
                context=accepting?OnlineContext():null;
                if(filming) {
                    if(active.CurrentActIndex==1 || active.Players.Single().Creature.CurrentHp<=0) {
                        await Wait(1.6);
                        await FinishVideo();
                    }
                }
            }
        } catch(Exception e) {
            File.WriteAllText(folder+"error.log",e.ToString());
        } finally {
            for(int slot=0;slot<onlineFrames.Length;slot++) {
                onlineFrames[slot]?.Dispose();
                onlineFrames[slot]=null;
            }
            await FinishVideo();
            RestoreAdvisor();
            if(game.MainMenu==null && SaveManager.Instance.CurrentProfileId==2) await game.ReturnToMainMenu();
            busy=whole=pilotBusy=restoring=loadingOnlineMap=false;
            File.WriteAllText(folder+"done","ok");
            if(game.MainMenu!=null && SaveManager.Instance.CurrentProfileId==2) Tree.Quit();
        }
    }
}
