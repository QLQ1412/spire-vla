using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using Godot;
using HarmonyLib;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Characters;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Screens.MainMenu;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;
using MegaCrit.Sts2.Core.Multiplayer;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Rooms;

namespace ReplayProbe;
static partial class MouseBatch {
    const string NodesRoot=Root+"nodes/";
    static bool restoring;
    static void CaptureNode(AbstractRoom room) {
        if(restoring || !whole || dir==null || SaveManager.Instance.CurrentProfileId!=2 || room!=null) return;
        try {
            var s=RunManager.Instance.ToSave(null);
            if(s.Players.Count!=1 || s.GameMode!=GameMode.Standard || s.VisitedMapCoords.Count==0) return;
            var c=s.VisitedMapCoords.Last();
            string path=dir+"nodes/"+s.CurrentActIndex+"-"+s.VisitedMapCoords.Count+"-"+c.col+"-"+c.row+".save";
            if(File.Exists(path)) return;
            Directory.CreateDirectory(dir+"nodes");
            string raw=JsonSerializationUtility.ToJson(s);
            var check=JsonSerializationUtility.FromJson<SerializableRun>(raw).SaveData;
            if(check==null || check.SerializableRng.Seed!=s.SerializableRng.Seed ||
               check.VisitedMapCoords.Count!=s.VisitedMapCoords.Count) throw new IOException("Bad checkpoint");
            File.WriteAllText(path+".tmp",raw);
            File.Move(path+".tmp",path);
        } catch(Exception e) {GD.PrintErr("[Nodes] "+e.ToString());}
    }

    static void GuardNode() {
        if(!PilotAllowed() || File.Exists(NodesRoot+"stop")) throw new IOException("Node test stopped");
    }

    static async Task<string> ObserveNode(string label) {
        string prev=null;
        for(int i=0;i<60;i++) {
            await Wait(.22);
            GuardNode();
            HideAdvisor();
            var p=active.Players.Single();
            if(p.Creature.CurrentHp<=0 || All(Tree.Root).Any(c=>c.GetType().Name=="NGameOverScreen")) {
                string dead=$"state {active.TotalFloor} CombatRoom 0 {p.Gold} 0 0 0";
                File.WriteAllText(dir+label+".signature",dead);
                File.WriteAllText(dir+label+".state",dead);
                Shot(label);
                return dead;
            }
            var points=await TeacherSnapshot();
            var pc=p.PlayerCombatState;
            bool enemies=points.Keys.Any(k=>k.StartsWith("enemy:"));
            bool reward=points.Keys.Any(k=>k.StartsWith("reward:"));
            bool choosing=points.Keys.Any(k=>k.StartsWith("NPeekButton:") || k.StartsWith("NConfirmButton:"));
            if(!choosing && !reward && enemies && pc!=null && !points.Keys.Any(k=>k.StartsWith("NEndTurnButton:")) && i<24) continue;
            if(!reward && !enemies && active.CurrentRoom is CombatRoom && i<28) continue;
            var state=File.ReadAllLines(dir+"state");
            var keys=state.Skip(1).Select(s=>s.Split(' ')[0]).Where(k=>k.StartsWith("hand:") ||
                k.StartsWith("enemy:") || k.StartsWith("event:") || k.StartsWith("reward:")).OrderBy(k=>k);
            string sig=state[0]+"\n"+string.Join("|",keys)+"\n";
            if(pc!=null) sig+=string.Join(";",pc.AllPiles.Select(pile=>string.Join(",",pile.Cards.Select(c=>c.Id.Entry+"~"+c.CurrentUpgradeLevel))));
            string Value(SerializableRng r)=>$"{r.counter}:{r.state0}:{r.state1}:{r.state2}:{r.state3}";
            sig+="\n"+string.Join(",",p.Relics.Select(r=>r.Id.Entry));
            sig+="\n"+string.Join("|",active.Rng.ToSerializable().Rngs.OrderBy(k=>k.Key).Select(k=>k.Key+"="+Value(k.Value)));
            sig+="\n"+string.Join("|",p.PlayerRng.ToSerializable().Rngs.OrderBy(k=>k.Key).Select(k=>k.Key+"="+Value(k.Value)));
            if(sig==prev && i>=3) {
                File.WriteAllText(dir+label+".signature",sig);
                File.Copy(dir+"state",dir+label+".state");
                Shot(label);
                return sig;
            }
            prev=sig;
        }
        throw new IOException("No stable decision frame "+label);
    }

    static async Task NodeAction(JsonElement e,string label) {
        GuardNode();
        if(e.ValueKind==JsonValueKind.Array) {
            await PlayPath(dir+label+".json",Tree.Root.GetVisibleRect().Size,e);
        } else {
            string[] parts=e.GetString().Split(' ');
            await Wait(.7);
            HideAdvisor();
            GuardNode();
            var points=await TeacherSnapshot();
            if(parts.Length<1 || parts.Length>2 || parts.Any(k=>!points.ContainsKey(k) ||
                points[k].Y<Tree.Root.GetVisibleRect().Size.Y*.12f)) throw new IOException("Unavailable target "+e);
            using var stream=new StreamWriter(dir+label+".csv");
            events=stream;
            bool held=false;
            try {
                await Move(points[parts[0]],false);await Wait(.16);GuardNode();Button(true);held=true;
                await Wait(.11);
                if(parts.Length==2) await Move(points[parts[1]],true);
                await Wait(.16);GuardNode();Button(false);held=false;
                await Wait(.18);
            } finally {if(held) Button(false);events=null;}
        }
        var edges=File.ReadAllLines(dir+label+".csv").Select(x=>x.Split(',')[1]).Where(k=>k!="move");
        if(!edges.SequenceEqual(new[]{"down","up"})) throw new IOException("Missing input receipt "+label);
        await Wait(1.3);
    }

    static async Task<string> ReplayControl(JsonElement a,string label,string before,bool setup) {
        for(int attempt=0;;attempt++) {
            string file=attempt==0?label:label+"-retry"+attempt;
            await NodeAction(a,file);
            string after=await ObserveNode(file);
            if(!setup || a.ValueKind!=JsonValueKind.String || !a.GetString().StartsWith("hand:") || after!=before) {
                if(attempt>0) File.WriteAllText(dir+label+".signature",after);
                return after;
            }
            if(attempt>=2) throw new IOException("Unchanged setup "+label);
        }
    }

    [HarmonyPostfix,HarmonyPatch(typeof(NMainMenu),"_Ready")]
    static async void RunNodes(NMainMenu __instance) {
        if(OS.GetEnvironment("STS2_NODE_TEST")!="1" || busy || !File.Exists(NodesRoot+"request.json")) return;
        await Wait(5);
        var game=NGame.Instance;
        if(busy || game.MainMenu!=__instance || SaveManager.Instance.CurrentProfileId!=2 ||
            !File.Exists(NodesRoot+"request.json") || File.Exists(Root+"teacher.active") ||
            File.Exists(Root+"teacher.arm") || File.Exists(PilotRoot+"arm") ||
            File.Exists(Jobs+"arm") || File.Exists(Root+"whole.arm")) return;
        string session=OS.GetEnvironment("STS2_NODE_SESSION")??"";
        bool validSession=session.Length==32 && session.All(c=>"0123456789abcdef".Contains(c));
        bool persistent=validSession;
        if(persistent) File.WriteAllText(NodesRoot+session+".active",OS.GetProcessId().ToString());
        try {
        do {
        string root=NodesRoot+"run-"+DateTime.UtcNow.Ticks+"/";
        Directory.CreateDirectory(root);
        File.WriteAllText(root+"game.pid",OS.GetProcessId().ToString());
        File.Move(NodesRoot+"request.json",root+"request.json");
        busy=whole=pilotBusy=true;
        unlocked=null;
        try {
            using var request=JsonDocument.Parse(File.ReadAllText(root+"request.json"));
            var job=request.RootElement;
            string raw,reference=null;
            if(job.GetProperty("bootstrap").GetBoolean()) {
                dir=root+"original/";
                Directory.CreateDirectory(dir);
                File.WriteAllText(dir+"protocol","node-v1");
                var acts=new[]{"UNDERDOCKS","HIVE","GLORY"}.Select(x=>ModelDb.GetById<ActModel>(new ModelId("ACT",x))).ToList();
                await game.Transition.FadeOut();
                active=await game.StartNewSingleplayerRun(ModelDb.Character<Ironclad>(),false,acts,
                    Array.Empty<ModifierModel>(),"AAEE3592132",GameMode.Standard,0,null);
                await Wait(3);
                GuardNode();
                await RunManager.Instance.EnterMapCoord(new MapCoord(3,0));
                await Wait(3);
                reference=await ObserveNode("entry");
                raw=File.ReadAllText(Directory.GetFiles(dir+"nodes","*.save").Single());
                await game.ReturnToMainMenu();
                await Wait(3);
            } else raw=job.GetProperty("snapshot").GetRawText();
            restoring=true;
            string fork=null;
            int index=0;
            foreach(var branch in job.GetProperty("branches").EnumerateArray()) {
                if(++index>32 || game.MainMenu==null || SaveManager.Instance.CurrentProfileId!=2 ||
                   File.Exists(NodesRoot+"stop")) throw new IOException("Invalid branch or menu");
                dir=root+"branch-"+index.ToString("D2")+"/";
                Directory.CreateDirectory(dir);
                File.WriteAllText(dir+"protocol","node-v1");
                var save=JsonSerializationUtility.FromJson<SerializableRun>(raw).SaveData;
                if(save.GameMode!=GameMode.Standard || save.Players.Count!=1 || save.VisitedMapCoords.Count==0 ||
                   save.Players[0].CharacterId.Entry!="IRONCLAD" || save.SerializableRng.Seed!=job.S("seed"))
                    throw new IOException("Unexpected node");
                active=RunState.FromSerializable(save);
                await RunManager.Instance.SetUpSavedSingleplayer(active,save);
                await game.Transition.FadeOut();
                game.ReactionContainer.InitializeNetworking(new NetSingleplayerGameService());
                await game.LoadRun(active,save.PreFinishedRoom);
                await game.Transition.FadeIn();
                cursor=Tree.Root.GetVisibleRect().Size/2;
                await Wait(3);
                var sig=await ObserveNode("entry");
                if(reference!=null && sig!=reference) throw new IOException("Entry mismatch");
                reference=sig;
                int step=0;
                foreach(var a in job.GetProperty("prefix").EnumerateArray()) {
                    string key="prefix-"+(++step);
                    sig=await ReplayControl(a,key,sig,true);
                }
                if(fork!=null && sig!=fork) throw new IOException("Prefix mismatch");
                fork=sig;
                File.WriteAllText(dir+"fork.signature",sig);
                step=0;
                if(job.TryGetProperty("online",out var online) && online.GetBoolean()) {
                    if(branch.GetArrayLength()!=0 || job.GetProperty("prefix").GetArrayLength()!=0 ||
                       !sig.StartsWith("state "+active.TotalFloor+" CombatRoom ")) throw new IOException("Expected combat entry");
                    int maxActions=job.TryGetProperty("max_actions",out var cap)?cap.GetInt32():8;
                    if(maxActions<1 || maxActions>160) throw new IOException("Invalid action budget");
                    for(int t=0;t<=maxActions;t++) {
                        string key="live-"+t;
                        File.WriteAllText(dir+key+".ready",t==0?"entry":"action-"+t);
                        var until=DateTime.UtcNow.AddSeconds(50);
                        while(!File.Exists(dir+key+".json")) {
                            GuardNode();
                            if(DateTime.UtcNow>until) throw new IOException("Missing policy response");
                            await Wait(.05);
                        }
                        using var answer=await ReadPilotAction(dir+key+".json");
                        if(answer.RootElement.TryGetProperty("finish",out _)) {
                            File.WriteAllText(dir+"finished",t.ToString());
                            break;
                        }
                        if(t==maxActions) throw new IOException("Step limit");
                        sig=await ReplayControl(answer.RootElement.GetProperty("action"),"action-"+(t+1),sig,false);
                    }
                }
                foreach(var a in branch.EnumerateArray()) {
                    string key="action-"+(++step);
                    sig=await ReplayControl(a,key,sig,job.GetProperty("bootstrap").GetBoolean());
                }
                await game.ReturnToMainMenu();
                await Wait(3);
            }
            File.WriteAllText(root+"done",index.ToString());
        } catch(Exception e) {
            persistent=false;
            File.WriteAllText(root+"error.log",e.ToString());
            if(game.MainMenu==null && SaveManager.Instance.CurrentProfileId==2) await game.ReturnToMainMenu();
        } finally {
            RestoreAdvisor();
            restoring=false;
        }
        if(!persistent) break;
        var idleDeadline=DateTime.UtcNow.AddSeconds(180);
        while(!File.Exists(NodesRoot+"request.json") && DateTime.UtcNow<idleDeadline &&
              !File.Exists(NodesRoot+session+".close") && !File.Exists(NodesRoot+"stop") &&
              game.MainMenu!=null && SaveManager.Instance.CurrentProfileId==2) await Wait(.1);
        } while(File.Exists(NodesRoot+"request.json") && !File.Exists(NodesRoot+"stop") &&
                !File.Exists(NodesRoot+session+".close") && game.MainMenu!=null &&
                SaveManager.Instance.CurrentProfileId==2 && !File.Exists(Root+"teacher.arm") &&
                !File.Exists(PilotRoot+"arm") && !File.Exists(Jobs+"arm") && !File.Exists(Root+"whole.arm"));
        } finally {
            if(validSession) File.Delete(NodesRoot+session+".active");
            busy=whole=pilotBusy=restoring=false;
            if(game.MainMenu!=null && SaveManager.Instance.CurrentProfileId==2) Tree.Quit();
        }
    }
}
