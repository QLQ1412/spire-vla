using System;
using System.Linq;
using System.IO;
using System.Text.Json;
using System.Threading.Tasks;
using Godot;
using HarmonyLib;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens.MainMenu;
using MegaCrit.Sts2.Core.Multiplayer;

namespace ReplayProbe;

[HarmonyPatch]
static partial class MouseBatch
{
    const string Root = LocalPaths.Validation;
    const string Jobs = Root+"mouse-jobs/";
    static SceneTree Tree => (SceneTree)Engine.GetMainLoop();
    static bool busy;
    static RunState active;
    static string output, dir;
    static void Log(string s) => File.AppendAllText(output+"status.log",DateTime.Now+" "+s+"\n");
    static async Task Wait(double seconds) => await Tree.ToSignal(Tree.CreateTimer(seconds),SceneTreeTimer.SignalName.Timeout);
    static int N(this JsonElement x,string k) => x.GetProperty(k).GetInt32();
    static string S(this JsonElement x,string k) => x.GetProperty(k).GetString();

    [HarmonyPrefix, HarmonyPatch(typeof(RunManager),"get_ShouldSave")]
    static bool SaveFlag(ref bool __result)
    {
        if(!busy) return true;
        __result=false;
        return false;
    }
    [HarmonyPrefix, HarmonyPatch(typeof(SaveManager),nameof(SaveManager.SaveRun))]
    static bool Save(MegaCrit.Sts2.Core.Rooms.AbstractRoom __0,ref Task __result)
    {
        if(!busy) return true;
        CaptureNode(__0);
        __result=Task.CompletedTask;
        return false;
    }

    [HarmonyPostfix, HarmonyPatch(typeof(NMainMenu),"_Ready")]
    static async void Start(NMainMenu __instance)
    {
        if(!busy && File.Exists(Root+"whole.arm")) { await Whole(__instance); return; }
        if(busy || !File.Exists(Jobs+"arm")) return;
        try {
            await Wait(5);
            if(busy || SaveManager.Instance.CurrentProfileId!=2 || NGame.Instance.MainMenu!=__instance ||
               !File.Exists(Jobs+"arm")) return;
            output=Root+"mouse-"+DateTime.UtcNow.Ticks+"/";
            Directory.CreateDirectory(output);
            File.Move(Jobs+"arm",output+"started");
            var keys=File.ReadAllLines(output+"started");
            using var plan=JsonDocument.Parse(File.ReadAllText(Jobs+"jobs.json"));
            foreach(var j in plan.RootElement.EnumerateArray()) {
                if(!keys.Contains(j.S("key"))) continue;
                if(File.Exists(Jobs+"stop") || SaveManager.Instance.CurrentProfileId!=2) break;
                busy=true;
                dir=output+j.S("key")+"/";
                Directory.CreateDirectory(dir);
                Log("start "+j.S("key"));
                var save=JsonSerializationUtility.FromJson<SerializableRun>(File.ReadAllText(Jobs+j.S("key")+".save")).SaveData;
                if(save.GameMode!=GameMode.Custom || save.Players.Count!=1 || save.SerializableRng.Seed!=j.S("seed"))
                    throw new Exception("invalid fixture");
                if(j.S("seed")!="CR72U7LADUH4") {
                    var rng=new RunRngSet(j.S("seed"));
                    for(int n=0;n<j.N("upfront");n++) rng.UpFront.NextUnsignedLong();
                    save.SerializableRng=rng.ToSerializable();
                }
                active=RunState.FromSerializable(save);
                var game=NGame.Instance;
                await RunManager.Instance.SetUpSavedSingleplayer(active,save);
                await game.Transition.FadeOut();
                game.ReactionContainer.InitializeNetworking(new NetSingleplayerGameService());
                await game.LoadRun(active,save.PreFinishedRoom);
                await game.Transition.FadeIn();
                await Wait(4);
                try { await Play(j); Log("complete "+j.S("key")); }
                catch(Exception e) { Log(e.ToString()); File.WriteAllText(dir+"excluded.txt",e.ToString()); }
                if(SaveManager.Instance.CurrentProfileId!=2) throw new Exception("profile changed");
                await game.ReturnToMainMenu();
                active=null;
                busy=false;
                await Wait(3);
            }
            Log("finished");
        } catch(Exception ex) {
            GD.PrintErr(ex.ToString());
            if(output!=null) Log("fatal "+ex);
            if(active==null) busy=false;
        }
    }

    [HarmonyPrefix,HarmonyPatch(typeof(SaveManager),nameof(SaveManager.IncrementNumReloads))]
    static bool Reload(ref Task __result) {
        if(!busy) return true;
        __result=Task.CompletedTask;
        return false;
    }

    [HarmonyPrefix,HarmonyPatch(typeof(Viewport),nameof(Viewport.GetMousePosition))]
    static bool Mouse(ref Vector2 __result) {
        if(events==null) return true;
        __result=cursor;
        return false;
    }
    static Vector2 cursor;
    static Vector2 Center(Control c) => c.GetGlobalTransformWithCanvas()*(c.Size/2);
    static void Shot(string name) {
        using var image=Tree.Root.GetTexture().GetImage();
        if(image.SavePng(dir+name+".png")!=Error.Ok) throw new IOException(name);
    }
    static void Check() {
        if(whole) {
            if(!busy || SaveManager.Instance.CurrentProfileId!=2 || File.Exists(Root+"whole.stop"))
                throw new Exception("stopped");
            return;
        }
        if(File.Exists(Jobs+"stop") || SaveManager.Instance.CurrentProfileId!=2 ||
           !ReferenceEquals(CombatManager.Instance.DebugOnlyGetState()?.RunState,active) ||
           CombatManager.Instance.IsPaused) throw new Exception("stopped or paused");
    }
    static async Task Move(Vector2 end,bool down) {
        var start=cursor;
        var delta=end-start;
        var bend=new Vector2(-delta.Y,delta.X)*0.045f;
        for(int i=1;i<=18;i++) {
            Check();
            float t=i/18f;
            float u=t*t*(3-2*t);
            Vector2 pos=start+delta*u+bend*(4*u*(1-u));
            var rel=pos-cursor;
            cursor=pos;
            Input.ParseInputEvent(new InputEventMouseMotion {
                Position=pos,GlobalPosition=pos,Relative=rel,
                ButtonMask=down?MouseButtonMask.Left:0});
            await Wait(0.015);
        }
    }
    static void Button(bool down) => Input.ParseInputEvent(new InputEventMouseButton {
        Position=cursor,GlobalPosition=cursor,ButtonIndex=MouseButton.Left,
        ButtonMask=down?MouseButtonMask.Left:0,Pressed=down});

    static StreamWriter events;
    [HarmonyPrefix,HarmonyPatch(typeof(NGame),"_Input")]
    static void Received(InputEvent __0) {
        if(events==null || __0 is not InputEventMouse m) return;
        string kind=m is InputEventMouseButton b ? (b.Pressed?"down":"up") : "move";
        events.WriteLine(FormattableString.Invariant($"{Time.GetTicksUsec()},{kind},{m.Position.X},{m.Position.Y},{(int)m.ButtonMask}"));
    }

    static async Task Play(JsonElement job) {
        Check();
        var state=CombatManager.Instance.DebugOnlyGetState();
        var enemies=state.Enemies.ToArray();
        var player=state.Players.Single();
        var room=NCombatRoom.Instance;
        var names=job.GetProperty("enemies").EnumerateArray().Select(x=>x.GetString());
        if(!names.SequenceEqual(enemies.Select(e=>e.Monster.Id.Entry))) throw new Exception("enemy mismatch");
        var size=Tree.Root.GetVisibleRect().Size;
        cursor=size/2;
        foreach(var step in job.GetProperty("steps").EnumerateArray()) {
            Check();
            if(step.N("index")>=0) {
                var wanted=step.GetProperty("hand").GetArrayLength();
                Vector2[] prev=null;
                int stable=0;
                for(int n=0;n<75 && stable<4;n++) {
                    await Wait(0.15);
                    Check();
                    var positions=NPlayerHand.Instance.ActiveHolders.Select(h=>Center(h.Hitbox)).ToArray();
                    bool ready=state.RoundNumber==step.N("turn") && positions.Length==wanted &&
                        CombatManager.Instance.IsPartOfPlayerTurn(player) && !CombatManager.Instance.PlayerActionsDisabled;
                    stable=ready && prev!=null && prev.Length==positions.Length &&
                        positions.Zip(prev,(a,b)=>a.DistanceTo(b)).All(d=>d<0.6f) ? stable+1 : 0;
                    prev=positions;
                }
                if(stable<4) throw new Exception("hand did not settle");
            }
            var pc=player.PlayerCombatState;
            var hand=pc.Hand.Cards;
            int idx=step.N("index"),target=step.N("target");
            string id=step.N("s").ToString();
            string actual=$"{id} turn={state.RoundNumber} life={player.Creature.CurrentHp} mana={pc.Energy} hp={string.Join(",",enemies.Select(e=>e.CurrentHp))} hand={string.Join(",",hand.Select(c=>c.Id.Entry))}";
            Log(actual);
            if(state.RoundNumber!=step.N("turn") || player.Creature.CurrentHp!=step.N("life") ||
               pc.Energy!=step.N("energy") || !step.GetProperty("hp").EnumerateArray().Select(x=>x.GetInt32()).SequenceEqual(enemies.Select(e=>e.CurrentHp)) ||
               (idx>=0 && !step.GetProperty("hand").EnumerateArray().Select(x=>x.GetString()).SequenceEqual(hand.Select(c=>c.Id.Entry))))
                throw new Exception("diverged "+actual);
            Vector2 src,dst;
            if(idx<0) src=dst=Center(room.Ui.EndTurnButton);
            else {
                var holder=NPlayerHand.Instance.ActiveHolders.Single(h=>ReferenceEquals(h.CardModel,hand[idx]));
                src=Center(holder.Hitbox);
                src.Y=Math.Min(src.Y,size.Y*0.925f);
                dst=target<0 ? new Vector2(size.X*0.48f,size.Y*0.45f) : Center(room.GetCreatureNode(enemies[target]).Hitbox);
            }
            if(!Tree.Root.GetVisibleRect().HasPoint(src) || !Tree.Root.GetVisibleRect().HasPoint(dst)) throw new Exception("offscreen");
            Log($"{id} {src} to {dst}");
            Shot(id);
            using(var stream=new StreamWriter(dir+id+".csv")) {
                events=stream;
                bool held=false;
                try {
                    await Move(src,false);
                    await Wait(0.18);
                    Check();
                    Button(true);
                    held=true;
                    await Wait(0.12);
                    if(idx>=0) await Move(dst,true);
                    await Wait(0.18);
                    Button(false);
                    held=false;
                    await Wait(0.12);
                } finally { events=null; if(held) Button(false); }
            }
            await Wait(idx<0 ? 2.0 : 1.8);
            File.AppendAllText(dir+"steps.jsonl",step.GetRawText().Replace("\n","").Replace("\r","")+"\n");
        }
        await Wait(3);
        Shot("result");
        if(enemies.Any(e=>e.CurrentHp>0) || state.RoundNumber!=job.GetProperty("expected").N("rounds"))
            throw new Exception("victory not verified");
        File.WriteAllText(dir+"victory",$"{state.RoundNumber} {player.Creature.CurrentHp}");
    }
}
