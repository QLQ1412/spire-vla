using System;
using System.IO;
using System.Collections.Generic;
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

namespace ReplayProbe;
static partial class MouseBatch {
    // Offline model evaluation only. Never send input to the OS or read teacher decisions.
    const string PilotRoot=Root+"flow-pilot/";
    static bool pilotBusy;
    static bool filming;
    static async Task RecordViewport(string path) {
        Directory.CreateDirectory(path);
        using var log=new StreamWriter(path+"frames.csv"){AutoFlush=true};
        for(int i=0;filming && i<25000;i++) {
            await Wait(.12);
            if(!filming || !PilotAllowed()) break;
            ulong tick=Time.GetTicksUsec();
            using var im=Tree.Root.GetTexture().GetImage();
            im.Resize(1280,720,Image.Interpolation.Bilinear);
            if(im.SaveJpg(path+i.ToString("D6")+".jpg",.86f)!=Error.Ok) break;
            log.WriteLine(FormattableString.Invariant($"{i},{tick},{active.TotalFloor},{active.Players.Single().Creature.CurrentHp},{cursor.X},{cursor.Y}"));
        }
    }
    static readonly Dictionary<Control,(Color modulate,Control.MouseFilterEnum filter)> masked=new();
    static void HideAdvisor() {
        // Alpha alone leaves a transparent ScrollContainer intercepting mouse clicks.
        var roots=new HashSet<Control>();
        foreach(var c in All(Tree.Root)) {
            string path=c.GetPath().ToString();
            if(c is Label label && label.Text.Contains("SpireNet") && label.GetParent() is Panel panel)
                roots.Add(panel);
            if(path.Contains("Advisor") || path.Contains("SpireCoach") || c.GetType().FullName.Contains("AlphaDefect"))
                roots.Add(c);
        }
        void Mask(Control c) {
            if(!masked.ContainsKey(c)) masked[c]=(c.Modulate,c.MouseFilter);
            if(c.MouseFilter!=Control.MouseFilterEnum.Ignore)
                c.MouseFilter=Control.MouseFilterEnum.Ignore;
        }
        foreach(var root in roots) {
            if(roots.Any(other=>other!=root && other.IsAncestorOf(root))) continue;
            Mask(root);
            root.Modulate=new Color(1,1,1,0);
            foreach(var child in All(root)) Mask(child);
        }
    }
    static void RestoreAdvisor() {
        foreach(var entry in masked) {
            if(!GodotObject.IsInstanceValid(entry.Key)) continue;
            entry.Key.MouseFilter=entry.Value.filter;
            entry.Key.Modulate=entry.Value.modulate;
        }
        masked.Clear();
    }
    static bool PilotAllowed() => busy && whole && pilotBusy && NGame.Instance.MainMenu==null &&
        SaveManager.Instance.CurrentProfileId==2 && !File.Exists(PilotRoot+"stop") &&
        !File.Exists(Root+"teacher.arm") && !File.Exists(Root+"whole.arm") &&
        !File.Exists(Jobs+"arm");

    static async Task<JsonDocument> ReadPilotAction(string file) {
        for(int i=0;;i++) {
            try {return JsonDocument.Parse(File.ReadAllText(file));}
            catch(Exception e) when(i<20 && (e is IOException || e is UnauthorizedAccessException)) {
                await Wait(.08);
            }
        }
    }

    static async Task PlayPath(string file,Vector2 viewport,JsonElement path) {
        if(path.GetArrayLength()!=32) throw new IOException("Bad length");
        var pos=new Vector2[32];
        var pressed=new bool[32];
        var dt=new double[32];
        int edges=0;
        bool potion=filming && OS.GetEnvironment("STS2_POTION_SLOTS")=="1";
        int slot=0;
        for(int i=0;i<32;i++) {
            var row=path[i];
            if(row.GetArrayLength()!=4) throw new IOException("Bad shape");
            var u=row[0].GetSingle();
            var v=row[1].GetSingle();
            pressed[i]=row[2].GetSingle()>=.5f;
            dt[i]=i==0?0:row[3].GetDouble();
            if(!(u>=0 && u<=1 && v>=0 && v<=1 && dt[i]>=0 && dt[i]<=.25))
                throw new IOException("Bad coordinates or timing");
            pos[i]=new Vector2(Math.Min(viewport.X-1,u*viewport.X),Math.Min(viewport.Y-1,v*viewport.Y));
            if(i>0 && pressed[i]!=pressed[i-1]) {
                edges++;
                if(v<.12f) {
                    int x=Math.Abs(u*1920-533)<19?533:Math.Abs(u*1920-595)<19?595:0;
                    if(!potion || x==0 || Math.Abs(v*1080-39)>=19 || (edges==2 && slot!=x))
                        throw new IOException("Top bar blocked");
                    slot=x;
                } else if(slot!=0) throw new IOException("Potion drag blocked");
            }
        }
        if(edges!=2 || pressed[0] || pressed[31] || !pressed[30] || dt.Sum()>4 || dt.Sum()<.25)
            throw new IOException("Bad gesture");
        using var stream=new StreamWriter(Path.ChangeExtension(file,"csv"));
        events=stream;
        bool held=false;
        try {
            ulong begin=Time.GetTicksUsec();
            double elapsed=0;
            for(int i=0;i<32;i++) {
                elapsed+=dt[i];
                double delay=elapsed-(Time.GetTicksUsec()-begin)/1e6;
                if(delay>0) await Wait(delay);
                if(!PilotAllowed() || Tree.Root.GetVisibleRect().Size!=viewport)
                    throw new IOException("Pilot stopped or viewport changed");
                var delta=pos[i]-cursor;
                cursor=pos[i];
                Input.ParseInputEvent(new InputEventMouseMotion {
                    Position=cursor,GlobalPosition=cursor,Relative=delta,
                    ButtonMask=held?MouseButtonMask.Left:0});
                if(held!=pressed[i]) {
                    var hovered=Tree.Root.GuiGetHoveredControl();
                    File.AppendAllText(Path.ChangeExtension(file,"hover"),
                        $"{i} {pressed[i]} {Tree.Root.GetMousePosition()} {hovered?.GetType().Name} {hovered?.GetPath()}\n");
                    held=pressed[i];
                    Button(held);
                }
            }
            await Wait(.12);
        } finally {
            if(held) Button(false);
            events=null;
        }
    }

    static async Task<string> Terminal(string reason) {
        // Separate evidence, never serve this as an observation or send more input.
        await Wait(1.2);
        if(PilotAllowed()) {
            using var im=Tree.Root.GetTexture().GetImage();
            im.SavePng(dir+"terminal.png");
            File.WriteAllText(dir+"terminal.txt",reason+" floor="+active.TotalFloor);
        }
        return reason;
    }

    static async Task<string> PilotRun(bool extended) {
        var deadline=DateTime.UtcNow.AddMinutes(extended?45:6);
        string previous=null,previousTwo=null;
        string observedTurn=null;
        int unchanged=0,waits=0,observations=0,blankFrames=0,turnTimeouts=0;
        await Wait(5);
        for(int step=0;step<(extended?700:60) && DateTime.UtcNow<deadline;step++) {
            if(!PilotAllowed()) return "stopped";
            if(active.TotalFloor>=18) return await Terminal("act1_complete");
            if(All(Tree.Root).Any(c=>c.GetType().Name=="NGameOverScreen")) return await Terminal("gameover");
            HideAdvisor();
            await Wait(.18);
            string id=(observations++).ToString("D4");
            // This diagnostic record is never included in a model request.
            var controls=await TeacherSnapshot();
            // Delay observations during opponent animations, without exposing
            // the control names or their coordinates to the image policy.
            if(filming) {
                int k=0;
                for(;k<24;k++) {
                    if(!controls.Keys.Any(s=>s.StartsWith("enemy:")) ||
                       controls.Keys.Any(s=>s.StartsWith("NEndTurnButton:") ||
                           s.StartsWith("NPeekButton:") || s.StartsWith("NConfirmButton:") ||
                           s.StartsWith("reward:"))) break;
                    if(!PilotAllowed()) return "stopped";
                    await Wait(.22);
                    controls=await TeacherSnapshot();
                }
                // The button may already be enabled on the very first poll.
                // Wait for a stable hand on each new turn, regardless of hand size.
                var header=File.ReadLines(dir+"state").First().Split(' ');
                string turn=header[1]+"/"+header[5];
                if(turn!=observedTurn && controls.Keys.Any(s=>s.StartsWith("enemy:")) &&
                   controls.Keys.Any(s=>s.StartsWith("NEndTurnButton:"))) {
                    string lastHand=null;
                    int stable=0;
                    for(int poll=0;poll<20;poll++) {
                        await Wait(.22);
                        if(!PilotAllowed()) return "stopped";
                        controls=await TeacherSnapshot();
                        if(!controls.Keys.Any(s=>s.StartsWith("enemy:"))) break;
                        string hand=string.Join("|",controls.Keys.Where(s=>s.StartsWith("hand:")).OrderBy(s=>s));
                        stable=hand==lastHand?stable+1:0;
                        lastHand=hand;
                        if(poll>=6 && stable>=3 && hand.Length>0) {
                            observedTurn=turn;
                            break;
                        }
                    }
                }
                if(active.TotalFloor>=18) return await Terminal("act1_complete");
                if(All(Tree.Root).Any(c=>c.GetType().Name=="NGameOverScreen")) return await Terminal("gameover");
                if(controls.Keys.Any(s=>s.StartsWith("enemy:")) &&
                   !controls.Keys.Any(s=>s.StartsWith("NPeekButton:") || s.StartsWith("NConfirmButton:") ||
                       s.StartsWith("reward:")) &&
                   (turn!=observedTurn || !controls.Keys.Any(s=>s.StartsWith("NEndTurnButton:")))) {
                    File.WriteAllText(dir+id+".waiting","turn or hand not ready");
                    if(++turnTimeouts>=3) return "turn_timeout";
                    step--;
                    continue;
                }
                turnTimeouts=0;
            }
            File.Copy(dir+"state",dir+id+".state");
            // Hover animations reorder UI holders without changing combat progress.
            var diagnostic=File.ReadAllLines(dir+"state");
            var keys=diagnostic.Skip(1).Select(s=>s.Split(' ')[0]).ToArray();
            bool fighting=keys.Any(k=>k.StartsWith("enemy:"));
            string signature=diagnostic[0]+"|"+string.Join("|",keys
                .Where(k=>!fighting || k.StartsWith("hand:") || k.StartsWith("enemy:"))
                .OrderBy(k=>k));
            var viewport=Tree.Root.GetVisibleRect().Size;
            if(filming || blankFrames>0) RenderingServer.ForceDraw(false);
            using(var im=Tree.Root.GetTexture().GetImage()) {
                if(!HasContent(im)) {
                    File.WriteAllText(dir+id+".blank","no visible pixels");
                    if(++blankFrames>=15) return "blank_timeout";
                    step--;
                    await Wait(.8);
                    continue;
                }
                blankFrames=0;
                if(im.SavePng(dir+id+".png")!=Error.Ok) throw new IOException("Capture failed");
            }
            File.WriteAllText(dir+id+".ready","1");
            var limit=DateTime.UtcNow.AddSeconds(30);
            while(!File.Exists(dir+id+".json")) {
                if(!PilotAllowed()) return "stopped";
                if(DateTime.UtcNow>limit) return "inference_timeout";
                await Wait(.08);
            }
            using(var response=await ReadPilotAction(dir+id+".json")) {
                if(response.RootElement.TryGetProperty("rejected",out _)) return "rejected";
                if(response.RootElement.TryGetProperty("wait",out var hold) && hold.GetBoolean()) {
                    if(++waits>15) return "visual_timeout";
                    bool stale=response.RootElement.TryGetProperty("redraw",out var redraw) && redraw.GetBoolean();
                    File.WriteAllText(dir+id+".wait",stale?"identical frame":"screen not ready");
                    if(stale) RenderingServer.ForceDraw(false);
                    await Wait(.55);
                    step--;
                    continue;
                }
                waits=0;
                unchanged=signature==previous || signature==previousTwo?unchanged+1:0;
                previousTwo=previous;
                previous=signature;
                if(unchanged>=6) return "unchanged";
                await PlayPath(dir+id+".json",viewport,response.RootElement.GetProperty("action"));
            }
            File.WriteAllText(dir+id+".ack","received");
            await Wait(filming?1.15:1.6);
        }
        return "limit";
    }

    [HarmonyPostfix, HarmonyPatch(typeof(NMainMenu),"_Ready")]
    static async void StartFlowPilot(NMainMenu __instance) {
        string arm=PilotRoot+"arm";
        if(pilotBusy || busy || !File.Exists(arm)) return;
        await Wait(5);
        if(pilotBusy || busy || !File.Exists(arm) || File.Exists(PilotRoot+"stop") ||
           NGame.Instance.MainMenu!=__instance || SaveManager.Instance.CurrentProfileId!=2 ||
           File.Exists(Root+"teacher.arm") || File.Exists(Root+"whole.arm") || File.Exists(Jobs+"arm")) return;
        pilotBusy=true;
        string batch=PilotRoot+"batch-"+DateTime.UtcNow.Ticks+"/";
        try {
            Directory.CreateDirectory(batch);
            File.Move(arm,batch+"seeds");
            var plan=File.ReadAllLines(batch+"seeds");
            bool extended=plan.FirstOrDefault()=="#extended";
            foreach(var seed in plan.Skip(extended?1:0).Take(3)) {
                if(seed.Length<4 || seed.Length>20 || !seed.All(char.IsLetterOrDigit) ||
                   File.Exists(PilotRoot+"stop") || SaveManager.Instance.CurrentProfileId!=2 ||
                   NGame.Instance.MainMenu==null) break;
                busy=whole=true;
                unlocked=null;
                dir=batch+seed+"/";
                Directory.CreateDirectory(dir);
                var acts=new[]{"UNDERDOCKS","HIVE","GLORY"}.Select(x=>ModelDb.GetById<ActModel>(
                    new ModelId("ACT",x))).ToList();
                await NGame.Instance.Transition.FadeOut();
                active=await NGame.Instance.StartNewSingleplayerRun(ModelDb.Character<Ironclad>(),false,acts,
                    Array.Empty<ModifierModel>(),seed,GameMode.Standard,0,null);
                cursor=Tree.Root.GetVisibleRect().Size/2;
                filming=OS.GetEnvironment("STS2_FILM")=="1" && OS.GetEnvironment("STS2_LOCAL_PILOT")=="1";
                Task video=filming?RecordViewport(dir+"video/"):Task.CompletedTask;
                string reason;
                try {reason=await PilotRun(extended);}
                finally {filming=false;await video;}
                File.WriteAllText(dir+"ended",reason);
                if(NGame.Instance.MainMenu==null) await NGame.Instance.ReturnToMainMenu();
                await Wait(5);
                busy=whole=false;
            }
            File.WriteAllText(batch+"done","ok");
            if(OS.GetEnvironment("STS2_LOCAL_PILOT")=="1" && NGame.Instance.MainMenu!=null &&
               SaveManager.Instance.CurrentProfileId==2 && !File.Exists(PilotRoot+"stop"))
                Tree.Quit();
        } catch(Exception e) {
            GD.PrintErr(e.ToString());
            File.WriteAllText(batch+"error.log",e.ToString());
            if(whole && NGame.Instance.MainMenu==null) await NGame.Instance.ReturnToMainMenu();
        } finally {busy=whole=pilotBusy=false;RestoreAdvisor();}
    }
}
