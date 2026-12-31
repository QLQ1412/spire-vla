using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using Godot;
using HarmonyLib;
using MegaCrit.Sts2.Core.Nodes.Screens.MainMenu;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.GodotExtensions;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Characters;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;

namespace ReplayProbe;
static partial class MouseBatch {
    // Controls may appear before the fade-in renders. Check the actual saved frame.
    static bool HasContent(Image image) {
        int visible=0;
        for(int y=0;y<18;y++) for(int x=0;x<32;x++) {
            var p=image.GetPixel((2*x+1)*image.GetWidth()/64,(2*y+1)*image.GetHeight()/36);
            if(Math.Max(p.R,Math.Max(p.G,p.B))>.1f && ++visible>=12) return true;
        }
        return false;
    }
    static bool PotionMenuVisible(Image image,Vector2 center) {
        // Chinese UI has bright Use text and a red Discard label below it.
        var viewport=Tree.Root.GetVisibleRect().Size;
        int light=0,red=0;
        for(int y=-20;y<20;y+=2) for(int x=-35;x<35;x+=2) {
            int u=(int)Math.Round((center.X/viewport.X+x/1920.0)*image.GetWidth());
            int v=(int)Math.Round((center.Y/viewport.Y+y/1080.0)*image.GetHeight());
            int w=(int)Math.Round((center.Y/viewport.Y+(y+93)/1080.0)*image.GetHeight());
            if(u<0 || u>=image.GetWidth() || v<0 || w>=image.GetHeight()) return false;
            var a=image.GetPixel(u,v);
            var b=image.GetPixel(u,w);
            if(Math.Min(a.R,Math.Min(a.G,a.B))>.63f) light++;
            if(b.R>.59f && b.G<.45f && b.B<.45f) red++;
        }
        return light>=60 && red>=63;
    }
    static ulong FrameSignature(Image image) {
        ulong hash=14695981039346656037UL;
        for(int y=0;y<18;y++) for(int x=0;x<32;x++) {
            var pixel=image.GetPixel((2*x+1)*image.GetWidth()/64,(2*y+1)*image.GetHeight()/36);
            hash=unchecked((hash^pixel.ToRgba32())*1099511628211UL);
        }
        return hash;
    }
    static async Task RecoverControl(string id,string key,Vector2 position) {
        string path=dir+id;
        var matches=All(Tree.Root).OfType<NClickableControl>().Where(c=>c.IsEnabled &&
            Center(c).DistanceTo(position)<1 && (key.StartsWith("map:") ?
            c.GetType().Name=="NMapPoint" : key==c.GetType().Name+":"+c.Name)).ToArray();
        if(matches.Length!=1) { File.WriteAllText(path+".reject","ambiguous");return; }
        File.WriteAllText(path+".recovering",key);
        try {
            matches[0].ForceClick();
            await Wait(1.2);
            File.WriteAllText(path+".recovery","dispatched");
        } catch(Exception e) {File.WriteAllText(path+".recovery",e.ToString());}
        File.WriteAllText(path+".reject","non-mouse recovery");
    }
    // A non-mouse recovery step is never acknowledged as a demonstration.
    static async Task RecoverRest(string folder,string id,int index,string expected) {
        try {
            var sync=RunManager.Instance.RestSiteSynchronizer;
            var choices=sync.GetLocalOptions().ToArray();
            if(index<0 || index>=choices.Length || choices[index].OptionId!=expected) {
                File.WriteAllText(folder+id+".recovery","stale");return;
            }
            var room=active.CurrentRoom;
            bool success=await sync.ChooseLocalOption(index);
            if(success && expected=="HEAL") {
                await Wait(3);
                if(busy && dir==folder && ReferenceEquals(room,active.CurrentRoom) &&
                    !File.Exists(Root+"teacher.stop") && SaveManager.Instance.CurrentProfileId==2 &&
                    !sync.GetLocalOptions().Any() &&
                    !MegaCrit.Sts2.Core.Nodes.Screens.Map.NMapScreen.Instance.IsTravelEnabled) {
                    var map=MegaCrit.Sts2.Core.Nodes.Screens.Map.NMapScreen.Instance;
                    map.SetTravelEnabled(true);
                    if(!map.IsOpen) map.Open(false);
                    File.WriteAllText(folder+id+".map-open","heal completed");
                    await Wait(.8);
                }
            }
            File.WriteAllText(folder+id+".recovery",success?"selected":"cancelled");
        } catch(Exception ex) { File.WriteAllText(folder+id+".recovery",ex.ToString()); }
    }
    static async Task<System.Collections.Generic.Dictionary<string,Vector2>> TeacherSnapshot() {
        for(int i=0;;i++) {
            try {return Snapshot();}
            catch(Exception e) when(i<12 && (e is IOException || e is UnauthorizedAccessException)) {
                await Wait(.08);
            }
        }
    }
    [HarmonyPostfix,HarmonyPatch(typeof(NMainMenu),"_Ready")]
    static async void StartTeacher(NMainMenu __instance) {
        if(busy || File.Exists(Root+"teacher.stop") || !File.Exists(Root+"teacher.arm")) return;
        await Wait(5);
        string pilot=null;
        string flag=Root+"teacher.active";
        try {
            if(busy || NGame.Instance.MainMenu!=__instance || SaveManager.Instance.CurrentProfileId!=2) return;
            var seeds=File.ReadAllLines(Root+"teacher.arm").Distinct().ToArray();
            bool verify=File.Exists(Root+"teacher.verify");
            bool act1=File.Exists(Root+"teacher.act1");
            File.Move(Root+"teacher.arm",Root+"plan-"+DateTime.UtcNow.Ticks+".txt");
            int stalls=0;
            long used=Directory.EnumerateFiles(Root,"*",SearchOption.AllDirectories).Sum(x=>new FileInfo(x).Length);
            bool compact=act1 && OS.GetEnvironment("STS2_LOCAL_TEACHER")=="1" && OS.GetEnvironment("STS2_COMPACT")=="1";
            bool mixed=compact && OS.GetEnvironment("STS2_MIXED")=="1";
            long budget=compact?49500000000L:45000000000L;
            foreach(var seed in seeds) {
                if(used>=budget) break;
                if(stalls>=3 || File.Exists(Root+"teacher.stop") || SaveManager.Instance.CurrentProfileId!=2 || NGame.Instance.MainMenu==null) break;
                if(seed.Length<4 || seed.Length>20 || !seed.All(char.IsLetterOrDigit)) break;
                string name="teacher-"+DateTime.UtcNow.Ticks;
                dir=pilot=Root+name+"/";
                Directory.CreateDirectory(dir);
                File.WriteAllText(dir+"started",seed);
                busy=whole=true;
                unlocked=null;
                File.WriteAllText(flag,name);
            var acts=new[]{"UNDERDOCKS","HIVE","GLORY"}.Select(x=>ModelDb.GetById<ActModel>(new ModelId("ACT",x))).ToList();
            await NGame.Instance.Transition.FadeOut();
            active=await NGame.Instance.StartNewSingleplayerRun(ModelDb.Character<Ironclad>(),false,acts,
                Array.Empty<ModifierModel>(),seed,GameMode.Standard,0,null);
            cursor=Tree.Root.GetVisibleRect().Size/2;
            File.WriteAllText(dir+"protocol","mouse-v2");
            if(compact) File.WriteAllText(dir+"compact","jpeg-92");
            if(mixed) File.WriteAllText(dir+"mixed","student-preview-v1");
            if(verify) File.WriteAllText(dir+"verify",DateTime.UtcNow.ToString("O"));
            int n=0;
            string previousAction=null;
            ulong? proceedFrame=null;
            int repeats=0;
            Task restRecovery=Task.CompletedTask;
            string reason="limit";
            var last=DateTime.UtcNow;
            var beat=last;
            var limit=last.AddMinutes(120);
            while(n<3000 && DateTime.UtcNow<limit && NGame.Instance.MainMenu==null) {
                if(act1 && active.TotalFloor>=18) {
                    reason="act1_complete";
                    await Wait(1);
                    Shot("act1-complete");
                    File.WriteAllText(dir+"act1.floor",active.TotalFloor.ToString());
                    break;
                }
                if(used>=budget) {reason="storage";break;}
                if(File.Exists(Root+"teacher.stop") || SaveManager.Instance.CurrentProfileId!=2) {reason="stop";break;}
                if(DateTime.UtcNow>beat) {
                    File.WriteAllText(flag,name);
                    beat=DateTime.UtcNow.AddSeconds(5);
                    if(All(Tree.Root).Any(c=>c.GetType().Name=="NGameOverScreen")) {
                        reason=active.Players.Single().Creature.CurrentHp<=0?"death":"gameover";
                        await Wait(2);
                        Shot("terminal");
                        File.WriteAllText(dir+"terminal.txt",string.Join("\n",seed,reason,
                            active.TotalFloor.ToString(),active.Players.Single().Creature.CurrentHp.ToString(),
                            active.CurrentRoom?.GetType().Name,"NGameOverScreen",DateTime.UtcNow.ToString("O")));
                        break;
                    }
                }
                if(verify && (DateTime.UtcNow-last).TotalSeconds>18 &&
                    (!File.Exists(dir+"blocked.png") || File.GetLastWriteTimeUtc(dir+"blocked.png")<last)) Shot("blocked");
                if((DateTime.UtcNow-last).TotalSeconds>(verify?1200:100)) {reason="stalled";Shot("stalled");break;}
                foreach(var file in Directory.GetFiles(dir,"*.req").OrderBy(x=>x)) {
                    string id=Path.GetFileNameWithoutExtension(file);
                    if(!id.All(char.IsDigit)) continue;
                    try {
                        File.Move(file,dir+id+".decision");
                        last=DateTime.UtcNow;
                        n++;
                    } catch(Exception e) {
                        File.AppendAllText(dir+"error.log",e+"\n");
                        if(File.Exists(file)) File.Move(file,dir+id+".failed");
                    }
                }
                try {Snapshot();}
                catch(UnauthorizedAccessException){await Wait(.08);continue;}
                catch(IOException){await Wait(.08);continue;}
                if(mixed && File.Exists(dir+"preview.request")) {
                    var token=File.ReadAllText(dir+"preview.request");
                    File.Delete(dir+"preview.request");
                    if(ulong.TryParse(token,out _) && token.All(char.IsDigit) &&
                       File.Exists(dir+token+".decision") && !File.Exists(dir+token+".cmd")) {
                        HideAdvisor();
                        await Wait(.3);
                        using var preview=Tree.Root.GetTexture().GetImage();
                        if(HasContent(preview) && preview.SaveJpg(dir+"preview.tmp.jpg",.92f)==Error.Ok) {
                            File.Move(dir+"preview.tmp.jpg",dir+"preview.jpg",true);
                            File.WriteAllText(dir+"preview.ready",token);
                        }
                    }
                    continue;
                }
                if(File.Exists(dir+"request")) {
                    string[] request;
                    try {request=File.ReadAllText(dir+"request").Trim().Split(' ');}
                    catch(IOException){await Wait(.08);continue;}
                    string id=request[0];
                    if(!id.All(char.IsDigit) || id.Length<1) throw new Exception("id");
                    try {File.Move(dir+"request",dir+id+".cmd");}
                    catch(IOException){await Wait(.08);continue;}
                    var cmd=request.Skip(1).ToArray();
                    if(cmd[0]=="finish") {reason="pilot";break;}
                    bool rest=cmd[0].StartsWith("NRestSiteButton:");
                    await Wait(rest?1.5:.65);
                    HideAdvisor();
                    await Wait(.14);
                    var points=await TeacherSnapshot();
                    if(cmd.Length==1 && cmd[0]=="scroll_shop_cards") {
                        var target=Tree.Root.GetVisibleRect().Size*new Vector2(.49f,.58f);
                        if(!File.Exists(dir+id+".helper") || active.CurrentRoom?.GetType().Name!="MerchantRoom" ||
                           !points.Keys.Any(k=>k.StartsWith("NConfirmButton:")) ||
                           points.Keys.Count(k=>k.StartsWith("card:"))<5) {
                            File.WriteAllText(dir+id+".reject","not a shop card grid");
                            continue;
                        }
                        File.WriteAllText(dir+id+".recovering","scroll shop card grid");
                        try {
                            Input.ParseInputEvent(new InputEventMouseMotion {
                                Position=target,GlobalPosition=target,Relative=target-cursor});
                            cursor=target;
                            await Wait(.15);
                            for(int scroll=0;scroll<3;scroll++) {
                                if(File.Exists(Root+"teacher.stop") || SaveManager.Instance.CurrentProfileId!=2 ||
                                   NGame.Instance.MainMenu!=null) break;
                                foreach(bool pressed in new[]{true,false})
                                    Input.ParseInputEvent(new InputEventMouseButton {
                                        Position=cursor,GlobalPosition=cursor,ButtonIndex=MouseButton.WheelDown,
                                        Pressed=pressed,Factor=1});
                                await Wait(.12);
                            }
                            await Wait(.6);
                            await TeacherSnapshot();
                        } finally {
                            File.WriteAllText(dir+id+".recovery","scroll only");
                            File.WriteAllText(dir+id+".reject","navigation only");
                        }
                        last=DateTime.UtcNow;
                        continue;
                    }
                    if(act1 && cmd[0].StartsWith("hand:")) {
                        string signature=File.ReadLines(dir+"state").First()+" "+string.Join(" ",cmd)+" "+
                            string.Join(" ",points.Keys.Where(k=>k.StartsWith("hand:")||k.StartsWith("enemy:")));
                        repeats=signature==previousAction?repeats+1:0;
                        previousAction=signature;
                        if(repeats>=3) {
                            File.WriteAllText(dir+id+".reject","unchanged state");
                            Shot("stalled");reason="stalled";break;
                        }
                    } else previousAction=null;
                    if(!cmd.All(k=>points.ContainsKey(k))) {
                        File.WriteAllText(dir+id+".reject","stale");
                        continue;
                    }
                    if(File.Exists(dir+id+".internal")) {
                        if(cmd.Length==1 && File.Exists(dir+id+".helper")
                            && File.ReadAllText(dir+id+".internal")==active.TotalFloor.ToString()
                            && (cmd[0].StartsWith("map:") || cmd[0].StartsWith("NProceedButton:")
                                || cmd[0].StartsWith("NTreasureRoomRelicHolder:") || cmd[0].StartsWith("NMerchantButton:"))) {
                            await RecoverControl(id,cmd[0],points[cmd[0]]);
                        } else File.WriteAllText(dir+id+".reject","invalid recovery");
                        continue;
                    }
                    if(rest && File.Exists(dir+id+".helper")) {
                        if(!restRecovery.IsCompleted || active.CurrentRoom?.GetType().Name!="RestSiteRoom"
                                || points.Keys.Any(k=>k.StartsWith("card:") || k.StartsWith("NProceedButton:"))) {
                            File.WriteAllText(dir+id+".reject","busy");continue;
                        }
                        var buttons=points.Keys.Where(k=>k.StartsWith("NRestSiteButton:")).ToArray();
                        int index=Array.IndexOf(buttons,cmd[0]);
                        var options=RunManager.Instance.RestSiteSynchronizer.GetLocalOptions().ToArray();
                        if(index>=0 && options.Length==buttons.Length) {
                            string option=options[index].OptionId;
                            File.WriteAllText(dir+id+".recovering",option);
                            restRecovery=RecoverRest(dir,id,index,option);
                            await Wait(1.2);
                            Shot(id+".result");
                            File.WriteAllText(dir+id+".reject","non-mouse recovery");
                            last=DateTime.UtcNow;
                            continue;
                        }
                        File.WriteAllText(dir+id+".reject","ambiguous");continue;
                    }
                    // Don't learn from black frames even if the UI responds to clicks.
                    // After waiting, resolve the targets again before executing the command.
                    bool staleFrame=false;
                    ulong capturedAt;
                    for(int attempt=0;;attempt++) {
                        capturedAt=Time.GetTicksUsec();
                        using var frame=Tree.Root.GetTexture().GetImage();
                        bool proceeding=cmd[0].StartsWith("NProceedButton:");
                        bool mapAfterProceed=cmd[0].StartsWith("map:") && proceedFrame.HasValue;
                        ulong signature=(proceeding || mapAfterProceed)?FrameSignature(frame):0UL;
                        bool duplicate=mapAfterProceed && signature==proceedFrame;
                        bool hiddenMenu=cmd[0]=="NPotionPopupButton:UseButton" &&
                            !PotionMenuVisible(frame,points[cmd[0]]);
                        bool visible=HasContent(frame) && !duplicate && !hiddenMenu;
                        if(visible || attempt>=12) {
                            if(!visible) File.WriteAllText(dir+id+".invalid-frame",duplicate?"stale map":
                                hiddenMenu?"potion menu hidden":"black after retries");
                            if(proceeding) proceedFrame=signature;
                            else if(!duplicate) proceedFrame=null;
                            if((compact?frame.SaveJpg(dir+id+".jpg",.92f):frame.SavePng(dir+id+".png"))!=Error.Ok)
                                throw new IOException(id);
                            break;
                        }
                        await Wait(.2);
                        points=await TeacherSnapshot();
                        if(!cmd.All(k=>points.ContainsKey(k)) || File.Exists(Root+"teacher.stop")) {
                            staleFrame=true;
                            break;
                        }
                    }
                    if(staleFrame) {
                        File.WriteAllText(dir+id+".reject","stale after fade");
                        continue;
                    }
                    File.Copy(dir+"state",dir+id+".state",true);
                    var size=Tree.Root.GetVisibleRect().Size;
                    File.WriteAllText(dir+id+".meta",FormattableString.Invariant($"{capturedAt} {size.X} {size.Y} {cursor.X} {cursor.Y}"));
                    used+=new FileInfo(dir+id+(compact?".jpg":".png")).Length+65536;
                        using(var stream=new StreamWriter(dir+id+".csv")) {
                            events=stream;
                            bool down=false;
                            try {
                                await Move(points[cmd[0]],false);
                                await Wait(.16);
                                Button(true);down=true;
                                await Wait(rest?.55:.11);
                                if(cmd.Length>1) await Move(points[cmd[1]],true);
                                await Wait(.16);
                                Button(false);down=false;
                                await Wait(.1);
                            } finally {events=null;if(down) Button(false);}
                        }
                    await Wait(rest?1.4:.7);
                    if(rest || cmd[0].StartsWith("NPotionPopup") || cmd[0].StartsWith("NTreasure"))
                        Shot(id+".result");
                    await TeacherSnapshot();
                    File.Copy(dir+"state",dir+id+".after",true);
                    File.WriteAllText(dir+id+".ack",Time.GetTicksUsec().ToString());
                    last=DateTime.UtcNow;
                }
                await Wait(.06);
            }
            File.Delete(flag);
            File.WriteAllText(dir+"ended",reason);
            stalls=reason=="stalled" && n<5?stalls+1:0;
            if(NGame.Instance.MainMenu==null) await NGame.Instance.ReturnToMainMenu();
            await Wait(6);
            busy=whole=false;
            if(reason=="stop" || (verify && (reason=="death" || reason=="gameover"))) break;
            }
            if(OS.GetEnvironment("STS2_LOCAL_TEACHER")=="1" && NGame.Instance.MainMenu!=null &&
               SaveManager.Instance.CurrentProfileId==2 && !File.Exists(Root+"teacher.stop"))
                Tree.Quit();
        } catch(Exception e) {
            if(pilot!=null) File.WriteAllText(pilot+"error.log",e.ToString());
            GD.PrintErr(e.ToString());
            if(whole && NGame.Instance.MainMenu==null) await NGame.Instance.ReturnToMainMenu();
            busy=whole=false;
        }
        finally {if(pilot!=null) {RestoreAdvisor();File.Delete(flag);}}
    }
}
