using System;
using System.Linq;
using System.IO;
using System.Collections.Generic;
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
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Events;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.Rewards;
using MegaCrit.Sts2.Core.Nodes.GodotExtensions;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Characters;
using MegaCrit.Sts2.Core.Unlocks;

namespace ReplayProbe;
static partial class MouseBatch {
    static bool whole;
    static UnlockState unlocked;
    [HarmonyPrefix,HarmonyPatch(typeof(CanvasItem),"GetGlobalMousePosition")]
    static bool PopupCursor(CanvasItem __instance,ref Vector2 __result) {
        if(!whole || events==null) return true;
        var type=__instance.GetType().Name;
        if(!type.StartsWith("NPotion") && !type.StartsWith("NRestSite") &&
           !type.StartsWith("NTreasure") && !type.StartsWith("NCardGrid")) return true;
        __result=__instance.GetCanvasTransform().AffineInverse()*cursor;
        return false;
    }
    [HarmonyPrefix,HarmonyPatch(typeof(SaveManager),"GenerateUnlockStateFromProgress")]
    static bool Pool(ref UnlockState __result) {
        if(!whole || unlocked==null) return true;
        __result=unlocked; return false;
    }
    [HarmonyPrefix,HarmonyPatch(typeof(SaveManager),"DeleteCurrentRun")]
    static bool ProtectRun()=>!whole;
    [HarmonyPrefix,HarmonyPatch(typeof(SaveManager),"SaveProgressFile")]
    static bool ProtectProgress()=>!whole;
    [HarmonyPrefix,HarmonyPatch(typeof(SaveManager),"SaveRunHistory")]
    static bool ProtectHistory()=>!whole;
    static IEnumerable<Control> All(Node root) {
        foreach(var node in root.GetChildren()) {
            if(node is CanvasItem item && !item.IsVisibleInTree()) continue;
            if(node is Control c) yield return c;
            foreach(var child in All(node)) yield return child;
        }
    }
    static Dictionary<string,Vector2> Snapshot() {
        var p=active.Players.Single();
        var st=CombatManager.Instance.DebugOnlyGetState();
        var pc=p.PlayerCombatState;
        var lines=new List<string>();
        var points=new Dictionary<string,Vector2>();
        void Add(string name,Vector2 v) {
            if(!Tree.Root.GetVisibleRect().HasPoint(v)) return;
            name=name.Replace(" ","_").Replace("\n","_");
            int i=0;string k=name;
            while(points.ContainsKey(k)) k=name+"_"+(++i);
            points[k]=v; lines.Add($"{k} {(int)v.X} {(int)v.Y}");
        }
        lines.Add($"state {active.TotalFloor} {active.CurrentRoom?.GetType().Name} {p.Creature.CurrentHp} {p.Gold} {st?.RoundNumber??0} {pc?.Energy??0} {p.Creature.Block}");
        if(File.Exists(dir+"protocol")) {
            lines[0]+=" deck="+string.Join(",",p.Deck.Cards.Select(c=>c.Id.Entry+"~"+c.CurrentUpgradeLevel));
            lines[0]+=" potions="+string.Join(",",p.PotionSlots.Select(v=>v?.Id.Entry??"-"));
        }
        if(st!=null && NCombatRoom.Instance!=null && pc!=null) {
            foreach(var e in st.Enemies) {
                var node=NCombatRoom.Instance.GetCreatureNode(e);
                if(node!=null) Add($"enemy:{e.CombatId}:{e.Monster.Id.Entry}:{e.CurrentHp}",Center(node.Hitbox));
            }
            int i=0;
            foreach(var card in pc.Hand.Cards) {
                var holder=NPlayerHand.Instance?.ActiveHolders.FirstOrDefault(h=>ReferenceEquals(h.CardModel,card));
                if(holder!=null) {
                    var v=Center(holder.Hitbox);v.Y=Math.Min(v.Y,Tree.Root.GetVisibleRect().Size.Y*.925f);
                    Add($"hand:{i}:{card.Id.Entry}",v);
                }
                i++;
            }
            Add("playzone",Tree.Root.GetVisibleRect().Size*new Vector2(.48f,.45f));
        }
        foreach(var c in All(Tree.Root)) {
            if(c is NClickableControl cc && !cc.IsEnabled) continue;
            var name=c.GetType().Name;
            if(c is NEventOptionButton option) name="event:"+option.Option?.TextKey;
            else if(c is NMapPoint map) name=$"map:{map.Point.coord.col},{map.Point.coord.row}";
            else if(c is NRewardButton rb) name="reward:"+rb.Reward?.GetType().Name;
            else if(c is NCardHolder h && h.CardModel!=null) name="card:"+h.CardModel.Id.Entry;
            else if(c is NClickableControl || name.StartsWith("NMerchant") || name.Contains("Treasure") ||
                name.Contains("GameOver") || name.Contains("Ftue") || name.Contains("Potion")) name+=":"+c.Name;
            else continue;
            Add(name,Center(c));
        }
        File.WriteAllLines(dir+"state.tmp",lines);
        File.Move(dir+"state.tmp",dir+"state",true);
        return points;
    }

    static async Task Whole(NMainMenu menu) {
        try {
            while(true) {
            await Wait(5);
            if(busy || SaveManager.Instance.CurrentProfileId!=2 || NGame.Instance.MainMenu!=menu || File.Exists(Root+"whole.stop") || !File.Exists(Root+"whole.arm")) return;
            dir=output=Root+"whole-"+DateTime.UtcNow.Ticks+"/";
            Directory.CreateDirectory(dir);
            File.Move(Root+"whole.arm",dir+"started");
            var key=File.ReadAllText(dir+"started").Trim();
            if(key.Length!=16 || !key.All(c=>"0123456789abcdef".Contains(c))) return;
            using var config=System.Text.Json.JsonDocument.Parse(File.ReadAllText(Root+key+".whole.save"));
            var job=config.RootElement;
            busy=whole=true;
            var save=JsonSerializationUtility.FromJson<SerializableRun>(job.GetProperty("template").GetRawText()).SaveData;
            unlocked=UnlockState.FromSerializable(save.Players[0].UnlockState);
            var acts=job.GetProperty("acts").EnumerateArray().Select(x=>ModelDb.GetById<ActModel>(new ModelId("ACT",x.GetString().Substring(4)))).ToList();
            await NGame.Instance.Transition.FadeOut();
            active=await NGame.Instance.StartNewSingleplayerRun(ModelDb.Character<Ironclad>(),false,acts,
                Array.Empty<ModifierModel>(),S(job,"seed"),GameMode.Standard,N(job,"asc"),null);
            await Wait(3);
            cursor=Tree.Root.GetVisibleRect().Size/2;
            int n=0;
            var until=DateTime.UtcNow.AddMinutes(150);
            while(DateTime.UtcNow<until && n<2000 && NGame.Instance.MainMenu==null && !File.Exists(Root+"whole.stop")) {
                Check();
                try {
                    var points=Snapshot();
                    if(File.Exists(dir+"request")) {
                        string id=(++n).ToString("D4");
                        File.Move(dir+"request",dir+id+".cmd");
                        var cmd=File.ReadAllText(dir+id+".cmd").Trim().Split(' ');
                        File.Copy(dir+"state",dir+id+".before");
                        Shot(id);
                        if(cmd[0]=="snap") { await Wait(.2);continue; }
                        if(cmd[0]=="finish") { File.WriteAllText(dir+"terminal",id); break; }
                        if(!points.ContainsKey(cmd[0]) || (cmd.Length>1 && !points.ContainsKey(cmd[1]))) {
                            Log("missing "+id);continue;
                        }
                        using(var stream=new StreamWriter(dir+id+".csv")) {
                            events=stream;
                            bool down=false;
                            try {
                                await Move(points[cmd[0]],false);
                                await Wait(.16);
                                Button(true);down=true;
                                await Wait(.11);
                                if(cmd.Length>1) await Move(points[cmd[1]],true);
                                await Wait(.16);
                                Button(false);down=false;
                                await Wait(.1);
                            } finally {events=null;if(down) Button(false);}
                        }
                        Log(id+" "+string.Join(" ",cmd));
                        await Wait(.95);
                        Snapshot();
                        File.WriteAllText(dir+"ack",id);
                    }
                } catch(Exception e) { Log(e.Message);await Wait(1); }
                await Wait(.22);
            }
            Log("finished");
            if(NGame.Instance.MainMenu==null) await NGame.Instance.ReturnToMainMenu();
            File.WriteAllText(dir+"returned","ok");
            for(int i=0;i<90 && !File.Exists(Root+"whole.arm") && !File.Exists(Root+"whole.stop");i++) await Wait(1);
            busy=whole=false;
            menu=NGame.Instance.MainMenu;
            if(menu==null || !File.Exists(Root+"whole.arm")) return;
            }
        } catch(Exception e) { if(output!=null) Log(e.ToString()); GD.PrintErr(e.ToString()); }
    }
}
