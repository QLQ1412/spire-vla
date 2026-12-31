using System;
using System.Linq;
using System.IO;
using MegaCrit.Sts2.Core.Commands;
using HarmonyLib;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Modding;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;

namespace ReplayProbe;

[ModInitializer(nameof(Initialize))]
public static class Probe
{
    static RunState active;
    const string Root = LocalPaths.Validation;
    const string Arm = Root + "first-fight.arm";
    public static void Initialize()
    {
        new Harmony("local.vla.replayprobe").PatchAll(typeof(Probe).Assembly);
        Console.WriteLine("[ReplayProbe] ready");
    }

    [HarmonyPatch(typeof(RunState), nameof(RunState.FromSerializable))]
    static class Restore
    {
        static void Prefix(SerializableRun __0, out bool __state)
        {
            __state = false;
            if (!File.Exists(Arm) || __0?.SerializableRng?.Seed != "CR72U7LADUH4" ||
                __0.GameMode != GameMode.Custom || __0.Ascension != 3 ||
                __0.CurrentActIndex != 0 || __0.Players.Count != 1 ||
                __0.Players[0].CharacterId.Entry != "IRONCLAD" ||
                __0.Players[0].Deck.Count != 11 || __0.VisitedMapCoords.Count != 2 ||
                __0.VisitedMapCoords[1].col != 2 || __0.VisitedMapCoords[1].row != 1 ||
                SaveManager.Instance.CurrentProfileId != 2) return;
            var rooms = __0.Acts[0].SerializableRooms;
            var ids = rooms.NormalEncounterIds;
            if (rooms.NormalEncountersVisited != 0 || ids.Count < 2 ||
                ids[0].Entry != "TOADPOLES_WEAK" || ids[1].Entry != "SLUDGE_SPINNER_WEAK") return;
            (ids[0], ids[1]) = (ids[1], ids[0]);
            __state = true;
            Console.WriteLine("[ReplayProbe] swapped first two encounters");
        }

        static void Postfix(bool __state, RunState __result)
        {
            if (__state) active = __result;
        }

        static void Finalizer(SerializableRun __0, bool __state)
        {
            if (!__state) return;
            var ids = __0.Acts[0].SerializableRooms.NormalEncounterIds;
            (ids[0], ids[1]) = (ids[1], ids[0]);
        }
    }

    [HarmonyPatch(typeof(CombatManager), nameof(CombatManager.SetUpCombat))]
    static class Observe
    {
        static void Postfix(CombatState __0)
        {
            if (active == null || !ReferenceEquals(active, __0.RunState)) return;
            Console.WriteLine("[ReplayProbe] enemies " + string.Join(",", __0.Enemies.Select(
                e => e.Monster.Id.Entry + "=" + e.CurrentHp)));
            active = null;
            try { Replay(__0); }
            catch (Exception ex) { Godot.GD.PrintErr(ex.ToString()); }
        }
    }

    static void Replay(CombatState state)
    {
        if (state.Enemies.Count != 1 || state.Enemies[0].Monster.Id.Entry != "SLUDGE_SPINNER") return;
        var dir = Root + "engine-" + DateTime.UtcNow.Ticks + "/";
        Directory.CreateDirectory(dir);
        File.Move(Arm, dir + "started");
        var tree = (Godot.SceneTree)Godot.Engine.GetMainLoop();
        var p = state.Players.Single();
        var enemy = state.Enemies[0];
        var steps = new (int s,int turn,int index,string hand,int mana,int hp,int block)[]{
            (27,1,1,"SDDSS",3,39,0),(29,1,1,"SDSS",2,39,5),(31,1,1,"SSS",1,39,10),
            (34,1,-1,"SS",0,33,10),(49,2,1,"BPDDS",3,33,0),(52,2,1,"BDDS",5,33,0),
            (54,2,1,"BDS",4,33,5),(56,2,0,"BS",3,33,10),(59,2,0,"S",1,27,10),
            (62,2,-1,"",0,21,10),(79,3,1,"SSSDD",3,21,0),(81,3,1,"SSDD",2,12,0),
            (83,3,0,"SDD",1,3,0)};
        int i = 0, ticks = 0;
        bool stable = false;
        void Wait(double seconds) => tree.CreateTimer(seconds).Timeout += Tick;
        void Save(string name)
        {
            using var img = tree.Root.GetTexture().GetImage();
            if (img.SavePng(dir + name + ".png") != Godot.Error.Ok) throw new IOException(name);
        }
        void Tick()
        {
            try
            {
                var m = CombatManager.Instance;
                int life = p.Creature.CurrentHp;
                if (++ticks > 50) throw new Exception("timeout at " + i);
                if (i == steps.Length)
                {
                    Save("result");
                    File.WriteAllText(dir+"result.txt",$"enemy={enemy.CurrentHp} hp={life} round={state.RoundNumber}");
                    return;
                }
                if (!ReferenceEquals(state,m.DebugOnlyGetState()) || SaveManager.Instance.CurrentProfileId != 2)
                    throw new Exception("combat changed");
                if (m.IsPaused || m.PlayerActionsDisabled || !m.IsPartOfPlayerTurn(p))
                { Wait(1); return; }
                var x = steps[i];
                var pc = p.PlayerCombatState;
                var cards = pc.Hand.Cards;
                string hand = string.Concat(cards.Select(c => c.Id.Entry switch {
                    "DEFEND_IRONCLAD"=>"D","STRIKE_IRONCLAD"=>"S","PRODUCTION"=>"P","BASH"=>"B",_=>"?"}));
                // The turn changes before shuffle and draw animations complete.
                if (x.s is 27 or 49 or 79 && state.RoundNumber == x.turn &&
                    hand.Length < x.hand.Length && x.hand.StartsWith(hand, StringComparison.Ordinal))
                { stable = false; Wait(1); return; }
                string row = $"{{\"s\":{x.s},\"turn\":{state.RoundNumber},\"hp\":{life},\"block\":{p.Creature.Block},\"enemy\":{enemy.CurrentHp},\"energy\":{pc.Energy},\"hand\":\"{hand}\",\"index\":{x.index}}}";
                if (state.RoundNumber != x.turn || hand != x.hand || enemy.CurrentHp != x.hp ||
                    life != (x.turn==3 ? 63 : 64) || pc.Energy != x.mana || p.Creature.Block != x.block)
                    throw new Exception("mismatch " + row);
                if (!stable && x.s is 27 or 49 or 79) { stable = true; Wait(1.5); return; }
                stable = false;
                Save(x.s.ToString());
                if (x.index < 0) PlayerCmd.EndTurn(p,false,null);
                else if (!cards[x.index].TryManualPlay(hand[x.index] is 'B' or 'S' ? enemy : null))
                    throw new Exception("refused " + row);
                File.AppendAllText(dir+"actions.jsonl",row+"\n");
                ++i;
                Wait(x.index < 0 || i == steps.Length ? 8 : 2);
            }
            catch(Exception e)
            {
                Godot.GD.PrintErr(e.ToString());
                try { File.WriteAllText(dir+"error.txt",e.ToString()); } catch(IOException) {}
            }
        }
        Wait(5);
    }
}
