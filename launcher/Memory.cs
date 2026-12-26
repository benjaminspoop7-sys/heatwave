// "Unlock extra VRAM", under Play: a setting of Windows' own graphics memory manager, for small cards.
//
// Windows gives a game less of the card than there is. Of the card's memory it takes off
//   VideoMemoryFragmentationBuffer  10 % of it, 512 MB at most
//   ProcessBudgetCapBuffer           5 % of it, 256 MB at most
// (both read from the registry as Windows starts; found in dxgmms2.sys, documented nowhere). With 4 and 2 an 8 GB
// card's most went from 7,378 to 7,657 MB (2026-12-26). For every game, and only after a restart: so it is off
// unless switched on here, what was there before is kept and put back, and Windows asks before each change.
using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using Microsoft.Win32;

namespace Heatwave
{

/// The two values in the registry. Null: not there, which is how Windows comes.
static class Reserve
{
    const string Place = @"SYSTEM\CurrentControlSet\Control\GraphicsDrivers\MemoryManager";
    static readonly string[] Names = { "VideoMemoryFragmentationBuffer", "ProcessBudgetCapBuffer" };
    static readonly int[] Usual = { 10, 5 };
    static readonly double[] Most = { 512, 256 };
    public static readonly int?[] Small = { 4, 2 };

    /// What Windows holds back of a card of so many MB.
    static double Held(double card, int?[] of) { return Names.Select((n, i) => Math.Min(Most[i], card * (of[i] ?? Usual[i]) / 100)).Sum(); }

    /// What a card of so many MB has more with Small than as Windows comes.
    public static int Gain(double card) { return (int)(Held(card, new int?[2]) - Held(card, Small)); }

    public static int?[] Read(RegistryKey root)
    {
        using (var key = root.OpenSubKey(Place))
            return Names.Select(n => key == null ? null : key.GetValue(n) as int?).ToArray();
    }

    /// Writes both; the key goes with its last value if nothing else is in it.
    public static void Write(RegistryKey root, int?[] to)
    {
        using (var key = root.CreateSubKey(Place))
            for (int i = 0; i < Names.Length; i++)
                if (to[i] == null) key.DeleteValue(Names[i], false);
                else key.SetValue(Names[i], to[i].Value, RegistryValueKind.DWord);
        bool empty;
        using (var key = root.OpenSubKey(Place)) empty = key.ValueCount == 0 && key.SubKeyCount == 0;
        if (empty) root.DeleteSubKey(Place, false);
    }

    /// "4,2"; a dash for one that is not there.
    public static string Text(int?[] of) { return string.Join(",", of.Select(v => v == null ? "-" : v.Value.ToString(CultureInfo.InvariantCulture))); }

    public static int?[] Parse(string text)
    {
        var parts = (text ?? "").Split(',');
        if (parts.Length != Names.Length) return null;
        var of = new int?[Names.Length];
        for (int i = 0; i < parts.Length; i++)
        {
            int n;
            if (parts[i] == "-") continue;
            if (!int.TryParse(parts[i], NumberStyles.None, CultureInfo.InvariantCulture, out n) || n > 100) return null;
            of[i] = n;
        }
        return of;
    }

    /// Whether this Windows has the settings: its memory manager names both.
    public static bool Known()
    {
        try
        {
            var bytes = File.ReadAllBytes(Path.Combine(Environment.SystemDirectory, @"drivers\dxgmms2.sys"));
            return Names.All(n => Holds(bytes, Encoding.Unicode.GetBytes(n)));
        }
        catch (Exception) { return false; }
    }

    static bool Holds(byte[] all, byte[] part)
    {
        for (int at = Array.IndexOf(all, part[0]); at >= 0 && at + part.Length <= all.Length; at = Array.IndexOf(all, part[0], at + 1))
        {
            int n = 1;
            while (n < part.Length && all[at + n] == part[n]) n++;
            if (n == part.Length) return true;
        }
        return false;
    }

    /// This program as the administrator's (--video-memory <values>): writes them and ends. 0: done.
    public static int Run(string values)
    {
        var to = Parse(values);
        if (to == null) return 2;
        try { using (var root = RegistryKey.OpenBaseKey(RegistryHive.LocalMachine, RegistryView.Registry64)) Write(root, to); return 0; }
        catch (Exception) { return 1; }
    }
}

sealed partial class Launcher
{
    [DllImport("kernel32.dll")]
    static extern ulong GetTickCount64();

    /// Under this many MB more the switch is not shown: from some 11 GB up the most Windows holds back stays the same.
    const int WorthIt = 100;

    static int?[] ReserveNow()
    {
        try { using (var root = RegistryKey.OpenBaseKey(RegistryHive.LocalMachine, RegistryView.Registry64)) return Reserve.Read(root); }
        catch (Exception) { return new int?[2]; }
    }

    static bool MemoryOn { get { return ReserveNow().SequenceEqual(Reserve.Small); } }

    /// Changed since Windows last started. (Shutting down does not start it anew with Windows' fast start-up on.)
    bool MemoryWaits
    {
        get
        {
            DateTime at;
            return DateTime.TryParse(own.Get("video_memory_changed"), CultureInfo.InvariantCulture, DateTimeStyles.RoundtripKind, out at)
                && at.ToUniversalTime() > DateTime.UtcNow.AddMilliseconds(-(double)GetTickCount64());
        }
    }

    static string MemoryGain { get { return "about " + Math.Round(Reserve.Gain(CardMemory * 1024) / 10.0) * 10 + " MB"; } }

    /// The switch under Play.
    void Memory()
    {
        var button = Find<Button>("Memory");
        button.Visibility = CardMemory > 0 && Reserve.Gain(CardMemory * 1024) >= WorthIt || MemoryOn ? Visibility.Visible : Visibility.Collapsed;
        bool on = MemoryOn;
        button.Tag = on ? "on" : null;
        // (The knob says on or off; the words, what that means.)
        Find<TextBlock>("MemorySays").Text = MemoryWaits ? "Restart your PC to finish"
            : on ? "Your games can use " + MemoryGain + " more" : "Click to give your games " + MemoryGain + " more";
        button.IsEnabled = !running && !copying;
    }

    /// What it does, and the button that does it.
    void AskMemory()
    {
        bool on = MemoryOn;
        Find<TextBlock>("AskHead").Text = on ? "Turn off extra VRAM?" : "Unlock extra VRAM";
        Find<TextBlock>("AskText").Text = on
            ? "This puts Windows' own setting back. Restart your PC afterwards."
            : "Windows never lets a game use all of your graphics card's memory. This lets games use " + MemoryGain
                + " more of it. That can mean fewer stutters, and objects that load sooner.";
        Find<TextBlock>("AskNote").Text = on ? ""
            : "\u2022  Experimental: on some PCs it may cause stutters instead\n\u2022  It is a Windows setting and counts for all games\n\u2022  Windows asks for permission, and the PC has to be restarted\n\u2022  You can turn it off here at any time. Do that before you remove Heatwave";
        Find<TextBlock>("AskNote").Visibility = on ? Visibility.Collapsed : Visibility.Visible;
        Find<Button>("AskYes").Content = on ? "Turn off" : "Turn on";
        // (Enter is Play's.)
        play.IsDefault = false;
        Find<Grid>("Ask").Visibility = Visibility.Visible;
    }

    void Asked()
    {
        Find<Grid>("Ask").Visibility = Visibility.Collapsed;
        play.IsDefault = true;
    }

    void SwitchMemory()
    {
        Asked();
        bool on = MemoryOn;
        var before = ReserveNow();
        if (!on && !Reserve.Known()) { Say("Not on this Windows", "It does not have this setting, so nothing was changed."); return; }
        var to = on ? Reserve.Parse(own.Get("video_memory_before")) ?? new int?[2] : Reserve.Small;
        if (!on) own.Set("video_memory_before", Reserve.Text(before));
        int code;
        try
        {
            using (var p = Process.Start(new ProcessStartInfo(Assembly.GetExecutingAssembly().Location, "--video-memory " + Reserve.Text(to)) { Verb = "runas", UseShellExecute = true }))
            {
                p.WaitForExit();
                code = p.ExitCode;
            }
        }
        catch (System.ComponentModel.Win32Exception) { Say("Nothing was changed", "Windows did not get your permission."); return; }
        if (code != 0 || !ReserveNow().SequenceEqual(to)) { Memory(); Say("That did not work", "Windows did not keep the setting."); return; }
        own.Set("video_memory_changed", DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture));
        if (on) own.Set("video_memory_before", null);
        Memory();
        Say(on ? "Off after a restart" : "On after a restart", "Restart the PC when it suits you: Restart, as Shut down may not be enough. Until then nothing changes.");
    }
}
}
