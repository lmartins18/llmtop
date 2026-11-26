//! Reads the watched machine's /proc and /sys through one long-lived shell.
//!
//! A small POSIX sh loop runs on the other end (over the user's own `ssh`, or a
//! local `sh` on Linux) and prints what it reads every interval, in sections
//! that start with an "@name" line. Nothing is installed there, and the loop
//! dies with the connection when llmtop exits.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;

pub struct HostInfo {
    pub hostname: String,
    pub kernel: String,
    pub cpu_model: String,
}

#[derive(Clone, Copy, Default)]
pub struct CpuTimes {
    pub busy: u64,
    pub total: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SensorKind {
    Temp,
    Fan,
    Pwm,
    Power,
}

pub struct Sensor {
    pub chip: String,
    pub label: String,
    pub kind: SensorKind,
    /// °C, rpm, percent or watts, depending on `kind`.
    pub value: f64,
}

#[derive(Default)]
pub struct Gpu {
    pub name: String,
    pub util: Option<f64>,
    pub vram_used: Option<u64>,
    pub vram_total: Option<u64>,
    pub temp: Option<f64>,
    pub fan_rpm: Option<f64>,
    pub fan_pct: Option<f64>,
    pub power: Option<f64>,
    pub core_mhz: Option<f64>,
    pub mem_mhz: Option<f64>,
}

pub struct Sample {
    /// The first entry is the all-CPU line, then one per core.
    pub cpus: Vec<CpuTimes>,
    pub mem_total: u64,
    pub mem_available: u64,
    pub swap_total: u64,
    pub swap_free: u64,
    pub load: [f64; 3],
    pub uptime: f64,
    pub sensors: Vec<Sensor>,
    pub gpus: Vec<Gpu>,
    /// Command lines of inference servers. Only scanned every few rounds, so
    /// `None` means "not looked at this time", not "none running".
    pub procs: Option<Vec<Vec<String>>>,
}

pub enum Msg {
    Info(HostInfo),
    Sample(Sample),
    Lost(String),
}

/// Kills the shell (and the ssh connection) when dropped.
pub struct Collector {
    child: Child,
    pub rx: Receiver<Msg>,
}

impl Drop for Collector {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub fn start(host: Option<&str>, interval: f64, procs: &str) -> Result<Collector, String> {
    let mut cmd = match host {
        Some(host) => {
            let mut c = Command::new("ssh");
            c.args(["-T", "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=3"]);
            c.args(["--", host, "sh", "-s"]);
            c
        }
        None => {
            let mut c = Command::new("sh");
            c.arg("-s");
            c
        }
    };
    // ssh asks for passwords and host-key confirmations on /dev/tty, so those
    // still work with the three pipes taken.
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("couldn't start {}: {e}", if host.is_some() { "ssh" } else { "sh" }))?;

    let mut stdin = child.stdin.take().unwrap();
    stdin
        .write_all(script(interval, procs).as_bytes())
        .map_err(|e| format!("couldn't send the reader script: {e}"))?;
    drop(stdin);

    let stderr_tail = Arc::new(Mutex::new(String::new()));
    let mut stderr = child.stderr.take().unwrap();
    let tail = Arc::clone(&stderr_tail);
    thread::spawn(move || {
        let mut chunk = [0u8; 1024];
        while let Ok(n) = stderr.read(&mut chunk) {
            if n == 0 {
                break;
            }
            let mut t = tail.lock().unwrap();
            t.push_str(&String::from_utf8_lossy(&chunk[..n]));
            if t.len() > 4096 {
                let cut = t.len() - 2048;
                let cut = (cut..t.len()).find(|&i| t.is_char_boundary(i)).unwrap_or(0);
                t.drain(..cut);
            }
        }
    });

    let stdout = child.stdout.take().unwrap();
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        read_loop(BufReader::new(stdout), &tx);
        let why = stderr_tail
            .lock()
            .unwrap()
            .lines()
            .rev()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("connection closed")
            .trim()
            .to_string();
        let _ = tx.send(Msg::Lost(why));
    });

    Ok(Collector { child, rx })
}

fn read_loop(reader: impl BufRead, tx: &Sender<Msg>) {
    let mut section = String::new();
    let mut lines: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for line in reader.lines() {
        let Ok(line) = line else { break };
        if let Some(name) = line.strip_prefix('@') {
            if name == "end" {
                let sample = parse_sample(&lines);
                lines.clear();
                if tx.send(Msg::Sample(sample)).is_err() {
                    return;
                }
            } else if section == "info" {
                send_info(&lines, tx);
            }
            section = name.to_string();
            continue;
        }
        lines.entry(section.clone()).or_default().push(line);
    }
}

fn send_info(lines: &BTreeMap<String, Vec<String>>, tx: &Sender<Msg>) {
    let info = lines.get("info").cloned().unwrap_or_default();
    let get = |i: usize| info.get(i).map(|s| s.trim().to_string()).unwrap_or_default();
    let _ = tx.send(Msg::Info(HostInfo { hostname: get(0), kernel: get(1), cpu_model: get(2) }));
}

/// The loop that runs on the watched machine. Every file is read with one
/// `grep -Hs . <globs>`, which prints "path:value" lines and stays quiet about
/// globs that match nothing, so the same script works on any box.
fn script(interval: f64, procs: &str) -> String {
    let hwmon = [
        "name", "temp*_input", "temp*_label", "fan*_input", "fan*_label", "pwm[0-9]",
        "power[0-9]_average", "power[0-9]_input",
    ]
    .map(|f| format!("/sys/class/hwmon/hwmon*/{f}"))
    .join(" ");
    let drm = [
        "vendor", "product_name", "gpu_busy_percent", "mem_info_vram_used", "mem_info_vram_total",
        "pp_dpm_sclk", "pp_dpm_mclk", "hwmon/hwmon*/name",
    ]
    .map(|f| format!("/sys/class/drm/card[0-9]/device/{f}"))
    .join(" ");
    let nvidia = "name,utilization.gpu,memory.used,memory.total,temperature.gpu,fan.speed,power.draw,clocks.sm,clocks.mem";
    let pat = format!("'{}'", procs.replace('\'', r"'\''"));
    format!(
        r#"pat={pat}
echo @info
uname -n
uname -r
grep -m1 -E '^(model name|Hardware|Model)' /proc/cpuinfo | cut -d: -f2-
nv=$(command -v nvidia-smi)
i=0
while :; do
  echo @stat
  grep '^cpu' /proc/stat
  echo @mem
  grep -E '^(MemTotal|MemAvailable|SwapTotal|SwapFree):' /proc/meminfo
  echo @load
  cat /proc/loadavg /proc/uptime
  echo @hwmon
  grep -Hs . {hwmon}
  echo @drm
  grep -Hs . {drm}
  if [ -n "$nv" ]; then
    echo @nvidia
    "$nv" --query-gpu={nvidia} --format=csv,noheader,nounits 2>/dev/null
  fi
  if [ $((i % 5)) -eq 0 ]; then
    echo @procs
    for f in $(grep -lsE "$pat" /proc/[0-9]*/cmdline); do
      tr '\0' '\037' 2>/dev/null <"$f" && echo
    done
  fi
  echo @end
  i=$((i + 1))
  sleep {interval}
done
"#
    )
}

fn parse_sample(lines: &BTreeMap<String, Vec<String>>) -> Sample {
    let get = |name: &str| lines.get(name).map(Vec::as_slice).unwrap_or(&[]);
    let (mem_total, mem_available, swap_total, swap_free) = parse_mem(get("mem"));
    let (load, uptime) = parse_load(get("load"));
    let hwmon = parse_paths(get("hwmon"), "/sys/class/hwmon/");
    let mut gpus = parse_drm(get("drm"), &hwmon);
    gpus.extend(get("nvidia").iter().filter_map(|l| parse_nvidia(l)));
    Sample {
        cpus: parse_stat(get("stat")),
        mem_total,
        mem_available,
        swap_total,
        swap_free,
        load,
        uptime,
        sensors: sensors(&hwmon),
        gpus,
        procs: lines.contains_key("procs").then(|| parse_procs(get("procs"))),
    }
}

fn parse_stat(lines: &[String]) -> Vec<CpuTimes> {
    lines
        .iter()
        .map(|l| {
            let f: Vec<u64> = l.split_whitespace().skip(1).filter_map(|v| v.parse().ok()).collect();
            let at = |i: usize| f.get(i).copied().unwrap_or(0);
            // user nice system idle iowait irq softirq steal (guest time is
            // already counted in user).
            let idle = at(3) + at(4);
            let busy = at(0) + at(1) + at(2) + at(5) + at(6) + at(7);
            CpuTimes { busy, total: busy + idle }
        })
        .collect()
}

fn parse_mem(lines: &[String]) -> (u64, u64, u64, u64) {
    let kb = |key: &str| {
        lines
            .iter()
            .find_map(|l| l.strip_prefix(key)?.split_whitespace().next()?.parse::<u64>().ok())
            .unwrap_or(0)
            * 1024
    };
    (kb("MemTotal:"), kb("MemAvailable:"), kb("SwapTotal:"), kb("SwapFree:"))
}

fn parse_load(lines: &[String]) -> ([f64; 3], f64) {
    let nums = |i: usize| -> Vec<f64> {
        lines
            .get(i)
            .map(|l| l.split_whitespace().filter_map(|v| v.parse().ok()).collect())
            .unwrap_or_default()
    };
    let load = nums(0);
    let up = nums(1);
    let at = |v: &[f64], i: usize| v.get(i).copied().unwrap_or(0.0);
    ([at(&load, 0), at(&load, 1), at(&load, 2)], at(&up, 0))
}

/// Groups "prefix<dir>/<file>:value" lines into dir -> file -> value, where dir
/// is the first path component after the prefix ("hwmon3", "card0").
fn parse_paths(lines: &[String], prefix: &str) -> BTreeMap<String, BTreeMap<String, String>> {
    let mut out: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    for line in lines {
        let Some(rest) = line.strip_prefix(prefix) else { continue };
        let Some((path, value)) = rest.split_once(':') else { continue };
        let Some((dir, file)) = path.split_once('/') else { continue };
        let entry = out.entry(dir.to_string()).or_default();
        // pp_dpm_* files have one line per clock level; keep the current one,
        // which ends with "*".
        if entry.contains_key(file) && !value.trim_end().ends_with('*') {
            continue;
        }
        entry.insert(file.to_string(), value.trim().to_string());
    }
    out
}

fn num(map: &BTreeMap<String, String>, key: &str) -> Option<f64> {
    map.get(key)?.parse().ok()
}

/// Sorts "hwmon10" after "hwmon9".
fn dir_order(dir: &str) -> (usize, u32) {
    let digits = dir.trim_start_matches(|c: char| !c.is_ascii_digit());
    (dir.len() - digits.len(), digits.parse().unwrap_or(0))
}

fn sensors(hwmon: &BTreeMap<String, BTreeMap<String, String>>) -> Vec<Sensor> {
    let mut dirs: Vec<_> = hwmon.iter().collect();
    dirs.sort_by_key(|(dir, _)| dir_order(dir));
    let mut out = Vec::new();
    for (dir, files) in dirs {
        let chip = files.get("name").cloned().unwrap_or_else(|| dir.clone());
        for (file, value) in files {
            let Ok(v) = value.parse::<f64>() else { continue };
            let (kind, n, value) = if let Some(n) = strip(file, "temp", "_input") {
                (SensorKind::Temp, n, v / 1000.0)
            } else if let Some(n) = strip(file, "fan", "_input") {
                (SensorKind::Fan, n, v)
            } else if let Some(n) = file.strip_prefix("pwm") {
                (SensorKind::Pwm, n, v / 255.0 * 100.0)
            } else if let Some(n) = strip(file, "power", "_average").or_else(|| strip(file, "power", "_input")) {
                (SensorKind::Power, n, v / 1e6)
            } else {
                continue;
            };
            // Unconnected temperature inputs read as -273 or 127 on some boards.
            if kind == SensorKind::Temp && !(0.0..125.0).contains(&value) {
                continue;
            }
            let base = file.split('_').next().unwrap_or(file);
            let label = files
                .get(&format!("{base}_label"))
                .cloned()
                .unwrap_or_else(|| format!("{}{n}", base.trim_end_matches(|c: char| c.is_ascii_digit())));
            out.push(Sensor { chip: chip.clone(), label, kind, value });
        }
    }
    out.sort_by_key(|s| s.kind);
    out
}

fn strip<'a>(file: &'a str, prefix: &str, suffix: &str) -> Option<&'a str> {
    file.strip_prefix(prefix)?.strip_suffix(suffix)
}

/// AMD cards through amdgpu's sysfs files. Other vendors' cards show up in
/// /sys/class/drm too but have none of these files, so they're skipped
/// (NVIDIA comes from nvidia-smi instead).
fn parse_drm(lines: &[String], hwmon: &BTreeMap<String, BTreeMap<String, String>>) -> Vec<Gpu> {
    let cards = parse_paths(lines, "/sys/class/drm/");
    let mut cards: Vec<_> = cards.into_iter().collect();
    cards.sort_by_key(|(card, _)| dir_order(card));
    let mhz = |v: Option<&String>| -> Option<f64> {
        let v = v?.to_lowercase();
        let digits: String = v.split(':').nth(1)?.trim().chars().take_while(|c| c.is_ascii_digit()).collect();
        digits.parse().ok()
    };
    let mut gpus = Vec::new();
    for (card, files) in cards {
        let util = num(&files, "device/gpu_busy_percent");
        let vram_total = num(&files, "device/mem_info_vram_total").map(|v| v as u64);
        if util.is_none() && vram_total.is_none() {
            continue;
        }
        // device/hwmon/hwmonN/name tells which hwmon directory is this card's.
        let sensors = files
            .keys()
            .find_map(|k| k.strip_prefix("device/hwmon/")?.strip_suffix("/name"))
            .and_then(|dir| hwmon.get(dir));
        let s = |key: &str| sensors.and_then(|m| num(m, key));
        let name = files
            .get("device/product_name")
            .filter(|n| !n.is_empty())
            .cloned()
            .unwrap_or_else(|| format!("AMD GPU ({card})"));
        gpus.push(Gpu {
            name,
            util,
            vram_used: num(&files, "device/mem_info_vram_used").map(|v| v as u64),
            vram_total,
            temp: s("temp1_input").map(|v| v / 1000.0),
            fan_rpm: s("fan1_input"),
            fan_pct: s("pwm1").map(|v| v / 255.0 * 100.0),
            power: s("power1_average").or_else(|| s("power1_input")).map(|v| v / 1e6),
            core_mhz: mhz(files.get("device/pp_dpm_sclk")),
            mem_mhz: mhz(files.get("device/pp_dpm_mclk")),
        });
    }
    gpus
}

fn parse_nvidia(line: &str) -> Option<Gpu> {
    let f: Vec<&str> = line.split(',').map(str::trim).collect();
    if f.len() < 9 {
        return None;
    }
    // Missing values come back as "[N/A]" or "[Not Supported]".
    let n = |i: usize| f[i].parse::<f64>().ok();
    let mib = |i: usize| n(i).map(|v| (v * 1024.0 * 1024.0) as u64);
    Some(Gpu {
        name: f[0].to_string(),
        util: n(1),
        vram_used: mib(2),
        vram_total: mib(3),
        temp: n(4),
        fan_rpm: None,
        fan_pct: n(5),
        power: n(6),
        core_mhz: n(7),
        mem_mhz: n(8),
    })
}

/// Arguments are separated by \x1f (the shell turned the NULs into that). The
/// grep that found the processes matches its own pattern, so it's dropped.
fn parse_procs(lines: &[String]) -> Vec<Vec<String>> {
    lines
        .iter()
        .map(|l| l.split('\x1f').filter(|a| !a.is_empty()).map(str::to_string).collect::<Vec<_>>())
        .filter(|argv| argv.first().is_some_and(|a| !a.ends_with("grep")))
        .collect()
}

/// The machine's address as ssh would connect to it, so `--llama` can default
/// to the same box.
pub fn ssh_hostname(host: &str) -> Option<String> {
    let out = Command::new("ssh").args(["-G", "--", host]).stderr(Stdio::null()).output().ok()?;
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .find_map(|l| l.strip_prefix("hostname ").map(str::to_string))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// One round of the script's output, as captured from an Intel box with an
    /// AMD card.
    pub const ROUND: &str = "@info
gpu-box
6.8.12-4-pve
 Intel(R) Core(TM) i7-8700 CPU @ 3.20GHz
@stat
cpu  4705 356 584 3699176 2300 0 120 0 0 0
cpu0 1393 280 300 924100 600 0 60 0 0 0
cpu1 1200 20 100 925000 500 0 20 0 0 0
@mem
MemTotal:       32768000 kB
MemAvailable:   20480000 kB
SwapTotal:       8388604 kB
SwapFree:        8000000 kB
@load
0.52 0.40 0.33 1/234 5678
93784.12 1100000.50
@hwmon
/sys/class/hwmon/hwmon0/name:acpitz
/sys/class/hwmon/hwmon0/temp1_input:27800
/sys/class/hwmon/hwmon2/name:coretemp
/sys/class/hwmon/hwmon2/temp1_input:54000
/sys/class/hwmon/hwmon2/temp1_label:Package id 0
/sys/class/hwmon/hwmon2/temp2_input:51000
/sys/class/hwmon/hwmon2/temp2_label:Core 0
/sys/class/hwmon/hwmon3/name:amdgpu
/sys/class/hwmon/hwmon3/temp1_input:61000
/sys/class/hwmon/hwmon3/temp1_label:edge
/sys/class/hwmon/hwmon3/fan1_input:1520
/sys/class/hwmon/hwmon3/pwm1:82
/sys/class/hwmon/hwmon3/power1_average:18250000
/sys/class/hwmon/hwmon10/name:dell_smm
/sys/class/hwmon/hwmon10/fan1_input:980
/sys/class/hwmon/hwmon10/fan1_label:Processor Fan
/sys/class/hwmon/hwmon10/temp1_input:-273000
@drm
/sys/class/drm/card0/device/vendor:0x8086
/sys/class/drm/card1/device/vendor:0x1002
/sys/class/drm/card1/device/gpu_busy_percent:37
/sys/class/drm/card1/device/mem_info_vram_used:2254857830
/sys/class/drm/card1/device/mem_info_vram_total:4294967296
/sys/class/drm/card1/device/pp_dpm_sclk:0: 214Mhz
/sys/class/drm/card1/device/pp_dpm_sclk:1: 1082Mhz *
/sys/class/drm/card1/device/pp_dpm_mclk:0: 300Mhz
/sys/class/drm/card1/device/pp_dpm_mclk:1: 1500Mhz *
/sys/class/drm/card1/device/hwmon/hwmon3/name:amdgpu
@procs
/usr/local/bin/llama-server\x1f-m\x1f/models/qwen.gguf\x1f-ngl\x1f12\x1f--parallel\x1f4\x1f--metrics
grep\x1f-lsaE\x1fllama-server
@end
";

    pub fn round() -> (HostInfo, Sample) {
        let (tx, rx) = mpsc::channel();
        read_loop(BufReader::new(ROUND.replace(r"\x1f", "\x1f").as_bytes()), &tx);
        let mut info = None;
        let mut sample = None;
        for msg in rx.try_iter() {
            match msg {
                Msg::Info(i) => info = Some(i),
                Msg::Sample(s) => sample = Some(s),
                Msg::Lost(_) => {}
            }
        }
        (info.unwrap(), sample.unwrap())
    }

    #[test]
    fn parses_a_round() {
        let (info, s) = round();
        assert_eq!(info.hostname, "gpu-box");
        assert_eq!(info.cpu_model, "Intel(R) Core(TM) i7-8700 CPU @ 3.20GHz");
        assert_eq!(s.cpus.len(), 3);
        assert_eq!(s.cpus[1].busy, 1393 + 280 + 300 + 60);
        assert_eq!(s.mem_total, 32768000 * 1024);
        assert_eq!(s.load, [0.52, 0.40, 0.33]);
        assert!((s.uptime - 93784.12).abs() < 1e-6);

        let gpu = &s.gpus[0];
        assert_eq!(s.gpus.len(), 1);
        assert_eq!(gpu.name, "AMD GPU (card1)");
        assert_eq!(gpu.util, Some(37.0));
        assert_eq!(gpu.temp, Some(61.0));
        assert_eq!(gpu.fan_rpm, Some(1520.0));
        assert_eq!(gpu.power, Some(18.25));
        assert_eq!(gpu.core_mhz, Some(1082.0));
        assert_eq!(gpu.mem_mhz, Some(1500.0));

        let labels: Vec<_> = s.sensors.iter().map(|x| format!("{} {}", x.chip, x.label)).collect();
        assert_eq!(
            labels,
            [
                "acpitz temp1",
                "coretemp Package id 0",
                "coretemp Core 0",
                "amdgpu edge",
                "amdgpu fan1",
                "dell_smm Processor Fan",
                "amdgpu pwm1",
                "amdgpu power1",
            ]
        );

        let procs = s.procs.unwrap();
        assert_eq!(procs.len(), 1);
        assert_eq!(procs[0][3], "-ngl");
    }

    #[test]
    fn parses_nvidia_smi() {
        let g = parse_nvidia("NVIDIA GeForce RTX 3090, 35, 1234, 24576, 61, [N/A], 123.45, 1395, 9751").unwrap();
        assert_eq!(g.util, Some(35.0));
        assert_eq!(g.vram_total, Some(24576 * 1024 * 1024));
        assert_eq!(g.fan_pct, None);
        assert_eq!(g.power, Some(123.45));
    }

    #[test]
    fn script_quotes_the_pattern() {
        assert!(script(1.0, "it's").starts_with(r"pat='it'\''s'"));
    }
}
