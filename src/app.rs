//! What the screen shows: the latest readings plus short histories for the
//! graphs, and the rates (CPU %, tokens/s) worked out between readings.

use std::collections::{HashMap, VecDeque};
use std::time::Instant;

use crate::collect::{HostInfo, Msg, Sample};
use crate::model::Snapshot;

/// Enough points to fill a very wide terminal (two per cell).
const HISTORY: usize = 600;

#[derive(Default)]
pub struct History(VecDeque<f64>);

impl History {
    pub fn push(&mut self, v: f64) {
        if self.0.len() == HISTORY {
            self.0.pop_front();
        }
        self.0.push_back(v);
    }

    pub fn last(&self, n: usize) -> impl Iterator<Item = f64> + '_ {
        self.0.iter().skip(self.0.len().saturating_sub(n)).copied()
    }

    pub fn max(&self, n: usize) -> f64 {
        self.last(n).fold(0.0, f64::max)
    }

    pub fn extend(&mut self, v: Option<f64>) {
        if let Some(v) = v {
            self.push(v);
        }
    }

    pub fn mean(&self, n: usize) -> Option<f64> {
        let n = n.min(self.0.len());
        (n > 0).then(|| self.last(n).sum::<f64>() / n as f64)
    }
}

/// Work the server finished between two readings.
pub struct Finished {
    pub tokens: f64,
    pub speed: Option<f64>,
}

#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Phase {
    #[default]
    Idle,
    Prompt,
    Generating,
}

/// One slot as of the last reading.
#[derive(Default)]
struct SlotTrack {
    task: Option<i64>,
    decoded: u64,
    busy: bool,
    /// (time, tokens) at the first and latest readings since the current
    /// task started producing tokens, so its speed leaves the prompt out.
    first: Option<(Instant, u64)>,
    latest: Option<(Instant, u64)>,
}

impl SlotTrack {
    fn speed(&self) -> Option<f64> {
        let ((t0, d0), (t1, d1)) = (self.first?, self.latest?);
        let secs = t1.duration_since(t0).as_secs_f64();
        (secs > 0.0 && d1 > d0).then(|| (d1 - d0) as f64 / secs)
    }
}

pub struct App {
    /// What the user typed to pick the machine (ssh destination), or "local".
    pub target: String,
    pub llama_url: String,
    pub procs_pattern: String,
    pub info: Option<HostInfo>,
    pub host: Option<Sample>,
    /// Per-CPU busy percent from the last two readings; index 0 is all CPUs.
    pub cpu: Vec<f64>,
    pub cpu_hist: History,
    pub mem_hist: History,
    pub gpu_hist: Vec<History>,
    /// Inference server command lines from the last process scan.
    pub procs: Vec<Vec<String>>,
    pub lost: Option<String>,
    pub model: Snapshot,
    /// Tokens generated per second of wall-clock time, idle time included.
    pub gen_rate: f64,
    pub gen_hist: History,
    /// Generation and prompt speed of each finished request, idle time left out.
    pub gen_speeds: History,
    pub prompt_speeds: History,
    pub last_gen: Option<Finished>,
    pub last_prompt: Option<Finished>,
    /// Speed of the requests generating right now, from their first token.
    pub live_speed: Option<f64>,
    pub phase: Phase,
    pub last_active: Option<Instant>,
    pub show_settings: bool,
    slots: HashMap<i64, SlotTrack>,
    /// Counter values at the previous model reading.
    counters: HashMap<&'static str, f64>,
}

impl App {
    pub fn new(target: String, llama_url: String, procs_pattern: String) -> Self {
        Self {
            target,
            llama_url,
            procs_pattern,
            info: None,
            host: None,
            cpu: Vec::new(),
            cpu_hist: History::default(),
            mem_hist: History::default(),
            gpu_hist: Vec::new(),
            procs: Vec::new(),
            lost: None,
            model: Snapshot::default(),
            gen_rate: 0.0,
            gen_hist: History::default(),
            gen_speeds: History::default(),
            prompt_speeds: History::default(),
            last_gen: None,
            last_prompt: None,
            live_speed: None,
            phase: Phase::Idle,
            last_active: None,
            show_settings: false,
            slots: HashMap::new(),
            counters: HashMap::new(),
        }
    }

    pub fn on_host(&mut self, msg: Msg) {
        match msg {
            Msg::Info(info) => self.info = Some(info),
            Msg::Lost(why) => self.lost = Some(why),
            Msg::Sample(mut s) => {
                if let Some(prev) = &self.host {
                    self.cpu = s
                        .cpus
                        .iter()
                        .zip(&prev.cpus)
                        .map(|(now, before)| {
                            let total = now.total.saturating_sub(before.total);
                            let busy = now.busy.saturating_sub(before.busy);
                            if total == 0 { 0.0 } else { busy as f64 / total as f64 * 100.0 }
                        })
                        .collect();
                    self.cpu_hist.push(self.cpu.first().copied().unwrap_or(0.0));
                }
                if s.mem_total > 0 {
                    let used = s.mem_total.saturating_sub(s.mem_available);
                    self.mem_hist.push(used as f64 / s.mem_total as f64 * 100.0);
                }
                self.gpu_hist.resize_with(s.gpus.len(), History::default);
                for (hist, gpu) in self.gpu_hist.iter_mut().zip(&s.gpus) {
                    hist.push(gpu.util.unwrap_or(0.0));
                }
                if let Some(procs) = s.procs.take() {
                    self.procs = procs;
                }
                self.host = Some(s);
            }
        }
    }

    pub fn on_model(&mut self, snap: Snapshot) {
        let dt = match (self.model.at, snap.at) {
            (Some(a), Some(b)) => b.duration_since(a).as_secs_f64(),
            _ => 0.0,
        };
        let reply = self.finished(&snap, "tokens_predicted_total", "tokens_predicted_seconds_total", "predicted_tokens_seconds");
        let prompt = self.finished(&snap, "prompt_tokens_total", "prompt_seconds_total", "prompt_tokens_seconds");

        // Slots report the tokens each request has produced so far, so they
        // give both the clock-time rate and the speed while generating.
        // Servers without slots only bump their counter when a request ends.
        let at = snap.at.unwrap_or_else(Instant::now);
        let mut generated = 0u64;
        let mut seen = false;
        let mut live = None;
        let mut phase = Phase::Idle;
        let mut done = Vec::new();
        for slot in &snap.slots {
            let Some(decoded) = slot.decoded else { continue };
            seen = true;
            let first_sight = !self.slots.contains_key(&slot.id);
            let track = self.slots.entry(slot.id).or_default();
            let same_task = track.task == slot.task && decoded >= track.decoded;
            // On first sight the count so far isn't from this interval.
            generated += match (first_sight, same_task) {
                (true, _) => 0,
                (false, true) => decoded - track.decoded,
                (false, false) => decoded,
            };
            // The previous request ended: the slot went idle or took a new task.
            if !first_sight && (!same_task || (track.busy && !slot.busy)) {
                if let Some(speed) = track.speed() {
                    done.push(Finished { tokens: track.decoded as f64, speed: Some(speed) });
                }
                track.first = None;
                track.latest = None;
            }
            if slot.busy && decoded == 0 {
                phase = phase.max(Phase::Prompt);
            } else if slot.busy {
                phase = Phase::Generating;
                track.first.get_or_insert((at, decoded));
                track.latest = Some((at, decoded));
                if let Some(speed) = track.speed() {
                    *live.get_or_insert(0.0) += speed;
                }
            }
            track.task = slot.task;
            track.decoded = decoded;
            track.busy = slot.busy;
        }
        if let (false, Some(g)) = (seen, &reply) {
            generated = g.tokens as u64;
        }
        if dt > 0.0 {
            self.gen_rate = generated as f64 / dt;
            self.gen_hist.push(self.gen_rate);
        }
        if !seen && self.gen_rate > 0.0 {
            phase = Phase::Generating;
        }
        self.live_speed = live;
        self.phase = phase;
        if phase != Phase::Idle || reply.is_some() || prompt.is_some() {
            self.last_active = snap.at;
        }

        // Per-request speeds come from the server's counters when it has them,
        // which are exact, else from what the slots showed while generating.
        if snap.metric("tokens_predicted_total").is_none() {
            for d in done {
                self.gen_speeds.extend(d.speed);
                self.last_gen = Some(d);
            }
        }
        if let Some(g) = reply {
            self.gen_speeds.extend(g.speed);
            self.last_gen = Some(g);
        }
        if let Some(p) = prompt {
            self.prompt_speeds.extend(p.speed);
            self.last_prompt = Some(p);
        }
        self.model = snap;
    }

    /// What the server finished since the last reading, from its token and
    /// time counters, which only move when a request (or its prompt) is done.
    /// Falls back to the server's own average when it has no time counter.
    fn finished(&mut self, snap: &Snapshot, tokens: &'static str, seconds: &'static str, average: &str) -> Option<Finished> {
        let now_t = snap.metric(tokens);
        let now_s = snap.metric(seconds);
        let before_t = now_t.and_then(|v| self.counters.insert(tokens, v));
        let before_s = now_s.and_then(|v| self.counters.insert(seconds, v));
        // Nothing new, or a restart reset the counters.
        let d_tokens = now_t? - before_t?;
        if d_tokens <= 0.0 {
            return None;
        }
        let speed = match (now_s, before_s) {
            (Some(a), Some(b)) if a > b => Some(d_tokens / (a - b)),
            _ => snap.metric(average).filter(|v| *v > 0.0),
        };
        Some(Finished { tokens: d_tokens, speed })
    }

    /// The CPU package temperature, from whichever driver the machine has.
    pub fn cpu_temp(&self) -> Option<f64> {
        let host = self.host.as_ref()?;
        let temps = || host.sensors.iter().filter(|s| s.kind == crate::collect::SensorKind::Temp);
        for (chip, labels) in [
            ("coretemp", &["Package id 0"][..]),
            ("k10temp", &["Tctl", "Tdie"][..]),
            ("zenpower", &["Tctl", "Tdie"][..]),
            ("cpu_thermal", &[][..]),
            ("acpitz", &[][..]),
        ] {
            let mut on_chip = temps().filter(|s| s.chip == chip).peekable();
            if on_chip.peek().is_none() {
                continue;
            }
            let all: Vec<_> = on_chip.collect();
            let pick = labels.iter().find_map(|l| all.iter().find(|s| s.label == *l)).unwrap_or(&all[0]);
            return Some(pick.value);
        }
        None
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::model::Slot;
    use std::time::{Duration, Instant};

    fn snap(at: Instant, task: i64, decoded: u64, busy: bool) -> Snapshot {
        Snapshot {
            at: Some(at),
            slots: vec![Slot { id: 0, busy, task: Some(task), decoded: Some(decoded) }],
            ..Default::default()
        }
    }

    #[test]
    fn generation_rate_follows_slots() {
        let t0 = Instant::now();
        let s = |secs| t0 + Duration::from_secs(secs);
        let mut app = App::new("box".into(), "http://box:8080".into(), "llama-server".into());
        app.on_model(snap(t0, 1, 0, true));
        assert!(app.phase == Phase::Prompt);
        app.on_model(snap(s(1), 1, 10, true));
        assert!(app.phase == Phase::Generating);
        assert_eq!(app.live_speed, None);
        app.on_model(snap(s(2), 1, 40, true));
        assert_eq!((app.gen_rate, app.live_speed), (30.0, Some(30.0)));
        app.on_model(snap(s(3), 1, 60, true));
        assert_eq!(app.live_speed, Some(25.0));
        // A new task finishes the old one and restarts the count.
        app.on_model(snap(s(4), 2, 20, true));
        assert_eq!(app.gen_rate, 20.0);
        assert_eq!(app.gen_speeds.mean(20), Some(25.0));
        assert_eq!(app.last_gen.as_ref().unwrap().tokens, 60.0);
        app.on_model(snap(s(5), 2, 20, false));
        assert!(app.phase == Phase::Idle);
    }

    fn counters(at: Instant, tokens: f64, seconds: f64, prompt: f64, prompt_s: f64) -> Snapshot {
        let mut s = Snapshot { at: Some(at), ..Default::default() };
        for (k, v) in [
            ("llamacpp:tokens_predicted_total", tokens),
            ("llamacpp:tokens_predicted_seconds_total", seconds),
            ("llamacpp:prompt_tokens_total", prompt),
            ("llamacpp:prompt_seconds_total", prompt_s),
        ] {
            s.metrics.insert(k.into(), v);
        }
        s
    }

    #[test]
    fn request_speed_leaves_idle_time_out() {
        let t0 = Instant::now();
        let mut app = App::new("box".into(), String::new(), String::new());
        app.on_model(counters(t0, 1000.0, 40.0, 50000.0, 60.0));
        assert!(app.last_gen.is_none());
        // 300 tokens in 10 s of generating, finished somewhere in a 30 s gap.
        app.on_model(counters(t0 + Duration::from_secs(30), 1300.0, 50.0, 68000.0, 80.0));
        let g = app.last_gen.as_ref().unwrap();
        assert_eq!((g.tokens, g.speed), (300.0, Some(30.0)));
        assert_eq!(app.last_prompt.as_ref().unwrap().speed, Some(900.0));
        assert_eq!(app.gen_speeds.mean(20), Some(30.0));
        // Idle readings add no bars.
        app.on_model(counters(t0 + Duration::from_secs(31), 1300.0, 50.0, 68000.0, 80.0));
        assert_eq!(app.gen_speeds.mean(20), Some(30.0));
        assert_eq!(app.gen_rate, 0.0);
    }

    #[test]
    fn picks_the_cpu_package_temperature() {
        let (info, sample) = crate::collect::tests::round();
        let mut app = App::new("box".into(), String::new(), String::new());
        app.on_host(Msg::Info(info));
        app.on_host(Msg::Sample(sample));
        assert_eq!(app.cpu_temp(), Some(54.0));
    }
}
