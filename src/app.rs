//! What the screen shows: the latest readings plus short histories for the
//! graphs, and the rates (CPU %, tokens/s) worked out between readings.

use std::collections::{HashMap, VecDeque};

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
    pub gen_rate: f64,
    pub gen_hist: History,
    pub show_settings: bool,
    /// slot id -> (task id, tokens decoded) at the previous model reading.
    slot_progress: HashMap<i64, (Option<i64>, u64)>,
    /// tokens_predicted_total at the previous reading, for servers without
    /// per-slot numbers.
    predicted_total: Option<f64>,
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
            show_settings: false,
            slot_progress: HashMap::new(),
            predicted_total: None,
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

        // Live generation speed. Slots give it directly (tokens decoded since
        // the last reading, restarting when a slot takes a new task); servers
        // without slots only bump their counter when a request finishes.
        let mut generated = 0u64;
        let mut seen = false;
        for slot in &snap.slots {
            let Some(decoded) = slot.decoded else { continue };
            seen = true;
            generated += match self.slot_progress.get(&slot.id) {
                Some(&(task, before)) if task == slot.task && decoded >= before => decoded - before,
                Some(_) => decoded,
                // First sight of the slot: its count so far isn't from this interval.
                None => 0,
            };
            self.slot_progress.insert(slot.id, (slot.task, decoded));
        }
        let total = snap.metric("tokens_predicted_total");
        if let (false, Some(now), Some(before)) = (seen, total, self.predicted_total) {
            generated = (now - before).max(0.0) as u64;
        }
        self.predicted_total = total;

        if dt > 0.0 {
            self.gen_rate = generated as f64 / dt;
            self.gen_hist.push(self.gen_rate);
        }
        self.model = snap;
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

    fn snap(at: Instant, task: i64, decoded: u64) -> Snapshot {
        Snapshot {
            at: Some(at),
            slots: vec![Slot { id: 0, busy: true, task: Some(task), decoded: Some(decoded) }],
            ..Default::default()
        }
    }

    #[test]
    fn generation_rate_follows_slots() {
        let t0 = Instant::now();
        let mut app = App::new("box".into(), "http://box:8080".into(), "llama-server".into());
        app.on_model(snap(t0, 1, 500));
        app.on_model(snap(t0 + Duration::from_secs(1), 1, 530));
        assert_eq!(app.gen_rate, 30.0);
        // A new task restarts the count.
        app.on_model(snap(t0 + Duration::from_secs(2), 2, 20));
        assert_eq!(app.gen_rate, 20.0);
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
