//! Drawing: rounded boxes, braille graphs and block meters in the style of
//! btop, coloured with the Horizon palette.

use std::sync::OnceLock;

use ratatui::Frame;
use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Paragraph, Widget, Wrap};

use crate::app::{App, History, Phase};
use crate::collect::{Gpu, SensorKind};

type Rgb = (u8, u8, u8);

const FG: Rgb = (0xcb, 0xce, 0xd0);
const DIM: Rgb = (0x6c, 0x6f, 0x93);
const BORDER: Rgb = (0x47, 0x4a, 0x5e);
const FAINT: Rgb = (0x2e, 0x30, 0x3e);
const ACCENT: Rgb = (0xfa, 0xb7, 0x95);
const GREEN: Rgb = (0x29, 0xd3, 0x98);
const RED: Rgb = (0xe9, 0x56, 0x78);
const CYAN: Rgb = (0x59, 0xe1, 0xe3);
const PURPLE: Rgb = (0xb8, 0x77, 0xdb);
const YELLOW: Rgb = (0xfa, 0xc2, 0x9a);
const BLUE: Rgb = (0x26, 0xbb, 0xd9);

/// Bottom-to-top colours for graphs and left-to-right for meters.
const CPU_GRAD: [Rgb; 3] = [GREEN, ACCENT, RED];
const GPU_GRAD: [Rgb; 3] = [CYAN, PURPLE, RED];
const MEM_GRAD: [Rgb; 3] = [BLUE, PURPLE, RED];
const GEN_GRAD: [Rgb; 3] = [PURPLE, ACCENT, YELLOW];
const ACT_GRAD: [Rgb; 3] = [BLUE, PURPLE, ACCENT];

/// 24-bit colour when the terminal says it has it, else the nearest of the
/// 256-colour cube (macOS Terminal, older tmux).
fn color((r, g, b): Rgb) -> Color {
    static TRUECOLOR: OnceLock<bool> = OnceLock::new();
    let truecolor = *TRUECOLOR.get_or_init(|| {
        std::env::var("COLORTERM").is_ok_and(|v| v.contains("truecolor") || v.contains("24bit"))
    });
    if truecolor {
        return Color::Rgb(r, g, b);
    }
    let q = |v: u8| ((v as u16 * 5 + 127) / 255) as u8;
    Color::Indexed(16 + 36 * q(r) + 6 * q(g) + q(b))
}

fn gradient(stops: &[Rgb; 3], t: f64) -> Color {
    let mix = |a: Rgb, b: Rgb, t: f64| {
        let m = |x: u8, y: u8| (x as f64 + (y as f64 - x as f64) * t).round() as u8;
        (m(a.0, b.0), m(a.1, b.1), m(a.2, b.2))
    };
    let t = t.clamp(0.0, 1.0);
    color(if t < 0.5 { mix(stops[0], stops[1], t * 2.0) } else { mix(stops[1], stops[2], (t - 0.5) * 2.0) })
}

fn fg(s: impl Into<String>) -> Span<'static> {
    Span::styled(s.into(), Style::new().fg(color(FG)))
}

fn dim(s: impl Into<String>) -> Span<'static> {
    Span::styled(s.into(), Style::new().fg(color(DIM)))
}

fn tinted(s: impl Into<String>, c: Rgb) -> Span<'static> {
    Span::styled(s.into(), Style::new().fg(color(c)))
}

fn strong(s: impl Into<String>) -> Span<'static> {
    Span::styled(s.into(), Style::new().fg(color(ACCENT)).add_modifier(Modifier::BOLD))
}

/// Cuts or pads `s` to exactly `w` characters.
fn fit(s: &str, w: usize) -> String {
    let mut out: String = s.chars().take(w).collect();
    let len = out.chars().count();
    out.extend(std::iter::repeat_n(' ', w - len));
    out
}

fn panel<'a>(title: &str, right: Vec<Span<'a>>) -> Block<'a> {
    let mut right = right;
    if !right.is_empty() {
        right.insert(0, Span::raw(" "));
        right.push(Span::raw(" "));
    }
    Block::bordered()
        .border_type(BorderType::Rounded)
        .border_style(Style::new().fg(color(BORDER)))
        .title(Line::from(vec![Span::raw(" "), strong(title.to_string()), Span::raw(" ")]))
        .title_top(Line::from(right).right_aligned())
}

/// A filled area graph drawn with braille dots, two points per cell, newest
/// at the right edge.
struct Graph<'a> {
    values: Vec<f64>,
    max: f64,
    grad: &'a [Rgb; 3],
}

impl<'a> Graph<'a> {
    /// As much of `hist` as fits in `area`.
    fn over_time(hist: &History, area: Rect, max: f64, grad: &'a [Rgb; 3]) -> Self {
        Self { values: hist.last(area.width as usize * 2).collect(), max, grad }
    }

    /// One thin bar per point, one per cell, so neighbours stay apart, with
    /// `live` as the last bar.
    fn bars(hist: &History, live: Option<f64>, area: Rect, max: f64, grad: &'a [Rgb; 3]) -> Self {
        let n = (area.width as usize).saturating_sub(live.is_some() as usize);
        Self { values: hist.last(n).chain(live).flat_map(|v| [v, 0.0]).collect(), max, grad }
    }
}

impl Widget for Graph<'_> {
    fn render(self, area: Rect, buf: &mut Buffer) {
        if area.width == 0 || area.height == 0 || self.max <= 0.0 {
            return;
        }
        let points = area.width as usize * 2;
        let values = &self.values[self.values.len().saturating_sub(points)..];
        let offset = points - values.len();
        let dots = area.height as usize * 4;
        let height = |i: usize| -> usize {
            match i.checked_sub(offset).map(|i| values[i]) {
                // Anything above zero gets at least one dot so it shows.
                Some(v) if v > 0.0 => ((v / self.max * dots as f64).round() as usize).clamp(1, dots),
                _ => 0,
            }
        };
        // Braille dot bits for each row of a cell, bottom to top.
        const LEFT: [u32; 4] = [0x40, 0x04, 0x02, 0x01];
        const RIGHT: [u32; 4] = [0x80, 0x20, 0x10, 0x08];
        for cx in 0..area.width as usize {
            let (l, r) = (height(cx * 2), height(cx * 2 + 1));
            for row in 0..area.height as usize {
                let mut bits = 0;
                for k in 0..4 {
                    if l > row * 4 + k {
                        bits |= LEFT[k];
                    }
                    if r > row * 4 + k {
                        bits |= RIGHT[k];
                    }
                }
                if bits == 0 {
                    continue;
                }
                let pos = (area.x + cx as u16, area.bottom() - 1 - row as u16);
                if let Some(cell) = buf.cell_mut(pos) {
                    let t = (row as f64 + 0.5) / area.height as f64;
                    cell.set_char(char::from_u32(0x2800 + bits).unwrap_or(' '))
                        .set_fg(gradient(self.grad, t));
                }
            }
        }
    }
}

/// A row of ■ cells, filled from the left in gradient colours.
fn meter(width: usize, frac: f64, grad: &[Rgb; 3]) -> Vec<Span<'static>> {
    let filled = (frac.clamp(0.0, 1.0) * width as f64).round() as usize;
    (0..width)
        .map(|i| {
            let c = if i < filled { gradient(grad, i as f64 / width.max(1) as f64) } else { color(FAINT) };
            Span::styled("■", Style::new().fg(c))
        })
        .collect()
}

fn temp_color(c: f64) -> Rgb {
    if c < 60.0 {
        GREEN
    } else if c < 80.0 {
        ACCENT
    } else {
        RED
    }
}

fn bytes(b: u64) -> String {
    let gib = b as f64 / (1u64 << 30) as f64;
    if gib >= 1.0 { format!("{gib:.1}G") } else { format!("{:.0}M", b as f64 / (1u64 << 20) as f64) }
}

fn uptime(secs: f64) -> String {
    let m = (secs / 60.0) as u64;
    let (d, h, m) = (m / 1440, m / 60 % 24, m % 60);
    if d > 0 {
        format!("{d}d {h}h")
    } else if h > 0 {
        format!("{h}h {m}m")
    } else {
        format!("{m}m")
    }
}

fn count(n: f64) -> String {
    if n >= 1e9 {
        format!("{:.1}G", n / 1e9)
    } else if n >= 1e6 {
        format!("{:.1}M", n / 1e6)
    } else if n >= 1e4 {
        format!("{:.1}k", n / 1e3)
    } else {
        format!("{n:.0}")
    }
}

fn ago(secs: u64) -> String {
    match secs {
        0..60 => format!("{secs}s"),
        60..3600 => format!("{}m", secs / 60),
        _ => format!("{}h", secs / 3600),
    }
}

fn rate(r: f64) -> String {
    if r >= 100.0 { format!("{r:.0}") } else { format!("{r:.1}") }
}

/// Rounds a graph's top up to 1, 2 or 5 times a power of ten.
fn nice_max(v: f64) -> f64 {
    if v <= 0.0 {
        return 1.0;
    }
    let p = 10f64.powf(v.log10().floor());
    [1.0, 2.0, 5.0, 10.0].into_iter().map(|m| m * p).find(|&m| m >= v).unwrap_or(10.0 * p)
}

pub fn draw(f: &mut Frame, app: &App) {
    let [header, body] = Layout::vertical([Constraint::Length(1), Constraint::Fill(1)]).areas(f.area());
    draw_header(f, header, app);
    let [top, bottom] = Layout::vertical([Constraint::Percentage(45), Constraint::Fill(1)]).areas(body);
    draw_model(f, top, app);
    let [cpu, gpu, side] =
        Layout::horizontal([Constraint::Percentage(36), Constraint::Percentage(32), Constraint::Fill(1)]).areas(bottom);
    draw_cpu(f, cpu, app);
    draw_gpus(f, gpu, app);
    let [mem, sensors] = Layout::vertical([Constraint::Length(7), Constraint::Fill(1)]).areas(side);
    draw_mem(f, mem, app);
    draw_sensors(f, sensors, app);
}

fn draw_header(f: &mut Frame, area: Rect, app: &App) {
    let mut left = vec![strong(" llmtop  ")];
    match &app.info {
        Some(info) => {
            left.push(fg(info.hostname.clone()));
            left.push(dim(format!("  {}", info.kernel)));
        }
        None => left.push(fg(app.target.clone())),
    }
    if let Some(why) = &app.lost {
        left.push(tinted(format!("  connection lost: {why}"), RED));
    }
    let mut right = Vec::new();
    if let Some(h) = &app.host {
        right.push(dim("up "));
        right.push(fg(uptime(h.uptime)));
        right.push(dim("   load "));
        right.push(fg(format!("{:.2} {:.2} {:.2}", h.load[0], h.load[1], h.load[2])));
    }
    right.extend([dim("   "), strong("s"), dim(" settings  "), strong("q"), dim(" quit ")]);
    let right = Line::from(right);
    let [l, r] = Layout::horizontal([Constraint::Fill(1), Constraint::Length(right.width() as u16)]).areas(area);
    f.render_widget(Paragraph::new(Line::from(left)), l);
    f.render_widget(Paragraph::new(right), r);
}

fn draw_model(f: &mut Frame, area: Rect, app: &App) {
    let m = &app.model;
    let block = panel("model", vec![dim(app.llama_url.clone())]);
    let inner = block.inner(area);
    f.render_widget(block, area);
    if app.show_settings {
        draw_settings(f, inner, app);
        return;
    }

    let [graphs, info] = Layout::horizontal([Constraint::Fill(1), Constraint::Length(38)]).spacing(2).areas(inner);
    let [act_head, act, speed_head, speed] =
        Layout::vertical([Constraint::Length(1), Constraint::Fill(2), Constraint::Length(1), Constraint::Fill(3)])
            .areas(graphs);

    // Over time: tokens per second of the clock, so idle stretches sit at zero.
    let top = nice_max(app.gen_hist.max(act.width as usize * 2).max(10.0));
    let name = m.name.clone().unwrap_or_else(|| "no model".into());
    chart_head(f, act_head, vec![strong(name), dim("   over time")], top);
    f.render_widget(Graph::over_time(&app.gen_hist, act, top, &ACT_GRAD), act);

    // Per request: how fast each one generated, with the idle time left out.
    // The request in progress is the last bar and grows with it.
    let live = app.live_speed.filter(|_| app.phase == Phase::Generating);
    let top = nice_max(app.gen_speeds.max(speed.width as usize).max(live.unwrap_or(0.0)).max(10.0));
    let mut head = vec![dim("speed per request")];
    match (live, app.gen_speeds.last(1).next()) {
        (Some(v), _) => head.extend([dim("   now "), tinted(rate(v), GREEN), dim(" tok/s")]),
        (None, Some(v)) => head.extend([dim("   last "), fg(rate(v)), dim(" tok/s")]),
        _ => {}
    }
    chart_head(f, speed_head, head, top);
    if live.is_some() || app.gen_speeds.last(1).next().is_some() {
        f.render_widget(Graph::bars(&app.gen_speeds, live, speed, top, &GEN_GRAD), speed);
    } else {
        f.render_widget(Paragraph::new(dim("no finished requests yet")), speed);
    }

    let row = |label: &str, value: Vec<Span<'static>>| {
        let mut spans = vec![dim(fit(label, 12))];
        spans.extend(value);
        Line::from(spans)
    };
    let mut lines = Vec::new();
    let busy = m.slots.iter().filter(|s| s.busy).count();
    if let Some(err) = &m.error {
        lines.push(row("status", vec![tinted(err.clone(), RED)]));
    } else if m.at.is_none() {
        lines.push(row("status", vec![dim("connecting")]));
    } else if app.phase == Phase::Generating {
        let mut value = vec![tinted("generating", GREEN)];
        if let Some(v) = app.live_speed {
            value.extend([dim(" at "), fg(rate(v)), dim(" tok/s")]);
        }
        lines.push(row("status", value));
    } else if app.phase == Phase::Prompt {
        lines.push(row("status", vec![tinted("reading the prompt", ACCENT)]));
    } else {
        let mut idle = vec![fg("idle")];
        if let (Some(at), Some(active)) = (m.at, app.last_active) {
            idle.push(dim(format!(" for {}", ago(at.duration_since(active).as_secs()))));
        }
        lines.push(row("status", idle));
    }
    if !m.slots.is_empty() {
        let mut cells = Vec::new();
        for s in &m.slots {
            cells.push(tinted("■ ", if s.busy { GREEN } else { FAINT }));
        }
        cells.push(dim(format!("{busy}/{} busy", m.slots.len())));
        lines.push(row("slots", cells));
    }
    if let Some(ctx) = m.ctx {
        lines.push(row("context", vec![fg(count(ctx as f64)), dim(" tokens")]));
    }
    let finished = |label: &str, f: &Option<crate::app::Finished>| {
        f.as_ref().map(|f| {
            let mut value = vec![fg(count(f.tokens)), dim(" tokens")];
            if let Some(speed) = f.speed {
                value.extend([dim(" at "), fg(rate(speed)), dim(" tok/s")]);
            }
            row(label, value)
        })
    };
    lines.extend(finished("last reply", &app.last_gen));
    lines.extend(finished("last prompt", &app.last_prompt));
    if let Some(v) = app.gen_speeds.mean(20) {
        lines.push(row("avg gen", vec![fg(rate(v)), dim(" tok/s")]));
    }
    if let Some(v) = app.prompt_speeds.mean(20) {
        lines.push(row("avg prompt", vec![fg(rate(v)), dim(" tok/s")]));
    }
    let metric = |name: &str| m.metric(name);
    if let (Some(run), Some(wait)) = (metric("requests_processing"), metric("requests_deferred")) {
        lines.push(row("requests", vec![fg(format!("{run:.0}")), dim(" running  "), fg(format!("{wait:.0}")), dim(" queued")]));
    }
    if let Some(v) = metric("tokens_predicted_total") {
        lines.push(row("generated", vec![fg(count(v)), dim(" tokens")]));
    }
    if let Some(v) = metric("prompt_tokens_total") {
        lines.push(row("read", vec![fg(count(v)), dim(" prompt tokens")]));
    }
    if let Some(v) = metric("kv_cache_usage_ratio") {
        let mut value = meter(12, v, &CPU_GRAD);
        value.push(fg(format!(" {:.0}%", v * 100.0)));
        lines.push(row("kv cache", value));
    }
    if m.at.is_some() && m.error.is_none() && !m.metrics_enabled {
        lines.push(Line::from(dim("start the server with --metrics for per-request speed")));
    }
    f.render_widget(Paragraph::new(lines).wrap(Wrap { trim: true }), info);
}

/// A chart's title line, with its scale at the right.
fn chart_head(f: &mut Frame, area: Rect, title: Vec<Span<'static>>, top: f64) {
    let scale = format!("{top:.0} tok/s ");
    let [l, r] = Layout::horizontal([Constraint::Fill(1), Constraint::Length(scale.len() as u16)]).areas(area);
    f.render_widget(Paragraph::new(Line::from(title)), l);
    f.render_widget(Paragraph::new(dim(scale)), r);
}

/// Pairs "--flag value" arguments so each setting sits on one line.
fn flag_lines(argv: &[String]) -> Vec<Line<'static>> {
    let program = argv[0].rsplit('/').next().unwrap_or(&argv[0]).to_string();
    let mut lines = vec![Line::from(strong(program))];
    let mut i = 1;
    while i < argv.len() {
        let arg = &argv[i];
        let next = argv.get(i + 1);
        let takes_value = arg.starts_with('-')
            && next.is_some_and(|n| !n.starts_with('-') || n.parse::<f64>().is_ok());
        if takes_value {
            lines.push(Line::from(vec![dim(fit(arg, 18)), fg(next.unwrap().clone())]));
            i += 2;
        } else {
            lines.push(Line::from(fg(arg.clone())));
            i += 1;
        }
    }
    lines
}

fn draw_settings(f: &mut Frame, area: Rect, app: &App) {
    let [left, right] = Layout::horizontal([Constraint::Fill(3), Constraint::Fill(2)]).spacing(3).areas(area);

    let mut flags = vec![Line::from(dim("launch flags")), Line::default()];
    if app.procs.is_empty() {
        flags.push(Line::from(fg(format!("no process matching '{}' on {}", app.procs_pattern, app.target))));
        flags.push(Line::from(dim("pick one with --proc NAME")));
    }
    for argv in &app.procs {
        flags.extend(flag_lines(argv));
        flags.push(Line::default());
    }
    f.render_widget(Paragraph::new(flags), left);

    let mut server = vec![Line::from(dim("server settings")), Line::default()];
    if app.model.settings.is_empty() {
        server.push(Line::from(fg("none reported")));
    }
    for (k, v) in &app.model.settings {
        server.push(Line::from(vec![dim(fit(k, 18)), fg(v.clone())]));
    }
    f.render_widget(Paragraph::new(server), right);
}

/// "Intel(R) Core(TM) i7-8700 CPU @ 3.20GHz" -> "Intel Core i7-8700".
fn short_cpu(model: &str) -> String {
    let model = model.split(" @ ").next().unwrap_or(model);
    let model = model.replace("(R)", "").replace("(TM)", "").replace(" CPU", "");
    let words: Vec<&str> = model.split_whitespace().filter(|w| !w.ends_with("-Core") && *w != "Processor").collect();
    words.join(" ")
}

fn draw_cpu(f: &mut Frame, area: Rect, app: &App) {
    let mut title = Vec::new();
    if let Some(info) = &app.info {
        title.push(dim(short_cpu(&info.cpu_model)));
    }
    if let Some(t) = app.cpu_temp() {
        title.push(tinted(format!("  {t:.0}°C"), temp_color(t)));
    }
    let block = panel("cpu", title);
    let inner = block.inner(area);
    f.render_widget(block, area);

    let cores = app.cpu.get(1..).unwrap_or(&[]);
    let col = 16u16;
    let cols = (inner.width / col).max(1) as usize;
    let rows = (cores.len().div_ceil(cols) as u16).min(inner.height / 2);
    let [head, plot, grid] =
        Layout::vertical([Constraint::Length(1), Constraint::Fill(1), Constraint::Length(rows)]).areas(inner);

    let total = app.cpu.first().copied().unwrap_or(0.0);
    let mut spans = vec![dim("total ")];
    spans.extend(meter((head.width as usize).saturating_sub(30).min(20), total / 100.0, &CPU_GRAD));
    spans.push(fg(format!(" {total:>3.0}%")));
    if let Some(h) = &app.host {
        spans.push(dim("   load "));
        spans.push(fg(format!("{:.2}", h.load[0])));
    }
    f.render_widget(Paragraph::new(Line::from(spans)), head);
    f.render_widget(Graph::over_time(&app.cpu_hist, plot, 100.0, &CPU_GRAD), plot);

    let mut lines = vec![Vec::new(); rows as usize];
    for (i, pct) in cores.iter().enumerate().take(rows as usize * cols) {
        let line = &mut lines[i / cols];
        line.push(dim(fit(&format!("C{i}"), 4)));
        line.extend(meter(6, pct / 100.0, &CPU_GRAD));
        line.push(fg(format!("{pct:>4.0}% ")));
    }
    f.render_widget(Paragraph::new(lines.into_iter().map(Line::from).collect::<Vec<_>>()), grid);
}

fn draw_gpus(f: &mut Frame, area: Rect, app: &App) {
    let gpus = app.host.as_ref().map(|h| h.gpus.as_slice()).unwrap_or(&[]);
    if gpus.is_empty() {
        let block = panel("gpu", vec![]);
        let inner = block.inner(area);
        f.render_widget(block, area);
        f.render_widget(Paragraph::new(dim("no GPU found")), inner);
        return;
    }
    let areas = Layout::vertical(vec![Constraint::Fill(1); gpus.len()]).split(area);
    for (i, (gpu, area)) in gpus.iter().zip(areas.iter()).enumerate() {
        let title = if gpus.len() > 1 { format!("gpu{i}") } else { "gpu".into() };
        draw_gpu(f, *area, &title, gpu, &app.gpu_hist[i]);
    }
}

fn draw_gpu(f: &mut Frame, area: Rect, title: &str, gpu: &Gpu, hist: &History) {
    let block = panel(title, vec![dim(gpu.name.clone())]);
    let inner = block.inner(area);
    f.render_widget(block, area);
    let [head, plot, details] =
        Layout::vertical([Constraint::Length(1), Constraint::Fill(1), Constraint::Length(3)]).areas(inner);
    let width = (inner.width as usize).saturating_sub(18).min(20);

    let util = gpu.util.unwrap_or(0.0);
    let mut spans = vec![dim("util ")];
    spans.extend(meter(width, util / 100.0, &GPU_GRAD));
    spans.push(fg(format!(" {util:>3.0}%")));
    f.render_widget(Paragraph::new(Line::from(spans)), head);
    f.render_widget(Graph::over_time(hist, plot, 100.0, &GPU_GRAD), plot);

    let mut lines = Vec::new();
    if let (Some(used), Some(total)) = (gpu.vram_used, gpu.vram_total) {
        let mut spans = vec![dim("vram ")];
        spans.extend(meter(width, used as f64 / total.max(1) as f64, &GPU_GRAD));
        spans.push(fg(format!(" {}/{}", bytes(used), bytes(total))));
        lines.push(Line::from(spans));
    }
    let mut spans = Vec::new();
    if let Some(t) = gpu.temp {
        spans.extend([dim("temp "), tinted(format!("{t:.0}°C   "), temp_color(t))]);
    }
    if let Some(rpm) = gpu.fan_rpm {
        spans.extend([dim("fan "), fg(format!("{rpm:.0} rpm "))]);
    }
    if let Some(pct) = gpu.fan_pct {
        spans.push(fg(format!("{pct:.0}%")));
    }
    lines.push(Line::from(spans));
    let mut spans = Vec::new();
    if let Some(w) = gpu.power {
        spans.extend([dim("power "), fg(format!("{w:.1} W   "))]);
    }
    if let Some(mhz) = gpu.core_mhz {
        spans.extend([dim("core "), fg(format!("{mhz:.0} MHz   "))]);
    }
    if let Some(mhz) = gpu.mem_mhz {
        spans.extend([dim("mem "), fg(format!("{mhz:.0} MHz"))]);
    }
    lines.push(Line::from(spans));
    f.render_widget(Paragraph::new(lines), details);
}

fn draw_mem(f: &mut Frame, area: Rect, app: &App) {
    let Some(h) = &app.host else { return };
    let block = panel("mem", vec![dim(bytes(h.mem_total))]);
    let inner = block.inner(area);
    f.render_widget(block, area);
    let [ram, swap, plot] =
        Layout::vertical([Constraint::Length(1), Constraint::Length(1), Constraint::Fill(1)]).areas(inner);
    let width = (inner.width as usize).saturating_sub(18).min(20);

    let used = h.mem_total.saturating_sub(h.mem_available);
    let line = |label: &str, used: u64, total: u64| {
        let frac = if total == 0 { 0.0 } else { used as f64 / total as f64 };
        let mut spans = vec![dim(fit(label, 5))];
        spans.extend(meter(width, frac, &MEM_GRAD));
        spans.push(fg(format!(" {:>6} {:>3.0}%", bytes(used), frac * 100.0)));
        Line::from(spans)
    };
    f.render_widget(Paragraph::new(line("ram", used, h.mem_total)), ram);
    f.render_widget(Paragraph::new(line("swap", h.swap_total.saturating_sub(h.swap_free), h.swap_total)), swap);
    f.render_widget(Graph::over_time(&app.mem_hist, plot, 100.0, &MEM_GRAD), plot);
}

fn draw_sensors(f: &mut Frame, area: Rect, app: &App) {
    let block = panel("sensors", vec![]);
    let inner = block.inner(area);
    f.render_widget(block, area);
    let sensors = app.host.as_ref().map(|h| h.sensors.as_slice()).unwrap_or(&[]);
    if sensors.is_empty() {
        f.render_widget(Paragraph::new(dim("no sensors found")), inner);
        return;
    }
    let label_w = (inner.width as usize).saturating_sub(10 + 9);
    let room = inner.height as usize;
    let shown = if sensors.len() > room { room.saturating_sub(1) } else { sensors.len() };
    let mut lines: Vec<Line> = sensors[..shown]
        .iter()
        .map(|s| {
            let value = match s.kind {
                SensorKind::Temp => tinted(format!("{:>7.0}°C", s.value), temp_color(s.value)),
                SensorKind::Fan => fg(format!("{:>5.0} rpm", s.value)),
                SensorKind::Pwm => fg(format!("{:>8.0}%", s.value)),
                SensorKind::Power => fg(format!("{:>7.1} W", s.value)),
            };
            Line::from(vec![dim(fit(&s.chip, 10)), fg(fit(&s.label, label_w)), value])
        })
        .collect();
    if shown < sensors.len() {
        lines.push(Line::from(dim(format!("+{} more", sensors.len() - shown))));
    }
    f.render_widget(Paragraph::new(lines), inner);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collect::Msg;
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    fn app() -> App {
        let (info, first) = crate::collect::tests::round();
        let (_, second) = crate::collect::tests::round();
        let mut app = App::new("gpu-box".into(), "http://10.0.0.5:8080".into(), "llama-server".into());
        app.on_host(Msg::Info(info));
        app.on_host(Msg::Sample(first));
        app.on_host(Msg::Sample(second));
        for i in 0..200 {
            app.cpu_hist.push(((i as f64) / 9.0).sin().abs() * 70.0);
            app.mem_hist.push(40.0 + (i % 7) as f64);
            app.gpu_hist[0].push(((i as f64) / 5.0).cos().abs() * 90.0);
            app.gen_hist.push(if i % 50 < 35 { 28.0 + (i % 6) as f64 } else { 0.0 });
        }
        for i in 0..60 {
            app.gen_speeds.push(26.0 + ((i * 7) % 9) as f64);
            app.prompt_speeds.push(800.0 + ((i * 13) % 70) as f64);
        }
        app.last_gen = Some(crate::app::Finished { tokens: 412.0, speed: Some(31.2) });
        app.last_prompt = Some(crate::app::Finished { tokens: 18200.0, speed: Some(830.0) });
        app.model = crate::model::tests::snapshot();
        app.gen_rate = 31.7;
        app.live_speed = Some(33.4);
        app.phase = Phase::Generating;
        app
    }

    fn render(app: &App, w: u16, h: u16) -> String {
        let mut term = Terminal::new(TestBackend::new(w, h)).unwrap();
        term.draw(|f| draw(f, app)).unwrap();
        let buf = term.backend().buffer();
        (0..h)
            .map(|y| (0..w).map(|x| buf[(x, y)].symbol().to_string()).collect::<String>() + "\n")
            .collect()
    }

    #[test]
    fn draws_at_any_size() {
        let mut app = app();
        for (w, h) in [(1, 1), (20, 8), (80, 24), (120, 40), (240, 70)] {
            render(&app, w, h);
            app.show_settings = !app.show_settings;
            render(&app, w, h);
        }
    }

    /// `cargo test screenshot -- --ignored` draws the sample screen above into
    /// docs/screenshot.svg, in the real colours. Runs of one style on a row
    /// become one text element, pinned to the cell grid with textLength.
    #[test]
    #[ignore]
    fn screenshot() {
        // SAFETY: this test runs alone (--ignored), before any colour is made.
        unsafe { std::env::set_var("COLORTERM", "truecolor") };
        let app = app();
        let (w, h) = (140u16, 40u16);
        let mut term = Terminal::new(TestBackend::new(w, h)).unwrap();
        term.draw(|f| draw(f, &app)).unwrap();
        let buf = term.backend().buffer();
        let (cw, ch, pad, bg) = (8.4, 17.0, 14.0, "#1c1e26");
        let hex = |c: Color, fallback: &str| match c {
            Color::Rgb(r, g, b) => format!("#{r:02x}{g:02x}{b:02x}"),
            _ => fallback.to_string(),
        };
        let escape = |s: &str| s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;");
        let (width, height) = (w as f64 * cw + pad * 2.0, h as f64 * ch + pad * 2.0);
        let mut svg = format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" xml:space=\"preserve\" width=\"{width:.0}\" height=\"{height:.0}\" \
             viewBox=\"0 0 {width:.0} {height:.0}\" font-family=\"JetBrains Mono, Menlo, Consolas, monospace\" font-size=\"14\">\n\
             <rect width=\"100%\" height=\"100%\" rx=\"10\" fill=\"{bg}\"/>\n"
        );
        for y in 0..h {
            let mut x = 0;
            while x < w {
                let first = &buf[(x, y)];
                let mut end = x + 1;
                while end < w && buf[(end, y)].fg == first.fg && buf[(end, y)].bg == first.bg && buf[(end, y)].modifier == first.modifier {
                    end += 1;
                }
                let run: String = (x..end).map(|i| buf[(i, y)].symbol()).collect();
                let (px, py, width) = (pad + x as f64 * cw, pad + y as f64 * ch, (end - x) as f64 * cw);
                if !matches!(first.bg, Color::Reset) {
                    svg += &format!("<rect x=\"{px:.1}\" y=\"{py:.1}\" width=\"{width:.1}\" height=\"{ch}\" fill=\"{}\"/>\n", hex(first.bg, bg));
                }
                if !run.trim().is_empty() {
                    // One x per glyph, so a fallback font for the braille can't shift the row.
                    let xs: Vec<String> = (x..end).map(|i| format!("{:.1}", pad + i as f64 * cw)).collect();
                    let bold = if first.modifier.contains(Modifier::BOLD) { " font-weight=\"bold\"" } else { "" };
                    svg += &format!(
                        "<text x=\"{}\" y=\"{:.1}\" fill=\"{}\"{bold}>{}</text>\n",
                        xs.join(" "),
                        py + ch - 4.5,
                        hex(first.fg, "#cbced0"),
                        escape(&run)
                    );
                }
                x = end;
            }
        }
        svg += "</svg>\n";
        std::fs::create_dir_all("docs").unwrap();
        std::fs::write("docs/screenshot.svg", svg).unwrap();
    }

    /// `cargo test preview -- --nocapture --ignored` prints the screen.
    #[test]
    #[ignore]
    fn preview() {
        let mut app = app();
        println!("{}", render(&app, 150, 42));
        app.show_settings = true;
        println!("{}", render(&app, 150, 42));
    }

    #[test]
    fn shortens_cpu_names() {
        assert_eq!(short_cpu("Intel(R) Core(TM) i7-8700 CPU @ 3.20GHz"), "Intel Core i7-8700");
        assert_eq!(short_cpu("AMD Ryzen 9 5950X 16-Core Processor"), "AMD Ryzen 9 5950X");
    }

    #[test]
    fn rounds_scales() {
        assert_eq!(nice_max(31.7), 50.0);
        assert_eq!(nice_max(10.0), 10.0);
        assert_eq!(nice_max(120.0), 200.0);
    }
}
