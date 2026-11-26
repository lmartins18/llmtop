//! llmtop: a btop-style monitor for machines that run local LLMs.
//!
//! The screen runs where you are. Hardware numbers come from the machine you
//! point it at, read over your own `ssh` (or a local `sh` on Linux), and model
//! numbers come from the inference server's HTTP API.

mod app;
mod collect;
mod http;
mod model;
mod ui;

use std::io;
use std::process::exit;
use std::sync::mpsc::Receiver;
use std::time::Duration;

use ratatui::DefaultTerminal;
use ratatui::crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};

use app::App;

const DEFAULT_PROCS: &str = "llama-server|ollama|vllm|sglang|koboldcpp";

const USAGE: &str = "\
llmtop: watch a machine that runs a local LLM

usage: llmtop [HOST] [options]

  HOST              where to read the hardware from: an ssh destination
                    (a ~/.ssh/config alias, user@host, ...). Leave it out on
                    Linux to watch this machine.

  --llama URL       the inference server (default: http://HOST:8080)
  --api-key KEY     sent as a Bearer token; LLMTOP_API_KEY works too
  --proc PATTERN    regex for the server's process, whose launch flags show
                    under settings (default: llama-server|ollama|vllm|sglang|koboldcpp)
  --interval SECS   seconds between readings (default: 1)
  -h, --help        this text
  -V, --version     the version

keys: s settings, q quit";

struct Args {
    host: Option<String>,
    llama: Option<String>,
    api_key: Option<String>,
    procs: String,
    interval: f64,
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args {
        host: None,
        llama: None,
        api_key: std::env::var("LLMTOP_API_KEY").ok().filter(|k| !k.is_empty()),
        procs: DEFAULT_PROCS.into(),
        interval: 1.0,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                exit(0);
            }
            "-V" | "--version" => {
                println!("llmtop {}", env!("CARGO_PKG_VERSION"));
                exit(0);
            }
            "--llama" => args.llama = Some(value()?),
            "--api-key" => args.api_key = Some(value()?),
            "--proc" => args.procs = value()?,
            "--interval" => {
                args.interval = value()?
                    .parse()
                    .ok()
                    .filter(|s| (0.2..=60.0).contains(s))
                    .ok_or("--interval takes seconds between 0.2 and 60")?;
            }
            s if s.starts_with('-') => return Err(format!("unknown option {s}")),
            _ if args.host.is_none() => args.host = Some(arg.clone()),
            _ => return Err(format!("unexpected argument {arg}")),
        }
    }
    Ok(args)
}

fn main() {
    let args = parse_args().unwrap_or_else(|e| {
        eprintln!("llmtop: {e}\n\n{USAGE}");
        exit(2);
    });
    if args.host.is_none() && !cfg!(target_os = "linux") {
        eprintln!("llmtop: give it a machine to watch, e.g. `llmtop gpu-box`\n\n{USAGE}");
        exit(2);
    }

    let llama = args.llama.clone().unwrap_or_else(|| {
        let host = match &args.host {
            Some(h) => collect::ssh_hostname(h).unwrap_or_else(|| h.rsplit('@').next().unwrap_or(h).to_string()),
            None => "localhost".into(),
        };
        format!("http://{host}:8080")
    });
    let endpoint = http::Endpoint::parse(&llama).unwrap_or_else(|e| {
        eprintln!("llmtop: {e}");
        exit(2);
    });

    let target = args.host.clone().unwrap_or_else(|| "local".into());
    let collector = collect::start(args.host.as_deref(), args.interval, &args.procs).unwrap_or_else(|e| {
        eprintln!("llmtop: {e}");
        exit(1);
    });
    let mut app = App::new(target.clone(), endpoint.url.clone(), args.procs.clone());

    // Wait for the first reading before taking over the screen, so ssh can ask
    // for a password or a host-key confirmation in the normal terminal.
    loop {
        match collector.rx.recv() {
            Ok(collect::Msg::Lost(why)) => {
                eprintln!("llmtop: couldn't read {target}: {why}");
                exit(1);
            }
            Ok(msg @ collect::Msg::Sample(_)) => {
                app.on_host(msg);
                break;
            }
            Ok(msg) => app.on_host(msg),
            Err(_) => {
                eprintln!("llmtop: couldn't read {target}");
                exit(1);
            }
        }
    }
    let model_rx = model::start(endpoint, args.api_key, Duration::from_secs_f64(args.interval));

    let mut terminal = ratatui::init();
    let result = run(&mut terminal, &mut app, &collector.rx, &model_rx);
    ratatui::restore();
    drop(collector);
    if let Err(e) = result {
        eprintln!("llmtop: {e}");
        exit(1);
    }
}

fn run(
    terminal: &mut DefaultTerminal,
    app: &mut App,
    host_rx: &Receiver<collect::Msg>,
    model_rx: &Receiver<model::Snapshot>,
) -> io::Result<()> {
    loop {
        for msg in host_rx.try_iter() {
            app.on_host(msg);
        }
        for snap in model_rx.try_iter() {
            app.on_model(snap);
        }
        terminal.draw(|f| ui::draw(f, app))?;

        if !event::poll(Duration::from_millis(250))? {
            continue;
        }
        let Event::Key(key) = event::read()? else { continue };
        if key.kind != KeyEventKind::Press {
            continue;
        }
        match key.code {
            KeyCode::Char('q') | KeyCode::Esc => return Ok(()),
            KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => return Ok(()),
            KeyCode::Char('s') => app.show_settings = !app.show_settings,
            _ => {}
        }
    }
}
