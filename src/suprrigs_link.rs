//! Link to a SuprRigs master: the fleet dashboard a farm runs on one of its rigs.
//!
//! Without `--allow-master-control` the miner only reports (a background thread in this process).
//! With `--allow-master-control`, this process becomes a lightweight supervisor that owns the
//! SuprRigs link and runs the miner itself as a child process: "stop" ends the child cleanly via
//! SIGINT, "start" launches it again with the same options (or a master-supplied Keryx job), and
//! the rig stays visible to the master while stopped or idle.

use std::ffi::OsString;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use keryx_miner::runtime_stats::{self, ConnectionState};
use suprrigs_agent::nvml;
use suprrigs_agent::{Config, Source};
use suprrigs_proto::msg::{Action, Card, CardTune, Hello, Job, Telemetry};

/// Set for the miner child started by a supervisor: `ADDR/TOKEN` of the supervisor's local port.
const CHILD_ENV: &str = "KERYX_SUPRRIGS_SUPERVISOR";

const MINER_NAME: &str = "keryx-miner-supr";
const ALGO_NAME: &str = "keryx";
const CLOSING: &str = "the miner on this rig is being ended";

/// Exit code used on non-Unix when the miner needs to restart into a new model lineup.
const LINEUP_RESTART_CODE: i32 = 75;

pub struct Options {
    pub host: Option<String>,
    pub discover: bool,
    pub control: bool,
    pub relearn: bool,
}

pub fn is_child() -> bool {
    std::env::var_os(CHILD_ENV).is_some()
}

fn config(o: &Options) -> Config {
    Config {
        host: o.host.clone(),
        discover: o.discover,
        allow_control: o.control,
        relearn: o.relearn,
        state_dir: Config::default_state_dir(),
    }
}

fn hello() -> Hello {
    Hello {
        hostname: suprrigs_agent::hw::hostname(),
        miner: MINER_NAME.into(),
        miner_version: env!("CARGO_PKG_VERSION").into(),
        instance: format!("pid {}", std::process::id()),
        ..Default::default()
    }
}

/// Extract ONLY the worker suffix after the last dot in `--mining-address`.
/// Never leaks a payout wallet address to SuprRigs.
pub fn extract_worker(mining_address: Option<&str>) -> String {
    let Some(raw) = mining_address else { return String::new() };
    raw.trim()
        .rsplit_once('.')
        .map(|(_, w)| w.trim().to_string())
        .filter(|w| !w.is_empty())
        .unwrap_or_default()
}

/// Reduce a pool/node endpoint to `host:port` (strip scheme, credentials, trailing slash).
fn sanitize_pool(endpoint: &str) -> String {
    endpoint
        .rsplit("://")
        .next()
        .unwrap_or("")
        .rsplit('@')
        .next()
        .unwrap_or("")
        .trim_end_matches('/')
        .to_string()
}

/// Parse worker labels like `#0 (NVIDIA GeForce RTX 5070 Ti)` or
/// `#0 (AMD Radeon RX 7900 XTX (gfx1100))` into `(sales_name, chip_code)`.
fn parse_device_label(label: &str) -> (String, String) {
    let trimmed = label.trim().trim_end_matches(':').trim();
    let without_idx = if let Some(rest) = trimmed.strip_prefix('#') {
        rest.trim_start_matches(|c: char| c.is_ascii_digit()).trim()
    } else {
        trimmed
    };
    let unwrapped = without_idx
        .strip_prefix('(')
        .and_then(|s| s.strip_suffix(')'))
        .unwrap_or(without_idx)
        .trim();
    if let Some((n, c)) = unwrapped.rsplit_once(" (") {
        if let Some(code) = c.strip_suffix(')') {
            return (n.trim().to_string(), code.trim().to_string());
        }
    }
    (unwrapped.to_string(), String::new())
}

fn infer_vendor(name: &str, code: &str, backend: &str) -> String {
    if backend.eq_ignore_ascii_case("metal") || name.contains("Apple") {
        "Apple".into()
    } else if name.contains("Radeon")
        || name.contains("AMD")
        || name.contains("Instinct")
        || name.starts_with("gfx")
        || code.starts_with("gfx")
    {
        "AMD".into()
    } else if name.contains("Intel") {
        "Intel".into()
    } else if name.eq_ignore_ascii_case("CPU") {
        "CPU".into()
    } else {
        "NVIDIA".into()
    }
}

/// Short PCI bus id (`bb:dd.f`) for a worker device index, so `suprrigs_agent::hw::enrich_cards`
/// can enrich NVIDIA (NVML) and AMD (sysfs hwmon) readings accurately.
fn pci_bus_for_device(index: u32, backend: &str) -> String {
    #[cfg(feature = "pom-cuda")]
    if backend.eq_ignore_ascii_case("cuda") {
        if let Some(full) = keryx_miner::gpu_map::cuda_pci_bus_id(index) {
            if let Some((_, short)) = full.split_once(':') {
                return short.to_ascii_lowercase();
            }
            return full.to_ascii_lowercase();
        }
    }
    #[cfg(feature = "pom-opencl")]
    if backend.eq_ignore_ascii_case("opencl") {
        if let Some(short) = keryx_miner::pom_opencl::worker_pci_bus(index as usize) {
            return short.to_ascii_lowercase();
        }
    }
    let _ = (index, backend);
    String::new()
}

/// Build a SuprRigs `Telemetry` frame from `runtime_stats::snapshot()`.
pub fn telemetry(worker: &str) -> Telemetry {
    let snap = runtime_stats::snapshot();
    let pool = sanitize_pool(&snap.endpoint);
    let active = !snap.mining.preparing
        && (snap.mining.total_hashrate_hs > 0.0 || snap.connection == ConnectionState::Connected);
    let state = if snap.mining.inference_paused {
        "inference"
    } else if snap.mining.preparing {
        "starting"
    } else {
        match snap.connection {
            ConnectionState::Connected => "mining",
            ConnectionState::Connecting | ConnectionState::Failover => "connecting",
            ConnectionState::Offline => "starting",
        }
    };

    let cards: Vec<Card> = snap
        .mining
        .devices
        .iter()
        .map(|d| {
            let (name, code) = parse_device_label(&d.label);
            let vendor = infer_vendor(&name, &code, &d.backend);
            let bus = pci_bus_for_device(d.index, &d.backend);
            Card {
                index: d.index,
                bus,
                name,
                code,
                vendor,
                algo: ALGO_NAME.into(),
                hashrate: d.hashrate_hs,
                accepted: d.accepted,
                rejected: d.rejected,
                temp: d.temp_c.map(|v| v as f64),
                hotspot: d.hotspot_c.map(|v| v as f64),
                fan: d.fan_pct.map(|v| v as f64),
                power: d.power_w,
                core_mhz: d.core_mhz,
                mem_mhz: d.mem_mhz,
                vram_used_mb: d.vram_used_mb,
                vram_total_mb: d.vram_total_mb,
                ..Default::default()
            }
        })
        .collect();

    let hashrate = if cards.is_empty() {
        snap.mining.total_hashrate_hs
    } else {
        cards.iter().map(|c| c.hashrate).sum()
    };

    Telemetry {
        active,
        state: state.into(),
        algo: ALGO_NAME.into(),
        pool,
        worker: worker.to_string(),
        uptime_s: snap.uptime_secs,
        hashrate,
        accepted: snap.shares.accepted,
        rejected: snap.shares.rejected(),
        stale: snap.shares.stale,
        last_share_s: snap.shares.last_accepted_age_secs,
        pool_ping_ms: snap.connection_latency_ms.map(|v| v.min(u32::MAX as u64) as u32),
        cards,
        ..Default::default()
    }
}

struct Direct {
    worker: String,
}

impl Source for Direct {
    fn hello(&self) -> Hello {
        hello()
    }
    fn telemetry(&self) -> Telemetry {
        telemetry(&self.worker)
    }
    fn command(&self, _: &Action) -> Result<String, String> {
        Err("this miner runs without --allow-master-control".into())
    }
    fn log(&self, line: &str) {
        log::info!("[SuprRigs] {line}");
    }
}

/// Start the report-only SuprRigs link inside the mining process.
pub fn start(o: &Options, worker: String) {
    let mut cfg = config(o);
    cfg.allow_control = false;
    suprrigs_agent::spawn(cfg, Arc::new(Direct { worker }));
}

/// In a miner child started by the supervisor: stream telemetry to the supervisor every 2 seconds.
/// When the supervisor exits, stop the child cleanly so nothing mines unsupervised.
pub fn start_child(worker: String) {
    let Some(v) = std::env::var(CHILD_ENV).ok() else { return };
    let Some((addr, token)) = v.split_once('/').map(|(a, t)| (a.to_string(), t.to_string())) else { return };
    // A service manager signals the whole process group; the supervisor alone stops the child via
    // SIGINT so cards are released cleanly, and if the supervisor disappears this thread ends us.
    #[cfg(unix)]
    unsafe {
        libc::signal(libc::SIGTERM, libc::SIG_IGN);
        libc::signal(libc::SIGHUP, libc::SIG_IGN);
    }
    let _ = std::thread::Builder::new().name("suprrigs-report".into()).spawn(move || {
        let run = || -> std::io::Result<()> {
            let mut s = TcpStream::connect(&addr)?;
            s.set_write_timeout(Some(Duration::from_secs(5)))?;
            writeln!(s, "{token}")?;
            loop {
                let line = serde_json::to_string(&telemetry(&worker)).unwrap_or_default();
                writeln!(s, "{line}")?;
                std::thread::sleep(Duration::from_secs(2));
            }
        };
        let _ = run();
        log::warn!("[SuprRigs] the supervising process is gone: stopping");
        #[cfg(unix)]
        unsafe {
            libc::raise(libc::SIGINT);
        }
        #[cfg(not(unix))]
        std::process::exit(0);
    });
}

struct Sup {
    tuning: String,
    saved: Vec<nvml::Saved>,
    note: String,
    tuning_now: bool,
    closing: bool,
    job: Option<Job>,
    has_own: bool,
    child: Option<Child>,
    last: Option<(Instant, Telemetry)>,
    stopped: bool,
    respawn: bool,
    restarts: u32,
    env: String,
}

fn build_child_args(raw_args: impl IntoIterator<Item = OsString>, job: Option<&Job>) -> Vec<OsString> {
    let mut args = Vec::new();
    let mut it = raw_args.into_iter();
    while let Some(a) = it.next() {
        let t = a.to_string_lossy().to_string();
        if t == "--idle" {
            continue;
        }
        if job.is_some() {
            if matches!(
                t.as_str(),
                "-s" | "--keryxd-address" | "-a" | "--mining-address" | "--pool-password"
            ) {
                it.next();
                continue;
            }
            if ["--keryxd-address=", "--mining-address=", "--pool-password="]
                .iter()
                .any(|p| t.starts_with(p))
            {
                continue;
            }
            if (t.starts_with("-s") && t.len() > 2) || (t.starts_with("-a") && t.len() > 2) {
                continue;
            }
        }
        args.push(a);
    }
    if let Some(j) = job {
        args.push("-s".into());
        args.push(j.pool.clone().into());
        args.push("-a".into());
        args.push(j.user.clone().into());
        if !j.pass.is_empty() {
            args.push("--pool-password".into());
            args.push(j.pass.clone().into());
        }
    }
    args
}

fn spawn_miner(env: &str, job: Option<&Job>) -> std::io::Result<Child> {
    let args = build_child_args(std::env::args_os().skip(1), job);
    Command::new(std::env::current_exe()?).args(args).env(CHILD_ENV, env).spawn()
}

fn job_ok(j: &Job) -> Result<(), String> {
    let plain = |s: &str| !s.is_empty() && !s.starts_with('-') && !s.chars().any(|c| c.is_whitespace() || c.is_control());
    if !plain(&j.algo) || !j.algo.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
        return Err("the job names no valid algorithm".into());
    }
    if !matches!(j.algo.to_ascii_lowercase().as_str(), "keryx" | "krx" | "keryxhash" | "pom") {
        return Err(format!("keryx-miner-supr only mines keryx (got '{}')", j.algo));
    }
    if !plain(&j.pool) || !j.pool.contains("://") {
        return Err("the job names no valid pool address".into());
    }
    if !plain(&j.user) {
        return Err("the job's login is not valid".into());
    }
    if !j.pass.is_empty() && !plain(&j.pass) {
        return Err("the job's password is not valid".into());
    }
    Ok(())
}

fn ask_to_stop(c: &mut Child) {
    #[cfg(unix)]
    unsafe {
        libc::kill(c.id() as i32, libc::SIGINT);
    }
    #[cfg(not(unix))]
    {
        let _ = c.kill();
    }
}

fn is_root() -> bool {
    #[cfg(unix)]
    {
        unsafe { libc::geteuid() == 0 }
    }
    #[cfg(not(unix))]
    {
        false
    }
}

fn restore_cards(g: &mut Sup) {
    if let Some(n) = nvml::get() {
        for s in g.saved.drain(..) {
            n.restore(&s);
        }
    }
    g.tuning.clear();
}

static QUIT: AtomicBool = AtomicBool::new(false);
#[cfg(unix)]
static TERMINATE: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn on_sigint(_: libc::c_int) {
    QUIT.store(true, Ordering::SeqCst);
}

#[cfg(unix)]
extern "C" fn on_terminate(_: libc::c_int) {
    TERMINATE.store(true, Ordering::SeqCst);
    QUIT.store(true, Ordering::SeqCst);
}

struct Supervised(Arc<Mutex<Sup>>);

impl Source for Supervised {
    fn hello(&self) -> Hello {
        hello()
    }

    fn telemetry(&self) -> Telemetry {
        let g = self.0.lock().unwrap();
        let mut t = match (&g.child, &g.last) {
            (Some(_), Some((at, t))) if at.elapsed() < Duration::from_secs(15) => t.clone(),
            (Some(_), _) => Telemetry { algo: ALGO_NAME.into(), state: "starting".into(), ..Default::default() },
            (None, _) => Telemetry {
                algo: ALGO_NAME.into(),
                state: if g.stopped && g.job.is_none() && !g.has_own {
                    "idle: waiting to be started from SuprRigs".into()
                } else if g.stopped {
                    "idle: stopped".into()
                } else {
                    "stopped".into()
                },
                ..Default::default()
            },
        };
        t.restarts = g.restarts;
        t.tuning = g.tuning.clone();
        t.note = g.note.clone();
        t.job = g.job.as_ref().map(|j| j.name.clone()).unwrap_or_default();
        if g.tuning_now {
            t.state = "applying card settings".into();
        }
        t
    }

    fn can_run_jobs(&self) -> bool {
        true
    }

    fn run_job(&self, job: &Job) -> Result<String, String> {
        job_ok(job)?;
        let mut g = self.0.lock().unwrap();
        if g.closing {
            return Err(CLOSING.into());
        }
        if g.tuning_now {
            return Err("a settings change is under way; try again in a moment".into());
        }
        let g = &mut *g;
        g.job = Some(job.clone());
        g.stopped = false;
        g.note.clear();
        match g.child.as_mut() {
            Some(c) => {
                g.respawn = true;
                ask_to_stop(c);
                Ok(format!("switching to {}", job.name))
            }
            None => {
                let c = spawn_miner(&g.env, g.job.as_ref()).map_err(|e| format!("cannot start the miner: {e}"))?;
                g.child = Some(c);
                g.last = None;
                Ok(format!("mining {} started", job.name))
            }
        }
    }

    fn can_tune(&self) -> bool {
        is_root() && nvml::get().is_some_and(|n| n.card_count() > 0)
    }

    fn tune(&self, profile: &str, cards: &[CardTune]) -> Result<String, String> {
        if !is_root() {
            return Err("card settings need the miner to run as root".into());
        }
        let n = nvml::get().ok_or("no NVIDIA driver library on this rig")?;
        {
            let mut g = self.0.lock().unwrap();
            if g.closing {
                return Err(CLOSING.into());
            }
            if g.tuning_now {
                return Err("a settings change is already under way".into());
            }
            g.tuning_now = true;
            g.respawn = false;
            if let Some(c) = g.child.as_mut() {
                ask_to_stop(c);
            }
        }
        let count = cards.len();
        let (sup, profile, cards) = (self.0.clone(), profile.to_string(), cards.to_vec());
        std::thread::spawn(move || {
            let t0 = Instant::now();
            while {
                let g = sup.lock().unwrap();
                g.child.is_some() && !g.closing
            } && t0.elapsed() < Duration::from_secs(90)
            {
                std::thread::sleep(Duration::from_millis(200));
            }
            let mut g = sup.lock().unwrap();
            if g.closing {
                g.tuning_now = false;
                return;
            }
            if g.child.is_some() {
                g.note = "card settings not changed: the miner did not stop".into();
                g.tuning_now = false;
                return;
            }
            for s in g.saved.drain(..) {
                n.restore(&s);
            }
            let mut errs = Vec::new();
            for c in &cards {
                match n.apply(c) {
                    Ok(s) => g.saved.push(s),
                    Err(e) => errs.push(format!("GPU {} {}: {e}", c.index, c.name)),
                }
            }
            g.tuning = if g.saved.is_empty() { String::new() } else { profile };
            g.note = if errs.is_empty() {
                String::new()
            } else {
                format!("card settings refused, card left as it was: {}", errs.join(" | "))
            };
            for e in &errs {
                println!("[SuprRigs] {e}");
            }
            println!(
                "[SuprRigs] card settings: {}",
                if g.tuning.is_empty() {
                    "the cards have their own settings again".to_string()
                } else {
                    format!("\"{}\" on {} card(s)", g.tuning, g.saved.len())
                }
            );
            if !g.stopped {
                match spawn_miner(&g.env, g.job.as_ref()) {
                    Ok(c) => {
                        g.child = Some(c);
                        g.last = None;
                    }
                    Err(e) => g.note = format!("cannot start the miner: {e}"),
                }
            }
            g.tuning_now = false;
        });
        Ok(if count == 0 {
            "putting the cards back to their own settings".into()
        } else {
            format!("applying settings on {count} card(s)")
        })
    }

    fn command(&self, a: &Action) -> Result<String, String> {
        let mut g = self.0.lock().unwrap();
        if g.closing {
            return Err(CLOSING.into());
        }
        if g.tuning_now && *a != Action::Stop {
            return Err("a settings change is under way; try again in a moment".into());
        }
        if *a != Action::Stop && g.child.is_none() && g.job.is_none() && !g.has_own {
            return Err(
                "this rig runs in idle mode without a mining address of its own: choose a keryx profile to start it"
                    .into(),
            );
        }
        match a {
            Action::Stop => {
                let g = &mut *g;
                g.stopped = true;
                g.respawn = false;
                match g.child.as_mut() {
                    Some(c) => {
                        ask_to_stop(c);
                        Ok("mining is stopping".into())
                    }
                    None => Ok("mining was already stopped".into()),
                }
            }
            Action::Start => {
                if g.child.is_some() {
                    return if g.stopped {
                        g.stopped = false;
                        g.respawn = true;
                        Ok("mining starts again as soon as the miner has ended".into())
                    } else {
                        Err("the miner is already running".into())
                    };
                }
                let c = spawn_miner(&g.env, g.job.as_ref()).map_err(|e| format!("cannot start the miner: {e}"))?;
                g.child = Some(c);
                g.stopped = false;
                g.last = None;
                Ok("mining started".into())
            }
            Action::Restart => {
                g.restarts += 1;
                g.stopped = false;
                let g = &mut *g;
                match g.child.as_mut() {
                    Some(c) => {
                        g.respawn = true;
                        ask_to_stop(c);
                        Ok("the miner is restarting".into())
                    }
                    None => {
                        let c =
                            spawn_miner(&g.env, g.job.as_ref()).map_err(|e| format!("cannot start the miner: {e}"))?;
                        g.child = Some(c);
                        g.last = None;
                        Ok("mining started".into())
                    }
                }
            }
        }
    }

    fn log(&self, line: &str) {
        println!("[SuprRigs] {line}");
    }
}

/// Runs the miner as a child and owns the SuprRigs master link. Returns the exit code to use
/// when the miner ends on its own or the supervisor is asked to exit.
pub fn supervise(o: &Options, idle: bool, has_own: bool) -> i32 {
    let listener = match TcpListener::bind("127.0.0.1:0") {
        Ok(l) => l,
        Err(e) => {
            eprintln!("[SuprRigs] cannot open a local port: {e}");
            return 1;
        }
    };
    let token = suprrigs_proto::link::generate_keypair().map(|k| hex::encode(k.0)).unwrap_or_default();
    let env = format!("{}/{}", listener.local_addr().map(|a| a.to_string()).unwrap_or_default(), token);
    let sup = Arc::new(Mutex::new(Sup {
        tuning: String::new(),
        saved: Vec::new(),
        note: String::new(),
        tuning_now: false,
        closing: false,
        job: None,
        has_own,
        child: None,
        last: None,
        stopped: false,
        respawn: false,
        restarts: 0,
        env: env.clone(),
    }));
    {
        let sup = sup.clone();
        std::thread::spawn(move || {
            for s in listener.incoming().flatten() {
                let (sup, token) = (sup.clone(), token.clone());
                std::thread::spawn(move || {
                    let mut lines = BufReader::new(s).lines();
                    if lines.next().and_then(|l| l.ok()).as_deref() != Some(token.as_str()) {
                        return;
                    }
                    for l in lines.map_while(|l| l.ok()) {
                        if let Ok(t) = serde_json::from_str::<Telemetry>(&l) {
                            sup.lock().unwrap().last = Some((Instant::now(), t));
                        }
                    }
                });
            }
        });
    }

    QUIT.store(false, Ordering::SeqCst);
    #[cfg(unix)]
    unsafe {
        TERMINATE.store(false, Ordering::SeqCst);
        libc::signal(libc::SIGINT, on_sigint as *const () as libc::sighandler_t);
        libc::signal(libc::SIGTERM, on_terminate as *const () as libc::sighandler_t);
        libc::signal(libc::SIGHUP, on_terminate as *const () as libc::sighandler_t);
    }
    #[cfg(not(unix))]
    {
        tokio::spawn(async {
            let _ = tokio::signal::ctrl_c().await;
            QUIT.store(true, Ordering::SeqCst);
        });
    }

    println!("[SuprRigs] master control is allowed: this process supervises the miner and starts or stops it for the paired master");
    if idle {
        sup.lock().unwrap().stopped = true;
        println!("[SuprRigs] idle mode: not mining; waiting to be started from SuprRigs");
    } else {
        match spawn_miner(&env, None) {
            Ok(c) => sup.lock().unwrap().child = Some(c),
            Err(e) => {
                eprintln!("[SuprRigs] cannot start the miner: {e}");
                return 1;
            }
        }
    }

    suprrigs_agent::spawn(config(o), Arc::new(Supervised(sup.clone())));

    let mut quit_at: Option<Instant> = None;
    let mut nudged = false;
    loop {
        std::thread::sleep(Duration::from_millis(200));
        #[cfg(unix)]
        if TERMINATE.load(Ordering::SeqCst) {
            QUIT.store(true, Ordering::SeqCst);
        }
        let mut g = sup.lock().unwrap();
        if QUIT.load(Ordering::SeqCst) {
            g.closing = true;
        }
        let ended = match g.child.as_mut() {
            Some(c) => c.try_wait().ok().flatten(),
            None => None,
        };
        if let Some(status) = ended {
            g.child = None;
            g.last = None;
            if g.closing {
                restore_cards(&mut g);
                return status.code().unwrap_or(0);
            }
            if g.tuning_now {
                continue;
            }
            if status.code() == Some(LINEUP_RESTART_CODE) && !g.stopped {
                g.respawn = true;
            }
            if g.respawn {
                g.respawn = false;
                match spawn_miner(&g.env, g.job.as_ref()) {
                    Ok(c) => g.child = Some(c),
                    Err(e) => eprintln!("[SuprRigs] cannot start the miner: {e}"),
                }
            } else if !g.stopped && (g.job.is_some() || idle) {
                g.stopped = true;
                g.note = format!(
                    "the miner ended by itself (exit code {}); the rig is idle",
                    status.code().map_or("?".to_string(), |c| c.to_string())
                );
                println!("[SuprRigs] {}", g.note);
            } else if !g.stopped {
                g.closing = true;
                restore_cards(&mut g);
                return status.code().unwrap_or(1);
            } else {
                println!("[SuprRigs] mining is stopped by the master; this process keeps reporting");
            }
        }
        if g.closing {
            if g.child.is_none() {
                restore_cards(&mut g);
                return 0;
            }
            let Some(c) = g.child.as_mut() else { return 0 };
            let at = *quit_at.get_or_insert_with(Instant::now);
            #[cfg(unix)]
            let term = TERMINATE.load(Ordering::SeqCst);
            #[cfg(not(unix))]
            let term = false;
            if !nudged && (term || at.elapsed() > Duration::from_secs(5)) {
                nudged = true;
                ask_to_stop(c);
            }
            if at.elapsed() > Duration::from_secs(45) {
                let _ = c.kill();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_worker_never_leaks_wallet_address() {
        assert_eq!(extract_worker(None), "");
        assert_eq!(extract_worker(Some("keryx:qz0123456789abcdef")), "");
        assert_eq!(extract_worker(Some("keryx:qz0123456789abcdef.")), "");
        assert_eq!(extract_worker(Some("keryx:qz0123456789abcdef.rig09")), "rig09");
        assert_eq!(extract_worker(Some("user.farm.rig09")), "rig09");
    }

    #[test]
    fn sanitize_pool_strips_scheme_and_auth() {
        assert_eq!(sanitize_pool("stratum+tcp://krx.suprnova.cc:4401"), "krx.suprnova.cc:4401");
        assert_eq!(sanitize_pool("stratum+ssl://user:pass@krx.suprnova.cc:4402/"), "krx.suprnova.cc:4402");
        assert_eq!(sanitize_pool("grpc://127.0.0.1:22110"), "127.0.0.1:22110");
    }

    #[test]
    fn parse_device_label_handles_cuda_opencl_metal_and_cpu() {
        assert_eq!(
            parse_device_label("#0 (NVIDIA GeForce RTX 5070 Ti)"),
            ("NVIDIA GeForce RTX 5070 Ti".into(), String::new())
        );
        assert_eq!(
            parse_device_label("#0 (AMD Radeon RX 7900 XTX (gfx1100)):"),
            ("AMD Radeon RX 7900 XTX".into(), "gfx1100".into())
        );
        assert_eq!(parse_device_label("#1 (gfx906)"), ("gfx906".into(), String::new()));
        assert_eq!(parse_device_label("#0 (Apple M4 Max)"), ("Apple M4 Max".into(), String::new()));
        assert_eq!(parse_device_label("CPU"), ("CPU".into(), String::new()));
    }

    #[test]
    fn job_validation_only_accepts_keryx_algos() {
        let ok = Job {
            name: "Keryx Main".into(),
            algo: "keryx".into(),
            pool: "stratum+tcp://krx.suprnova.cc:4401".into(),
            user: "keryx:qztest.rig09".into(),
            pass: "x".into(),
        };
        assert!(job_ok(&ok).is_ok());

        let mut wrong_algo = ok.clone();
        wrong_algo.algo = "tenrai".into();
        assert!(job_ok(&wrong_algo).is_err());

        let mut bad_pool = ok.clone();
        bad_pool.pool = "krx.suprnova.cc:4401".into();
        assert!(job_ok(&bad_pool).is_err());

        let mut empty_pass = ok.clone();
        empty_pass.pass.clear();
        assert!(job_ok(&empty_pass).is_ok());
    }

    #[test]
    fn build_child_args_strips_idle_and_replaces_job_flags() {
        let orig: Vec<OsString> = [
            "--idle",
            "--allow-master-control",
            "-s",
            "stratum+tcp://old:1234",
            "-a",
            "oldaddr.w",
            "--pool-password=oldpass",
            "--light",
            "--no-tui",
        ]
        .into_iter()
        .map(OsString::from)
        .collect();
        let job = Job {
            name: "New".into(),
            algo: "keryx".into(),
            pool: "stratum+ssl://krx.suprnova.cc:4402".into(),
            user: "newaddr.rig09".into(),
            pass: "d=16".into(),
        };
        let out: Vec<String> = build_child_args(orig, Some(&job))
            .into_iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            out,
            vec![
                "--allow-master-control",
                "--light",
                "--no-tui",
                "-s",
                "stratum+ssl://krx.suprnova.cc:4402",
                "-a",
                "newaddr.rig09",
                "--pool-password",
                "d=16",
            ]
        );
    }
}
