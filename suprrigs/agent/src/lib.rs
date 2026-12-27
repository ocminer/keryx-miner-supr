//! Miner side of SuprRigs: finds a master, reports to it, and (only with
//! `--allow-master-control`, and only for the one master it has learned) obeys start / stop.
//! Blocking std code on one thread, so any miner can embed it.
pub mod hw;
pub mod nvml;

use std::net::{Ipv4Addr, SocketAddr, TcpStream, ToSocketAddrs, UdpSocket};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use suprrigs_proto::link::{generate_keypair, Link};
use suprrigs_proto::msg::*;
use suprrigs_proto::{fingerprint, pairing_code, BEACON_GROUP, BEACON_MAGIC, LINK_PORT, PROTO};

#[derive(Clone, Debug)]
pub struct Config {
    /// `--suprrigs-host HOST[:PORT]`
    pub host: Option<String>,
    /// false with `--no-discover`
    pub discover: bool,
    /// `--allow-master-control`
    pub allow_control: bool,
    /// `--master-relearn`: forget the learned master before starting
    pub relearn: bool,
    /// Where the rig identity and the learned master are kept.
    pub state_dir: PathBuf,
}

impl Config {
    pub fn default_state_dir() -> PathBuf {
        if let Ok(d) = std::env::var("SUPRRIGS_STATE_DIR") { return d.into(); }
        #[cfg(windows)]
        let base = std::env::var("APPDATA").map(PathBuf::from).unwrap_or_else(|_| ".".into());
        #[cfg(not(windows))]
        let base = std::env::var("XDG_CONFIG_HOME").map(PathBuf::from)
            .or_else(|_| std::env::var("HOME").map(|h| Path::new(&h).join(".config")))
            .unwrap_or_else(|_| "/etc".into());
        base.join("suprminer").join("suprrigs")
    }
}

/// What the miner gives the agent.
pub trait Source: Send + Sync + 'static {
    /// hostname, miner, miner_version, instance; the agent fills the rest.
    fn hello(&self) -> Hello;
    /// Miner and card readings; leave `host` at its default and the agent fills it.
    fn telemetry(&self) -> Telemetry;
    /// Called only for the learned master when control is allowed.
    fn command(&self, action: &Action) -> Result<String, String>;
    /// Can this miner apply card settings? (master control, root, cards it can set)
    fn can_tune(&self) -> bool { false }
    /// Apply card settings for the learned master; called only when control is allowed.
    fn tune(&self, _profile: &str, _cards: &[CardTune]) -> Result<String, String> { Err("this miner cannot change card settings".into()) }
    /// Can the master start this miner on a coin of its choice?
    fn can_run_jobs(&self) -> bool { false }
    fn run_job(&self, _job: &Job) -> Result<String, String> { Err("this miner cannot be started on another coin from the master".into()) }
    /// Machine facts, when the miner knows better than /proc and /sys.
    fn hardware(&self) -> Option<Hardware> { None }
    fn log(&self, line: &str) { eprintln!("[SuprRigs] {line}"); }
}

fn write_private(path: &Path, text: &str) -> std::io::Result<()> {
    use std::io::Write;
    let mut o = std::fs::OpenOptions::new();
    o.create(true).write(true).truncate(true);
    #[cfg(unix)]
    { use std::os::unix::fs::OpenOptionsExt; o.mode(0o600); }
    o.open(path)?.write_all(text.as_bytes())
}

/// The rig's long-term key. All miner processes of one rig share it, so they show up as one rig.
pub fn identity(dir: &Path) -> std::io::Result<(Vec<u8>, Vec<u8>)> {
    std::fs::create_dir_all(dir)?;
    let (kp, pp) = (dir.join("rig.key"), dir.join("rig.pub"));
    for _ in 0..2 {
        if let (Ok(k), Ok(p)) = (std::fs::read_to_string(&kp), std::fs::read_to_string(&pp)) {
            if let (Ok(k), Ok(p)) = (hex::decode(k.trim()), hex::decode(p.trim())) {
                if k.len() == 32 && p.len() == 32 { return Ok((k, p)); }
            }
        }
        // Two processes may start together: the first to create the file wins.
        let (k, p) = generate_keypair()?;
        let tmp = dir.join(format!("rig.key.{}", std::process::id()));
        write_private(&tmp, &hex::encode(&k))?;
        if std::fs::hard_link(&tmp, &kp).is_ok() { std::fs::write(&pp, hex::encode(&p))?; }
        let _ = std::fs::remove_file(&tmp);
        std::thread::sleep(Duration::from_millis(50));
    }
    Err(std::io::Error::new(std::io::ErrorKind::Other, "cannot create the rig identity"))
}

fn learned_master(dir: &Path) -> Option<Vec<u8>> {
    let t = std::fs::read_to_string(dir.join("master.pub")).ok()?;
    hex::decode(t.lines().next()?.trim()).ok().filter(|k| k.len() == 32)
}

fn discovery_socket() -> std::io::Result<UdpSocket> {
    use socket2::{Domain, Protocol, Socket, Type};
    let s = Socket::new(Domain::IPV4, Type::DGRAM, Some(Protocol::UDP))?;
    s.set_reuse_address(true)?;
    #[cfg(unix)]
    s.set_reuse_port(true)?;
    s.bind(&SocketAddr::from((Ipv4Addr::UNSPECIFIED, LINK_PORT)).into())?;
    let _ = s.join_multicast_v4(&Ipv4Addr::from(BEACON_GROUP), &Ipv4Addr::UNSPECIFIED);
    s.set_read_timeout(Some(Duration::from_secs(2)))?;
    Ok(s.into())
}

/// The IPv4 networks this machine has an address in: (address, netmask).
fn own_networks() -> Vec<(Ipv4Addr, u32)> {
    let mut v = Vec::new();
    #[cfg(unix)]
    unsafe {
        let mut ifs: *mut libc::ifaddrs = std::ptr::null_mut();
        if libc::getifaddrs(&mut ifs) != 0 { return v; }
        let mut p = ifs;
        while !p.is_null() {
            let i = &*p;
            if !i.ifa_addr.is_null() && !i.ifa_netmask.is_null() && (*i.ifa_addr).sa_family as i32 == libc::AF_INET {
                let a = &*(i.ifa_addr as *const libc::sockaddr_in);
                let m = &*(i.ifa_netmask as *const libc::sockaddr_in);
                v.push((Ipv4Addr::from(u32::from_be(a.sin_addr.s_addr)), u32::from_be(m.sin_addr.s_addr)));
            }
            p = i.ifa_next;
        }
        libc::freeifaddrs(ifs);
    }
    v
}

/// May a beacon from this address be answered? Discovery is for the local network only: the
/// sender must have a private, link-local or loopback address, and where the machine's own
/// networks are known it must sit in one of them. A rig with a public address therefore never
/// reports to a stranger who sends it a beacon; a master elsewhere needs --suprrigs-host.
pub fn beacon_source_ok(src: Ipv4Addr, own: &[(Ipv4Addr, u32)]) -> bool {
    let o = src.octets();
    let local_kind = src.is_private() || src.is_link_local() || src.is_loopback() || (o[0] == 100 && (o[1] & 0xc0) == 64);
    if !local_kind { return false; }
    if src.is_loopback() || own.is_empty() { return true; }
    own.iter().any(|(a, m)| *m != 0 && (u32::from(*a) & m) == (u32::from(src) & m))
}

/// Waits for a master's beacon. With a learned master only that one counts.
fn discover(learned: Option<&[u8]>, wait: Duration) -> Option<SocketAddr> {
    let sock = discovery_socket().ok()?;
    let nets = own_networks();
    let end = Instant::now() + wait;
    let mut buf = [0u8; 2048];
    while Instant::now() < end {
        let (n, from) = match sock.recv_from(&mut buf) {
            Ok(v) => v,
            Err(e) => {
                use std::io::ErrorKind::{Interrupted, TimedOut, WouldBlock};
                if !matches!(e.kind(), WouldBlock | TimedOut | Interrupted) { std::thread::sleep(Duration::from_millis(500)); }
                continue;
            }
        };
        let std::net::IpAddr::V4(src) = from.ip() else { continue };
        if !beacon_source_ok(src, &nets) { continue; }
        let Ok(b) = serde_json::from_slice::<Beacon>(&buf[..n]) else { continue };
        if b.magic != BEACON_MAGIC { continue; }
        if let Some(k) = learned { if hex::decode(&b.key).ok().as_deref() != Some(k) { continue; } }
        return Some(SocketAddr::new(from.ip(), b.port));
    }
    None
}

fn resolve(host: &str) -> Option<SocketAddr> {
    let h = if host.contains(':') { host.to_string() } else { format!("{host}:{LINK_PORT}") };
    h.to_socket_addrs().ok()?.next()
}

pub fn spawn(cfg: Config, src: Arc<dyn Source>) -> std::thread::JoinHandle<()> {
    std::thread::Builder::new().name("suprrigs".into()).spawn(move || run(cfg, src)).expect("thread")
}

pub fn run(cfg: Config, src: Arc<dyn Source>) {
    let dir = cfg.state_dir.clone();
    let (private, public) = match identity(&dir) {
        Ok(k) => k,
        Err(e) => { src.log(&format!("no rig identity in {}: {e}; reporting is off", dir.display())); return; }
    };
    if cfg.relearn && std::fs::remove_file(dir.join("master.pub")).is_ok() {
        src.log("the learned master is forgotten (--master-relearn)");
    }
    src.log(&format!("rig identity {}", fingerprint(&public)));
    let hardware = src.hardware().unwrap_or_else(hw::hardware);
    let mut backoff = 2u64;
    let mut said_waiting = false;
    loop {
        let learned = learned_master(&dir);
        let addr = match &cfg.host {
            Some(h) => resolve(h),
            None if cfg.discover => {
                let t0 = Instant::now();
                let found = discover(learned.as_deref(), Duration::from_secs(30));
                // The port may be taken by another program: then the search ends at once, so wait here.
                if found.is_none() && t0.elapsed() < Duration::from_secs(25) { std::thread::sleep(Duration::from_secs(30)); }
                found
            }
            None => return,
        };
        let Some(addr) = addr else {
            if !said_waiting { src.log("looking for a SuprRigs master on this network"); said_waiting = true; }
            if cfg.host.is_some() { std::thread::sleep(Duration::from_secs(10)); }
            continue;
        };
        match session(&cfg, &src, addr, &private, &hardware) {
            Ok(()) => backoff = 2,
            Err(e) => {
                if !said_waiting { src.log(&format!("master {addr}: {e}")); said_waiting = true; }
                backoff = (backoff * 2).min(8);
            }
        }
        std::thread::sleep(Duration::from_secs(backoff));
    }
}

fn session(cfg: &Config, src: &Arc<dyn Source>, addr: SocketAddr, private: &[u8], hardware: &Hardware) -> std::io::Result<()> {
    let dir = &cfg.state_dir;
    let stream = TcpStream::connect_timeout(&addr, Duration::from_secs(5))?;
    let mut link = Link::connect(stream, private)?;
    let master_fp = fingerprint(&link.remote_key);
    let learned = learned_master(dir);
    if let Some(k) = &learned {
        if *k != link.remote_key {
            return Err(std::io::Error::new(std::io::ErrorKind::PermissionDenied,
                format!("{addr} is not the master this rig has learned (its key is {master_fp}). If the master was reinstalled, start once with --master-relearn")));
        }
    }
    let mut paired = learned.is_some();
    let code = pairing_code(&link.handshake_hash);
    let mut h = src.hello();
    h.proto = PROTO;
    h.control = cfg.allow_control;
    h.paired = paired;
    h.tune = cfg.allow_control && src.can_tune();
    h.jobs = cfg.allow_control && src.can_run_jobs();
    h.hw = hardware.clone();
    link.send(&ToMaster::Hello(h))?;
    let mut interval = Duration::from_secs(3);
    let mut next = Instant::now();
    let mut announced = false;
    let mut tries = 0u32;
    loop {
        let now = Instant::now();
        if now >= next {
            let mut t = src.telemetry();
            if t.host.uptime_s.is_none() && t.host.sensors.is_empty() { t.host = hw::host_stats(); }
            hw::enrich_cards(&mut t.cards);
            link.send(&ToMaster::Telemetry(t))?;
            // Another miner process of this rig may have been paired meanwhile.
            if cfg.allow_control && !paired && learned_master(dir).as_deref() == Some(&link.remote_key[..]) {
                paired = true;
                link.send(&ToMaster::PairResult { ok: true, text: "paired".into() })?;
            }
            next = now + interval;
        }
        let wait = next.saturating_duration_since(Instant::now()).min(Duration::from_millis(500));
        let Some(m) = link.recv::<ToMiner>(wait)? else { continue };
        match m {
            ToMiner::Welcome { name, version, interval_ms } => {
                interval = Duration::from_millis(interval_ms.clamp(1000, 60_000) as u64);
                if !announced {
                    announced = true;
                    src.log(&format!("reporting to SuprRigs master \"{name}\" {version} at {addr} (key {master_fp})"));
                    if cfg.allow_control && paired {
                        src.log("this master may start and stop mining here (--allow-master-control)");
                    } else if cfg.allow_control {
                        src.log(&format!("master control is waiting for you: open this rig in SuprRigs and enter the pairing code {code}"));
                    }
                }
            }
            ToMiner::PairConfirm { code: c } => {
                let ok = cfg.allow_control && !paired && tries < 5 && c.replace(['-', ' '], "") == code.replace('-', "");
                let text = if ok {
                    write_private(&dir.join("master.pub"), &format!("{}\n{}\n", hex::encode(&link.remote_key), addr))?;
                    paired = true;
                    src.log(&format!("master {master_fp} is now trusted to start and stop mining on this rig"));
                    "paired".to_string()
                } else if paired { "this rig is already paired".into() }
                else if !cfg.allow_control { "the miner runs without --allow-master-control".into() }
                else { tries += 1; "wrong pairing code".into() };
                link.send(&ToMaster::PairResult { ok, text })?;
                if tries >= 5 && !paired {
                    return Err(std::io::Error::new(std::io::ErrorKind::PermissionDenied, "too many wrong pairing codes"));
                }
            }
            ToMiner::Cmd { id, action } => {
                let r = if cfg.allow_control && paired {
                    src.log(&format!("master command: {action:?}"));
                    src.command(&action)
                } else { Err("control is not allowed on this rig".into()) };
                let (ok, text) = match r { Ok(t) => (true, t), Err(t) => (false, t) };
                link.send(&ToMaster::CmdResult { id, ok, text })?;
                next = Instant::now();
            }
            ToMiner::Run { id, job } => {
                let r = if cfg.allow_control && paired {
                    src.log(&format!("master command: mine \"{}\" ({} on {})", job.name, job.algo, job.pool));
                    src.run_job(&job)
                } else { Err("control is not allowed on this rig".into()) };
                let (ok, text) = match r { Ok(t) => (true, t), Err(t) => (false, t) };
                link.send(&ToMaster::CmdResult { id, ok, text })?;
                next = Instant::now();
            }
            ToMiner::Tune { id, profile, cards } => {
                let r = if cfg.allow_control && paired {
                    src.log(&format!("master command: card settings \"{profile}\" for {} card(s)", cards.len()));
                    src.tune(&profile, &cards)
                } else { Err("control is not allowed on this rig".into()) };
                let (ok, text) = match r { Ok(t) => (true, t), Err(t) => (false, t) };
                link.send(&ToMaster::CmdResult { id, ok, text })?;
                next = Instant::now();
            }
            ToMiner::Bye { reason } => {
                return Err(std::io::Error::new(std::io::ErrorKind::ConnectionAborted, format!("the master closed the link: {reason}")));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn ip(s: &str) -> Ipv4Addr { s.parse().unwrap() }
    #[test]
    fn beacons_only_from_the_local_network() {
        let lan = [(ip("192.168.15.111"), 0xffff_fc00), (ip("127.0.0.1"), 0xff00_0000)];
        assert!(beacon_source_ok(ip("192.168.15.110"), &lan));
        assert!(beacon_source_ok(ip("192.168.12.1"), &lan));          // same /22
        assert!(!beacon_source_ok(ip("192.168.99.203"), &lan));       // private, but another network
        assert!(!beacon_source_ok(ip("10.0.0.5"), &lan));
        assert!(beacon_source_ok(ip("127.0.0.1"), &lan));
        // A rented rig with a public address: nobody on the Internet, and no neighbour in its public subnet.
        let rented = [(ip("95.133.252.174"), 0xffff_ff00)];
        assert!(!beacon_source_ok(ip("8.8.8.8"), &rented));
        assert!(!beacon_source_ok(ip("95.133.252.10"), &rented));
        assert!(!beacon_source_ok(ip("192.168.1.5"), &rented));       // private source, but the rig is in no such network
        // Networks unknown (other systems): private kinds only.
        assert!(beacon_source_ok(ip("10.1.2.3"), &[]));
        assert!(beacon_source_ok(ip("169.254.7.7"), &[]));
        assert!(beacon_source_ok(ip("100.64.0.9"), &[]));
        assert!(!beacon_source_ok(ip("1.1.1.1"), &[]));
        assert!(!beacon_source_ok(ip("172.32.0.1"), &[]));
    }
}
