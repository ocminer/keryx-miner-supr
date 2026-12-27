//! Machine facts and readings. Linux reads /proc and /sys; other systems report what std gives.
use suprrigs_proto::msg::{Dimm, Hardware, HostStats, Sensor};

fn read(p: &str) -> Option<String> { std::fs::read_to_string(p).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) }

pub fn hostname() -> String {
    read("/proc/sys/kernel/hostname").or_else(|| std::env::var("COMPUTERNAME").ok())
        .or_else(|| std::env::var("HOSTNAME").ok()).unwrap_or_else(|| "rig".into())
}

#[cfg(target_os = "linux")]
pub fn hardware() -> Hardware {
    let mut h = Hardware::default();
    if let Some(c) = read("/proc/cpuinfo") {
        let mut cores = std::collections::BTreeSet::new();
        let mut phys = String::new();
        for l in c.lines() {
            let Some((k, v)) = l.split_once(':') else { continue };
            let (k, v) = (k.trim(), v.trim());
            match k {
                "model name" => { if h.cpu.is_empty() { h.cpu = v.split_whitespace().collect::<Vec<_>>().join(" "); } }
                "processor" => h.cpu_threads += 1,
                "physical id" => phys = v.into(),
                "core id" => { cores.insert((phys.clone(), v.to_string())); }
                _ => {}
            }
        }
        h.cpu_cores = if cores.is_empty() { h.cpu_threads } else { cores.len() as u32 };
    }
    let dmi = |f: &str| read(&format!("/sys/class/dmi/id/{f}")).unwrap_or_default();
    h.board = format!("{} {}", dmi("board_vendor"), dmi("board_name")).trim().to_string();
    h.bios = format!("{} {}", dmi("bios_version"), dmi("bios_date")).trim().to_string();
    if let Some(m) = read("/proc/meminfo") {
        for l in m.lines() {
            if let Some(v) = l.strip_prefix("MemTotal:") {
                h.mem_total_mb = v.trim().trim_end_matches("kB").trim().parse::<u64>().unwrap_or(0) / 1024;
            }
        }
    }
    h.dimms = dimms();
    if let Some(o) = read("/etc/os-release") {
        for l in o.lines() { if let Some(v) = l.strip_prefix("PRETTY_NAME=") { h.os = v.trim_matches('"').into(); } }
    }
    h.kernel = read("/proc/sys/kernel/osrelease").unwrap_or_default();
    if let Some(v) = read("/sys/module/nvidia/version") { h.gpu_driver = format!("NVIDIA {v}"); }
    else if std::path::Path::new("/sys/module/amdgpu").exists() { h.gpu_driver = "amdgpu (kernel)".into(); }
    if let Ok(d) = std::fs::read_dir("/sys/block") {
        let mut v: Vec<String> = d.flatten().filter_map(|e| {
            let n = e.file_name().to_string_lossy().to_string();
            if n.starts_with("loop") || n.starts_with("ram") || n.starts_with("dm-") || n.starts_with("zram") { return None; }
            let model = read(&format!("/sys/block/{n}/device/model"))?;
            let gb = read(&format!("/sys/block/{n}/size"))?.parse::<u64>().ok()? * 512 / 1_000_000_000;
            Some(format!("{model} {gb} GB"))
        }).collect();
        v.sort(); h.disks = v;
    }
    h
}

/// Memory modules from the firmware tables. Those are readable by root only; a miner run as a
/// plain user reports the total alone.
#[cfg(target_os = "linux")]
fn dimms() -> Vec<Dimm> {
    let Ok(out) = std::process::Command::new("dmidecode").args(["-t", "17"]).stderr(std::process::Stdio::null()).output() else { return vec![] };
    if !out.status.success() { return vec![]; }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut v = Vec::new();
    for block in text.split("Memory Device").skip(1) {
        let mut d = Dimm::default();
        for l in block.lines() {
            let Some((k, val)) = l.split_once(':') else { continue };
            let (k, val) = (k.trim(), val.trim());
            match k {
                "Size" => {
                    let mut p = val.split_whitespace();
                    let n = p.next().and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0);
                    d.size_gb = match p.next() { Some("GB") => n, Some("MB") => n / 1024.0, _ => 0.0 };
                }
                "Locator" => d.slot = val.into(),
                "Type" => d.kind = val.into(),
                "Speed" => d.speed_mhz = val.split_whitespace().next().and_then(|x| x.parse().ok()).unwrap_or(0),
                "Manufacturer" => d.maker = val.into(),
                "Part Number" => d.part = val.into(),
                _ => {}
            }
        }
        if d.size_gb > 0.0 { v.push(d); }
    }
    v
}

#[cfg(target_os = "linux")]
pub fn host_stats() -> HostStats {
    let mut s = HostStats::default();
    if let Ok(dir) = std::fs::read_dir("/sys/class/hwmon") {
        let mut mem: Option<f64> = None;
        let mut cpu_main = false;
        for e in dir.flatten() {
            let p = e.path();
            let name = read(&p.join("name").to_string_lossy()).unwrap_or_default();
            let Ok(files) = std::fs::read_dir(&p) else { continue };
            let mut inputs: Vec<String> = files.flatten().map(|f| f.file_name().to_string_lossy().to_string())
                .filter(|f| f.starts_with("temp") && f.ends_with("_input")).collect();
            inputs.sort();
            for f in inputs {
                let base = f.trim_end_matches("_input");
                let Some(v) = read(&p.join(&f).to_string_lossy()).and_then(|x| x.parse::<f64>().ok()) else { continue };
                let v = v / 1000.0;
                if !(1.0..150.0).contains(&v) { continue; }
                let label = read(&p.join(format!("{base}_label")).to_string_lossy()).unwrap_or_else(|| base.to_string());
                match name.as_str() {
                    "k10temp" | "zenpower" | "coretemp" | "cpu_thermal" => {
                        let main = matches!(label.as_str(), "Tctl" | "Tdie") || label.starts_with("Package id");
                        if main { s.cpu_temp = Some(if cpu_main { s.cpu_temp.unwrap_or(v).max(v) } else { v }); cpu_main = true; }
                        else if !cpu_main { s.cpu_temp = Some(s.cpu_temp.unwrap_or(v).max(v)); }
                        if !main { continue; }
                    }
                    "spd5118" | "jc42" => { mem = Some(mem.map_or(v, |m: f64| m.max(v))); continue; }
                    "acpitz" => { if s.board_temp.is_none() { s.board_temp = Some(v); } }
                    "amdgpu" | "nouveau" => continue,
                    _ => {}
                }
                if s.sensors.len() < 24 { s.sensors.push(Sensor { label: format!("{name} {label}"), value: v, unit: "°C".into() }); }
            }
        }
        s.mem_temp = mem;
    }
    if let (Some(l), Ok(n)) = (read("/proc/loadavg"), std::thread::available_parallelism()) {
        if let Some(v) = l.split_whitespace().next().and_then(|x| x.parse::<f64>().ok()) { s.cpu_load = Some((v / n.get() as f64 * 100.0).min(100.0)); }
    }
    if let Some(m) = read("/proc/meminfo") {
        let get = |k: &str| m.lines().find_map(|l| l.strip_prefix(k)).and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<u64>().ok());
        if let (Some(t), Some(a)) = (get("MemTotal:"), get("MemAvailable:")) { s.mem_used_mb = Some((t - a.min(t)) / 1024); }
    }
    s.uptime_s = read("/proc/uptime").and_then(|u| u.split_whitespace().next().and_then(|x| x.parse::<f64>().ok())).map(|x| x as u64);
    unsafe {
        let mut st: libc::statvfs = std::mem::zeroed();
        if libc::statvfs(b"/\0".as_ptr() as *const libc::c_char, &mut st) == 0 {
            s.disk_free_gb = Some(st.f_bavail as f64 * st.f_frsize as f64 / 1e9);
        }
    }
    s
}

#[cfg(not(target_os = "linux"))]
pub fn hardware() -> Hardware {
    Hardware { os: std::env::consts::OS.into(), cpu_threads: std::thread::available_parallelism().map(|n| n.get() as u32).unwrap_or(0), ..Default::default() }
}
#[cfg(not(target_os = "linux"))]
pub fn host_stats() -> HostStats { HostStats::default() }

/// Fills what the miner left open on AMD cards from the kernel driver's files (voltage, memory
/// and hotspot temperature, fan speed, power limit, video memory, load), found by PCI address.
#[cfg(target_os = "linux")]
pub fn enrich_cards(cards: &mut [suprrigs_proto::msg::Card]) {
    if let Some(n) = crate::nvml::get() { for c in cards.iter_mut() { n.readings(c); } }
    for c in cards.iter_mut() {
        if c.bus.is_empty() { continue; }
        let dev = format!("/sys/bus/pci/devices/0000:{}", c.bus);
        if read(&format!("{dev}/vendor")).as_deref() != Some("0x1002") { continue; }
        c.vendor = "AMD".into();
        let num = |f: &str| read(&format!("{dev}/{f}")).and_then(|v| v.parse::<f64>().ok());
        if c.util.is_none() { c.util = num("gpu_busy_percent"); }
        if c.vram_used_mb.is_none() { c.vram_used_mb = num("mem_info_vram_used").map(|b| (b / 1048576.0) as u64); }
        if c.vram_total_mb.is_none() { c.vram_total_mb = num("mem_info_vram_total").map(|b| (b / 1048576.0) as u64); }
        let Ok(hw) = std::fs::read_dir(format!("{dev}/hwmon")) else { continue };
        let Some(h) = hw.flatten().next().map(|e| e.path().to_string_lossy().to_string()) else { continue };
        let hn = |f: &str| read(&format!("{h}/{f}")).and_then(|v| v.parse::<f64>().ok());
        for i in 1..=4 {
            let (Some(label), Some(v)) = (read(&format!("{h}/temp{i}_label")), hn(&format!("temp{i}_input"))) else { continue };
            let v = v / 1000.0;
            match label.as_str() {
                "edge" => { if c.temp.is_none() { c.temp = Some(v); } }
                "junction" => { if c.hotspot.is_none() { c.hotspot = Some(v); } }
                "mem" => { if c.mem_temp.is_none() { c.mem_temp = Some(v); } }
                _ => {}
            }
        }
        if c.fan_rpm.is_none() { c.fan_rpm = hn("fan1_input").map(|v| v as u32); }
        if c.volt_mv.is_none() { c.volt_mv = hn("in0_input").map(|v| v as u32).filter(|v| *v > 0); }
        if c.power_limit.is_none() { c.power_limit = hn("power1_cap").map(|v| v / 1e6).filter(|v| *v > 0.0); }
        if c.power.is_none() { c.power = hn("power1_average").or_else(|| hn("power1_input")).map(|v| v / 1e6); }
    }
}
#[cfg(not(target_os = "linux"))]
pub fn enrich_cards(_: &mut [suprrigs_proto::msg::Card]) {}
