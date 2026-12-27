use serde::{Deserialize, Serialize};

fn is_false(b: &bool) -> bool { !*b }

/// UDP beacon of a master, sent to the broadcast address and the multicast group.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Beacon {
    pub magic: String,
    pub name: String,
    /// Hex of the master's public key: a miner that has learned a master ignores every other one.
    pub key: String,
    pub port: u16,
    pub version: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Sensor { pub label: String, pub value: f64, pub unit: String }

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Dimm {
    #[serde(default)] pub slot: String,
    #[serde(default)] pub size_gb: f64,
    #[serde(default)] pub kind: String,
    #[serde(default)] pub speed_mhz: u32,
    #[serde(default)] pub maker: String,
    #[serde(default)] pub part: String,
}

/// Facts about the machine that do not change while it runs.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Hardware {
    #[serde(default)] pub cpu: String,
    #[serde(default)] pub cpu_cores: u32,
    #[serde(default)] pub cpu_threads: u32,
    #[serde(default)] pub board: String,
    #[serde(default)] pub bios: String,
    #[serde(default)] pub mem_total_mb: u64,
    #[serde(default)] pub dimms: Vec<Dimm>,
    #[serde(default)] pub os: String,
    #[serde(default)] pub kernel: String,
    #[serde(default)] pub gpu_driver: String,
    #[serde(default)] pub disks: Vec<String>,
}

/// Readings of the machine, sent with every report.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HostStats {
    #[serde(default)] pub cpu_temp: Option<f64>,
    #[serde(default)] pub cpu_load: Option<f64>,
    #[serde(default)] pub mem_used_mb: Option<u64>,
    #[serde(default)] pub mem_temp: Option<f64>,
    #[serde(default)] pub board_temp: Option<f64>,
    #[serde(default)] pub disk_free_gb: Option<f64>,
    #[serde(default)] pub uptime_s: Option<u64>,
    #[serde(default)] pub sensors: Vec<Sensor>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Card {
    pub index: u32,
    #[serde(default)] pub uuid: String,
    #[serde(default)] pub bus: String,
    #[serde(default)] pub name: String,
    /// The chip's code name where the sales name alone says too little (AMD: gfx1100).
    #[serde(default)] pub code: String,
    #[serde(default)] pub vendor: String,
    #[serde(default)] pub algo: String,
    /// Hashes per second.
    #[serde(default)] pub hashrate: f64,
    #[serde(default)] pub accepted: u64,
    #[serde(default)] pub rejected: u64,
    #[serde(default)] pub temp: Option<f64>,
    #[serde(default)] pub mem_temp: Option<f64>,
    #[serde(default)] pub hotspot: Option<f64>,
    #[serde(default)] pub fan: Option<f64>,
    #[serde(default)] pub fan_rpm: Option<u32>,
    #[serde(default)] pub power: Option<f64>,
    #[serde(default)] pub power_limit: Option<f64>,
    #[serde(default)] pub core_mhz: Option<u32>,
    #[serde(default)] pub mem_mhz: Option<u32>,
    #[serde(default)] pub volt_mv: Option<u32>,
    #[serde(default)] pub util: Option<f64>,
    #[serde(default)] pub vram_used_mb: Option<u64>,
    #[serde(default)] pub vram_total_mb: Option<u64>,
    /// Set when the miner sees a fault on this card (fell off the bus, kernel fault, ...).
    #[serde(default)] pub fault: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Hello {
    pub proto: u32,
    pub hostname: String,
    pub miner: String,
    pub miner_version: String,
    /// One rig may run several miner processes (one per card); each is an instance of the rig.
    pub instance: String,
    /// Started with --allow-master-control.
    #[serde(default, skip_serializing_if = "is_false")] pub control: bool,
    /// This miner already trusts the master it is talking to.
    #[serde(default, skip_serializing_if = "is_false")] pub paired: bool,
    /// This miner can apply card settings (runs with master control, as root, on cards it can set).
    #[serde(default, skip_serializing_if = "is_false")] pub tune: bool,
    /// This miner can be started on a coin the master names (it runs supervised, with master control).
    #[serde(default, skip_serializing_if = "is_false")] pub jobs: bool,
    #[serde(default)] pub hw: Hardware,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Telemetry {
    /// Mining at the moment (false: stopped by the master, waiting for the pool, ...).
    pub active: bool,
    #[serde(default)] pub state: String,
    #[serde(default)] pub algo: String,
    #[serde(default)] pub pool: String,
    #[serde(default)] pub worker: String,
    #[serde(default)] pub uptime_s: u64,
    #[serde(default)] pub hashrate: f64,
    #[serde(default)] pub accepted: u64,
    #[serde(default)] pub rejected: u64,
    #[serde(default)] pub stale: u64,
    #[serde(default)] pub restarts: u32,
    #[serde(default)] pub last_share_s: Option<u64>,
    #[serde(default)] pub pool_ping_ms: Option<u32>,
    #[serde(default)] pub cards: Vec<Card>,
    #[serde(default)] pub host: HostStats,
    /// Name of the card settings in force ("" = the cards are as the miner found them).
    #[serde(default)] pub tuning: String,
    /// Name of the job the master started here ("" = the miner's own command line, or none).
    #[serde(default)] pub job: String,
    /// Something the operator should read, for example a setting a card refused.
    #[serde(default)] pub note: String,
}

/// What to mine: sent by the master to a supervised miner.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Job {
    pub name: String,
    pub algo: String,
    pub pool: String,
    /// Login at the pool, usually wallet.worker.
    pub user: String,
    #[serde(default)] pub pass: String,
}

/// Settings for one card, as measured by SuprSweep. A field that is None is left alone.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CardTune {
    pub index: u32,
    #[serde(default)] pub bus: String,
    #[serde(default)] pub name: String,
    #[serde(default)] pub power_limit_w: Option<u32>,
    /// Highest core clock allowed, MHz.
    #[serde(default)] pub core_cap_mhz: Option<u32>,
    #[serde(default)] pub core_offset_mhz: Option<i32>,
    #[serde(default)] pub mem_offset_mhz: Option<i32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Action { Stop, Start, Restart }

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "t", rename_all = "snake_case")]
pub enum ToMaster {
    Hello(Hello),
    Telemetry(Telemetry),
    Event { kind: String, text: String },
    /// Answer to PairConfirm: the miner now trusts this master (or the code was wrong).
    PairResult { ok: bool, text: String },
    CmdResult { id: u64, ok: bool, text: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "t", rename_all = "snake_case")]
pub enum ToMiner {
    Welcome { name: String, version: String, interval_ms: u32 },
    /// The operator typed the code shown on the miner's console into the master.
    PairConfirm { code: String },
    Cmd { id: u64, action: Action },
    /// Start mining this job (ends what runs now).
    Run { id: u64, job: Job },
    /// Put these settings on the cards (empty list: back to what the miner found) and restart mining.
    Tune { id: u64, profile: String, cards: Vec<CardTune> },
    Bye { reason: String },
}
