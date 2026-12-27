//! NVIDIA cards through the driver's own library (libnvidia-ml), loaded at run time: extra
//! readings for the dashboard, and applying / undoing card settings. Nothing here runs unless
//! the library is present.
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::sync::{Mutex, OnceLock};
use suprrigs_proto::msg::{Card, CardTune};

type Dev = *mut c_void;
#[repr(C)]
struct Pci { legacy: [c_char; 16], domain: c_uint, bus: c_uint, device: c_uint, dev_id: c_uint, subsys: c_uint, bus_id: [c_char; 32] }
#[repr(C)]
struct Memory { total: u64, free: u64, used: u64 }
#[repr(C)]
struct Util { gpu: c_uint, memory: c_uint }
#[repr(C)]
struct Field { id: c_uint, scope: c_uint, ts: i64, latency: i64, vtype: c_uint, ret: c_uint, value: u64 }
const FI_MEMORY_TEMP: c_uint = 82;

pub struct Nvml { lib: *mut c_void, lock: Mutex<()> }
unsafe impl Send for Nvml {}
unsafe impl Sync for Nvml {}

/// What a card had before settings were applied.
#[derive(Debug, Clone)]
pub struct Saved { pub bus: String, pub index: u32, pub power_mw: Option<u32>, pub core_off: Option<i32>, pub mem_off: Option<i32>, pub capped: bool }

pub fn get() -> Option<&'static Nvml> {
    static N: OnceLock<Option<Nvml>> = OnceLock::new();
    N.get_or_init(|| unsafe {
        #[cfg(unix)]
        {
            let lib = libc::dlopen(b"libnvidia-ml.so.1\0".as_ptr() as *const c_char, libc::RTLD_NOW);
            if lib.is_null() { return None; }
            let n = Nvml { lib, lock: Mutex::new(()) };
            let init: unsafe extern "C" fn() -> c_uint = n.sym("nvmlInit_v2")?;
            if init() != 0 { return None; }
            Some(n)
        }
        #[cfg(not(unix))]
        { None }
    }).as_ref()
}

impl Nvml {
    unsafe fn sym<T: Copy>(&self, name: &str) -> Option<T> {
        #[cfg(unix)]
        {
            let c = CString::new(name).ok()?;
            let p = libc::dlsym(self.lib, c.as_ptr());
            if p.is_null() { None } else { Some(std::mem::transmute_copy::<*mut c_void, T>(&p)) }
        }
        #[cfg(not(unix))]
        { let _ = name; None }
    }

    fn bus_of(&self, d: Dev) -> Option<String> {
        unsafe {
            let f: unsafe extern "C" fn(Dev, *mut Pci) -> c_uint = self.sym("nvmlDeviceGetPciInfo_v3")?;
            let mut p: Pci = std::mem::zeroed();
            if f(d, &mut p) != 0 { return None; }
            Some(format!("{:02x}:{:02x}.0", p.bus, p.device))
        }
    }

    /// The card at this PCI address; without an address, the card with this index.
    fn handle(&self, index: u32, bus: &str) -> Option<Dev> {
        unsafe {
            let count: unsafe extern "C" fn(*mut c_uint) -> c_uint = self.sym("nvmlDeviceGetCount_v2")?;
            let by_index: unsafe extern "C" fn(c_uint, *mut Dev) -> c_uint = self.sym("nvmlDeviceGetHandleByIndex_v2")?;
            let mut n = 0;
            if count(&mut n) != 0 { return None; }
            if !bus.is_empty() {
                for i in 0..n {
                    let mut d: Dev = std::ptr::null_mut();
                    if by_index(i, &mut d) == 0 && self.bus_of(d).as_deref() == Some(&bus.to_lowercase()) { return Some(d); }
                }
                return None;
            }
            let mut d: Dev = std::ptr::null_mut();
            (index < n && by_index(index, &mut d) == 0).then_some(d)
        }
    }

    fn get_u32(&self, name: &str, d: Dev) -> Option<u32> {
        unsafe { let f: unsafe extern "C" fn(Dev, *mut c_uint) -> c_uint = self.sym(name)?; let mut v = 0; (f(d, &mut v) == 0).then_some(v) }
    }
    fn get_i32(&self, name: &str, d: Dev) -> Option<i32> {
        unsafe { let f: unsafe extern "C" fn(Dev, *mut c_int) -> c_uint = self.sym(name)?; let mut v = 0; (f(d, &mut v) == 0).then_some(v) }
    }
    fn range(&self, name: &str, d: Dev) -> Option<(i64, i64)> {
        unsafe {
            if name.contains("Power") {
                let f: unsafe extern "C" fn(Dev, *mut c_uint, *mut c_uint) -> c_uint = self.sym(name)?;
                let (mut a, mut b) = (0, 0); (f(d, &mut a, &mut b) == 0).then_some((a as i64, b as i64))
            } else {
                let f: unsafe extern "C" fn(Dev, *mut c_int, *mut c_int) -> c_uint = self.sym(name)?;
                let (mut a, mut b) = (0, 0); (f(d, &mut a, &mut b) == 0).then_some((a as i64, b as i64))
            }
        }
    }
    fn error(&self, code: c_uint) -> String {
        unsafe {
            let f: Option<unsafe extern "C" fn(c_uint) -> *const c_char> = self.sym("nvmlErrorString");
            match f { Some(f) => { let p = f(code); if p.is_null() { format!("error {code}") } else { CStr::from_ptr(p).to_string_lossy().into_owned() } } None => format!("error {code}") }
        }
    }
    fn set_u32(&self, name: &str, d: Dev, v: u32) -> Result<(), String> {
        unsafe { let f: unsafe extern "C" fn(Dev, c_uint) -> c_uint = self.sym(name).ok_or("the driver lacks this setting")?; match f(d, v) { 0 => Ok(()), e => Err(self.error(e)) } }
    }
    fn set_i32(&self, name: &str, d: Dev, v: i32) -> Result<(), String> {
        unsafe { let f: unsafe extern "C" fn(Dev, c_int) -> c_uint = self.sym(name).ok_or("the driver lacks this setting")?; match f(d, v) { 0 => Ok(()), e => Err(self.error(e)) } }
    }

    /// Readings the miner's own statistics do not carry.
    pub fn readings(&self, c: &mut Card) {
        if c.vendor != "NVIDIA" && !c.name.contains("NVIDIA") && !c.name.contains("GeForce") { return; }
        let _g = self.lock.lock().unwrap();
        let Some(d) = self.handle(c.index, &c.bus) else { return };
        unsafe {
            if c.uuid.is_empty() {
                if let Some(f) = self.sym::<unsafe extern "C" fn(Dev, *mut c_char, c_uint) -> c_uint>("nvmlDeviceGetUUID") {
                    let mut b = [0 as c_char; 96];
                    if f(d, b.as_mut_ptr(), 96) == 0 { c.uuid = CStr::from_ptr(b.as_ptr()).to_string_lossy().into_owned(); }
                }
            }
            if c.vram_total_mb.is_none() {
                if let Some(f) = self.sym::<unsafe extern "C" fn(Dev, *mut Memory) -> c_uint>("nvmlDeviceGetMemoryInfo") {
                    let mut m: Memory = std::mem::zeroed();
                    if f(d, &mut m) == 0 { c.vram_total_mb = Some(m.total >> 20); c.vram_used_mb = Some(m.used >> 20); }
                }
            }
            if c.util.is_none() {
                if let Some(f) = self.sym::<unsafe extern "C" fn(Dev, *mut Util) -> c_uint>("nvmlDeviceGetUtilizationRates") {
                    let mut u: Util = std::mem::zeroed();
                    if f(d, &mut u) == 0 { c.util = Some(u.gpu as f64); }
                }
            }
            if c.mem_temp.is_none() {
                if let Some(f) = self.sym::<unsafe extern "C" fn(Dev, c_int, *mut Field) -> c_uint>("nvmlDeviceGetFieldValues") {
                    let mut v: Field = std::mem::zeroed();
                    v.id = FI_MEMORY_TEMP;
                    if f(d, 1, &mut v) == 0 && v.ret == 0 { let t = (v.value & 0xffff_ffff) as f64; if (1.0..150.0).contains(&t) { c.mem_temp = Some(t); } }
                }
            }
        }
        if c.power_limit.is_none() { c.power_limit = self.get_u32("nvmlDeviceGetPowerManagementLimit", d).map(|mw| mw as f64 / 1000.0); }
        if c.bus.is_empty() { if let Some(b) = self.bus_of(d) { c.bus = b; } }
    }

    /// Applies the settings of one card. Every value is checked against the range the card
    /// itself reports, so a wrong or hostile value is refused, not tried.
    pub fn apply(&self, t: &CardTune) -> Result<Saved, String> {
        let _g = self.lock.lock().unwrap();
        let d = self.handle(t.index, &t.bus).ok_or("card not found")?;
        let mut s = Saved { bus: t.bus.clone(), index: t.index, power_mw: None, core_off: None, mem_off: None, capped: false };
        let mut errs: Vec<String> = Vec::new();
        if let Some(w) = t.power_limit_w {
            let mw = w as i64 * 1000;
            match self.range("nvmlDeviceGetPowerManagementLimitConstraints", d) {
                Some((lo, hi)) if mw >= lo && mw <= hi => {
                    // Without the present value there would be nothing to put back later.
                    match self.get_u32("nvmlDeviceGetPowerManagementLimit", d) {
                        None => errs.push("power limit: the card does not report its present limit".into()),
                        before => match self.set_u32("nvmlDeviceSetPowerManagementLimit", d, mw as u32) { Ok(()) => s.power_mw = before, Err(e) => errs.push(format!("power limit {w} W: {e}")) }
                    }
                }
                Some((lo, hi)) => errs.push(format!("power limit {w} W is outside the card's range {}..{} W", lo / 1000, hi / 1000)),
                None => errs.push("power limit: the card reports no range".into()),
            }
        }
        for (v, get, range, set, what) in [
            (t.core_offset_mhz, "nvmlDeviceGetGpcClkVfOffset", "nvmlDeviceGetGpcClkMinMaxVfOffset", "nvmlDeviceSetGpcClkVfOffset", "core clock offset"),
            (t.mem_offset_mhz, "nvmlDeviceGetMemClkVfOffset", "nvmlDeviceGetMemClkMinMaxVfOffset", "nvmlDeviceSetMemClkVfOffset", "memory clock offset"),
        ] {
            let Some(v) = v else { continue };
            match self.range(range, d) {
                Some((lo, hi)) if (v as i64) >= lo && (v as i64) <= hi => {
                    let before = self.get_i32(get, d);
                    if before.is_none() { errs.push(format!("{what}: the card does not report its present offset")); continue; }
                    match self.set_i32(set, d, v) {
                        Ok(()) => { if what.starts_with("core") { s.core_off = before; } else { s.mem_off = before; } }
                        Err(e) => errs.push(format!("{what} {v:+} MHz: {e}")),
                    }
                }
                Some((lo, hi)) => errs.push(format!("{what} {v:+} MHz is outside the card's range {lo:+}..{hi:+} MHz")),
                None => errs.push(format!("{what}: the card reports no range")),
            }
        }
        if let Some(cap) = t.core_cap_mhz {
            if !(300..=4000).contains(&cap) { errs.push(format!("core clock cap {cap} MHz is not a sensible value")); }
            else {
                unsafe {
                    match self.sym::<unsafe extern "C" fn(Dev, c_uint, c_uint) -> c_uint>("nvmlDeviceSetGpuLockedClocks") {
                        Some(f) => match f(d, 0, cap) { 0 => s.capped = true, e => errs.push(format!("core clock cap {cap} MHz: {}", self.error(e))) },
                        None => errs.push("core clock cap: the driver lacks this setting".into()),
                    }
                }
            }
        }
        if errs.is_empty() { Ok(s) } else {
            drop(_g);
            self.restore(&s);
            Err(errs.join("; "))
        }
    }

    pub fn restore(&self, s: &Saved) {
        let _g = self.lock.lock().unwrap();
        let Some(d) = self.handle(s.index, &s.bus) else { return };
        if s.capped {
            unsafe { if let Some(f) = self.sym::<unsafe extern "C" fn(Dev) -> c_uint>("nvmlDeviceResetGpuLockedClocks") { f(d); } }
        }
        if let Some(v) = s.core_off { let _ = self.set_i32("nvmlDeviceSetGpcClkVfOffset", d, v); }
        if let Some(v) = s.mem_off { let _ = self.set_i32("nvmlDeviceSetMemClkVfOffset", d, v); }
        if let Some(v) = s.power_mw { let _ = self.set_u32("nvmlDeviceSetPowerManagementLimit", d, v); }
    }

    pub fn card_count(&self) -> u32 { self.get_count().unwrap_or(0) }
    fn get_count(&self) -> Option<u32> {
        unsafe { let f: unsafe extern "C" fn(*mut c_uint) -> c_uint = self.sym("nvmlDeviceGetCount_v2")?; let mut n = 0; (f(&mut n) == 0).then_some(n) }
    }
}
