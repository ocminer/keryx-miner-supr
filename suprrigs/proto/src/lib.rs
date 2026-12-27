//! SuprRigs wire protocol, shared by the master (suprrigs) and the miner side (agent).
//!
//! Transport: TCP. The miner connects out to the master, sends the clear line `SUPRRIGS/1\n`,
//! then both run a Noise XX handshake with their long-term static keys (= their identities).
//! Every later message is JSON inside Noise transport frames, so it is encrypted and bound to
//! the two identities; a third host cannot read, replay or inject anything.
pub mod link;
pub mod msg;

pub const PROTO: u32 = 1;
pub const PRELUDE: &[u8] = b"SUPRRIGS/1\n";
pub const NOISE: &str = "Noise_XX_25519_ChaChaPoly_BLAKE2s";
/// TCP port of the master for miners, and UDP port of its discovery beacon.
pub const LINK_PORT: u16 = 8421;
pub const WEB_PORT: u16 = 8420;
pub const BEACON_MAGIC: &str = "suprrigs-beacon-1";
pub const BEACON_GROUP: [u8; 4] = [239, 255, 84, 21];

/// Short fingerprint of a public key, for people: `ab12-cd34-ef56-0789`.
pub fn fingerprint(public: &[u8]) -> String {
    use blake2::{Blake2s256, Digest};
    let h = Blake2s256::digest(public);
    let x = hex::encode(&h[..8]);
    format!("{}-{}-{}-{}", &x[0..4], &x[4..8], &x[8..12], &x[12..16])
}

/// Six-digit pairing code both ends derive from the handshake. A host in the middle would have
/// two different handshakes and so two different codes.
pub fn pairing_code(handshake_hash: &[u8]) -> String {
    use blake2::{Blake2s256, Digest};
    let mut h = Blake2s256::new();
    h.update(b"suprrigs-pairing-code-1");
    h.update(handshake_hash);
    let d = h.finalize();
    let n = u32::from_be_bytes([d[0], d[1], d[2], d[3]]) % 1_000_000;
    format!("{:03}-{:03}", n / 1000, n % 1000)
}
