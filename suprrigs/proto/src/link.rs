//! Noise XX link over a blocking TCP stream, with read timeouts that never lose bytes.
use crate::{NOISE, PRELUDE};
use serde::{de::DeserializeOwned, Serialize};
use std::io::{self, ErrorKind, Read, Write};
use std::net::TcpStream;
use std::time::Duration;

const CHUNK: usize = 60_000;
const MAX_MSG: usize = 4 << 20;

fn other<E: std::fmt::Display>(e: E) -> io::Error { io::Error::new(ErrorKind::Other, e.to_string()) }

pub fn generate_keypair() -> io::Result<(Vec<u8>, Vec<u8>)> {
    let k = snow::Builder::new(NOISE.parse().map_err(other)?).generate_keypair().map_err(other)?;
    Ok((k.private, k.public))
}

pub struct Link {
    stream: TcpStream,
    noise: snow::TransportState,
    inbuf: Vec<u8>,
    partial: Vec<u8>,
    /// Long-term public key of the other end, proven by the handshake.
    pub remote_key: Vec<u8>,
    pub handshake_hash: Vec<u8>,
}

fn write_frame(s: &mut TcpStream, data: &[u8]) -> io::Result<()> {
    let mut out = Vec::with_capacity(data.len() + 2);
    out.extend_from_slice(&(data.len() as u16).to_be_bytes());
    out.extend_from_slice(data);
    s.write_all(&out)
}

fn read_frame_blocking(s: &mut TcpStream) -> io::Result<Vec<u8>> {
    let mut l = [0u8; 2];
    s.read_exact(&mut l)?;
    let mut b = vec![0u8; u16::from_be_bytes(l) as usize];
    s.read_exact(&mut b)?;
    Ok(b)
}

impl Link {
    /// Miner side. `private` is the miner's long-term key.
    pub fn connect(mut stream: TcpStream, private: &[u8]) -> io::Result<Link> {
        stream.set_nodelay(true).ok();
        stream.set_read_timeout(Some(Duration::from_secs(10)))?;
        stream.set_write_timeout(Some(Duration::from_secs(10)))?;
        stream.write_all(PRELUDE)?;
        let mut hs = snow::Builder::new(NOISE.parse().map_err(other)?)
            .local_private_key(private).build_initiator().map_err(other)?;
        let mut buf = vec![0u8; 1024];
        let n = hs.write_message(&[], &mut buf).map_err(other)?;
        write_frame(&mut stream, &buf[..n])?;
        let m = read_frame_blocking(&mut stream)?;
        hs.read_message(&m, &mut buf).map_err(other)?;
        let n = hs.write_message(&[], &mut buf).map_err(other)?;
        write_frame(&mut stream, &buf[..n])?;
        Self::finish(stream, hs)
    }

    /// Master side.
    pub fn accept(mut stream: TcpStream, private: &[u8]) -> io::Result<Link> {
        stream.set_nodelay(true).ok();
        stream.set_read_timeout(Some(Duration::from_secs(10)))?;
        stream.set_write_timeout(Some(Duration::from_secs(10)))?;
        let mut p = [0u8; 11];
        stream.read_exact(&mut p)?;
        if p != *PRELUDE { return Err(other("not a SuprRigs miner")); }
        let mut hs = snow::Builder::new(NOISE.parse().map_err(other)?)
            .local_private_key(private).build_responder().map_err(other)?;
        let mut buf = vec![0u8; 1024];
        let m = read_frame_blocking(&mut stream)?;
        hs.read_message(&m, &mut buf).map_err(other)?;
        let n = hs.write_message(&[], &mut buf).map_err(other)?;
        write_frame(&mut stream, &buf[..n])?;
        let m = read_frame_blocking(&mut stream)?;
        hs.read_message(&m, &mut buf).map_err(other)?;
        Self::finish(stream, hs)
    }

    fn finish(stream: TcpStream, hs: snow::HandshakeState) -> io::Result<Link> {
        let remote_key = hs.get_remote_static().ok_or_else(|| other("no remote key"))?.to_vec();
        let handshake_hash = hs.get_handshake_hash().to_vec();
        let noise = hs.into_transport_mode().map_err(other)?;
        Ok(Link { stream, noise, inbuf: Vec::new(), partial: Vec::new(), remote_key, handshake_hash })
    }

    pub fn send<T: Serialize>(&mut self, msg: &T) -> io::Result<()> {
        let data = serde_json::to_vec(msg).map_err(other)?;
        let mut chunks = data.chunks(CHUNK).peekable();
        let mut ct = vec![0u8; CHUNK + 64];
        let mut plain = Vec::with_capacity(CHUNK + 1);
        while let Some(c) = chunks.next() {
            plain.clear();
            plain.push(chunks.peek().is_some() as u8);
            plain.extend_from_slice(c);
            let n = self.noise.write_message(&plain, &mut ct).map_err(other)?;
            write_frame(&mut self.stream, &ct[..n])?;
        }
        Ok(())
    }

    /// Waits up to `wait` for one message. `Ok(None)` = nothing complete yet.
    pub fn recv<T: DeserializeOwned>(&mut self, wait: Duration) -> io::Result<Option<T>> {
        self.stream.set_read_timeout(Some(wait.max(Duration::from_millis(1))))?;
        loop {
            while self.inbuf.len() >= 2 {
                let l = u16::from_be_bytes([self.inbuf[0], self.inbuf[1]]) as usize;
                if self.inbuf.len() < 2 + l { break; }
                let frame: Vec<u8> = self.inbuf.drain(..2 + l).skip(2).collect();
                let mut plain = vec![0u8; frame.len()];
                let n = self.noise.read_message(&frame, &mut plain).map_err(other)?;
                if n == 0 { return Err(other("empty frame")); }
                self.partial.extend_from_slice(&plain[1..n]);
                if self.partial.len() > MAX_MSG { return Err(other("message too large")); }
                if plain[0] == 0 {
                    let msg = serde_json::from_slice(&self.partial).map_err(other);
                    self.partial.clear();
                    return msg.map(Some);
                }
            }
            let mut tmp = [0u8; 16384];
            match self.stream.read(&mut tmp) {
                Ok(0) => return Err(io::Error::new(ErrorKind::UnexpectedEof, "closed")),
                Ok(n) => self.inbuf.extend_from_slice(&tmp[..n]),
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted) => return Ok(None),
                Err(e) => return Err(e),
            }
        }
    }

    pub fn peer(&self) -> Option<std::net::SocketAddr> { self.stream.peer_addr().ok() }
}
