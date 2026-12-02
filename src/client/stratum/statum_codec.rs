use bytes::BytesMut;
use log::error;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use serde_repr::*;
use std::fmt::{Display, Formatter};
use std::{fmt, io};
use tokio_util::codec::{Decoder, Encoder, LinesCodec};

/// Keeping a finite frame cap prevents a peer from making `LinesCodec` buffer an unbounded line
/// before a newline arrives. It must still hold the largest legitimate message: a post-H14
/// `mining.ai_request` carries the prompt base64-encoded, and a private prompt may inflate up to
/// `slm::MAX_INFERENCE_PROMPT_BYTES` (1 MiB) -> ~1.34 MiB of base64 plus JSON. The old 64 KiB cap
/// was below a full 64 KiB private request and made the miner drop its pool connection on one.
pub(crate) const MAX_STRATUM_LINE_BYTES: usize = 2 * 1024 * 1024;

/// `mining.ai_request` params: the positional 7-tuple, and the optional 0.15.3 trace object.
#[derive(Debug, Clone)]
pub struct AiRequestParams {
    pub fields: (String, String, String, String, String, u32, String),
    pub ext: Option<Value>,
}

impl<'de> Deserialize<'de> for AiRequestParams {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        use serde::de::Error;
        let v: Vec<Value> = Vec::deserialize(d)?;
        if v.len() != 7 && v.len() != 8 {
            return Err(D::Error::custom(format!("mining.ai_request takes 7 or 8 params, got {}", v.len())));
        }
        let s = |i: usize| v[i].as_str().map(str::to_string).ok_or_else(|| D::Error::custom(format!("mining.ai_request param {i} must be a string")));
        let n = v[5]
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| D::Error::custom("mining.ai_request max_tokens must be a u32"))?;
        Ok(Self { fields: (s(0)?, s(1)?, s(2)?, s(3)?, s(4)?, n, s(6)?), ext: v.get(7).cloned().filter(|x| !x.is_null()) })
    }
}

impl Serialize for AiRequestParams {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        let f = &self.fields;
        let mut v = vec![
            Value::from(f.0.clone()),
            Value::from(f.1.clone()),
            Value::from(f.2.clone()),
            Value::from(f.3.clone()),
            Value::from(f.4.clone()),
            Value::from(f.5),
            Value::from(f.6.clone()),
        ];
        if let Some(e) = &self.ext {
            v.push(e.clone());
        }
        v.serialize(ser)
    }
}

#[derive(Serialize_repr, Deserialize_repr, Debug, Clone)]
#[repr(u8)]
pub enum ErrorCode {
    Unknown = 20,
    JobNotFound = 21,
    DuplicateShare = 22,
    LowDifficultyShare = 23,
    Unauthorized = 24,
    NotSubscribed = 25,
    /// miner → pool reply to a `mining.ai_request`: every card that serves the requested model is
    /// already running an inference, so this rig will not answer it. The pool should re-dispatch.
    Busy = 46,
}

impl Display for ErrorCode {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match &self {
            ErrorCode::Unknown => write!(f, "Unknown"),
            ErrorCode::JobNotFound => write!(f, "JobNotFound"),
            ErrorCode::DuplicateShare => write!(f, "DuplicateShare"),
            ErrorCode::LowDifficultyShare => write!(f, "LowDifficultyShare"),
            ErrorCode::Unauthorized => write!(f, "Unauthorized"),
            ErrorCode::NotSubscribed => write!(f, "NotSubscribed"),
            ErrorCode::Busy => write!(f, "Busy"),
        }
    }
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub(crate) struct StratumError(pub(crate) ErrorCode, pub(crate) String, #[serde(default)] pub(crate) Option<Value>);

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(untagged)]
pub(crate) enum MiningNotify {
    // 5-element: job_id, header_hash, timestamp, daa_score, task (AiRequest payload).
    // The pool sends the task as a JSON OBJECT directly (the locked H6 contract), so this is a
    // `Value`; a legacy double-encoded JSON string still deserializes as `Value::String` and is
    // unwrapped at the call site. Typing this as `String` (the old assumption) made the whole
    // `mining.notify` line fail untagged deserialization when the pool sent an object.
    // ── keryx-stratum-v3 ─────────────────────────────────────────────────────
    // V3 = V2 plus `block_bits: u32` (the block's own compact target) after the
    // daa_score. Mining remains governed by the pool-assigned share target;
    // `block_bits` is retained independently so a submitted share can be tested
    // exactly against its own job's immutable network target.
    //
    // These MUST stay ABOVE the V2 variants. `serde(untagged)` tries variants in
    // declaration order, and our 5-element V2 arm ends in `Value`, which matches
    // ANY JSON type including the V3 integer — so a V2-first ordering swallows
    // every V3 notify and then fails downstream with
    // "failed to parse task JSON: invalid type: integer". (Upstream ends theirs
    // in `String`, so they never hit this.) V3 first = the u32 is tried first and
    // a real task object still falls through to the V2 arm.
    // ── keryx-stratum-v4 (H15) ───────────────────────────────────────────────
    // V4 = job_id, FULL prost RpcBlockHeader as hex, timestamp, daa_score, block_bits, window_seed
    // hex ("" when the pool has none). Field 1 is a STRING where every v3/v2 arm has a [u64;4] array,
    // so an untagged match of a string at slot 1 can only be V4 and a v3 array falls through below.
    // MUST stay FIRST. The miner decodes the header and computes the pre-PoW hash ITSELF (§4.3).
    MiningNotifyV4((String, String, u64, u64, u32, String)),
    MiningNotifyWithTaskV3((String, [u64; 4], u64, u64, u32, Value)),
    MiningNotifyShortV3((String, [u64; 4], u64, u64, u32)),
    MiningNotifyWithTask((String, [u64; 4], u64, u64, Value)),
    MiningNotifyShortV2((String, [u64; 4], u64, u64)),
    MiningNotifyShort((String, [u64; 4], u64)),
    MiningNotifyLong((String, String, String, String, Vec<String>, String, String, String, bool)),
}

impl MiningNotify {
    /// The pool's job id of any notify shape.
    pub(crate) fn job_id(&self) -> &str {
        match self {
            MiningNotify::MiningNotifyV4((id, ..))
            | MiningNotify::MiningNotifyWithTaskV3((id, ..))
            | MiningNotify::MiningNotifyShortV3((id, ..))
            | MiningNotify::MiningNotifyWithTask((id, ..))
            | MiningNotify::MiningNotifyShortV2((id, ..))
            | MiningNotify::MiningNotifyShort((id, ..))
            | MiningNotify::MiningNotifyLong((id, ..)) => id,
        }
    }
}

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(untagged)]
pub enum MiningSubmit {
    // 8-element (PoM + H6 UNSIGNED AiResponse, service-bond era): address, job_id, nonce, opoi_tag,
    // ipfs_cid, pom_proof_hex, reqId, response_length (token count = answer.split_whitespace().count()).
    // Sent at/after the PoM v3 gate when a CID (an answer) is present. The POOL — not the miner —
    // builds the coinbase and therefore signs the V2 AiResponse with the POOL's escrow key over the
    // exact 78 v1 bytes; `response_length` MUST be transmitted (not re-derived) because it is one of
    // those signed bytes, and `reqId` echoes the dispatched request so the pool can match it. The
    // trailing u32 makes this arity-8 shape distinct from any all-string tuple; listed first so
    // untagged deserialization never mistakes it for the 6-element PoM submit.
    MiningSubmitWithUnsignedResponse((String, String, String, String, String, String, String, u32)),
    // 7-element (PoM + H15 block task): address, job_id, nonce, opoi_tag, ipfs_cid (or ""),
    // pom_proof_hex, task_root_hex. `task_root_hex` is the 32-byte block-task root the device
    // committed into the header it hashed, so the pool can recompute the pre-PoW and block hashes
    // (it cannot derive it from the proof). All-string arity-7; above the 6-element PoM arm so
    // untagged picks it for a 7-tuple. Sent only when a v4 job produced a task_root.
    MiningSubmitWithPomTask((String, String, String, String, String, String, String)),
    // 6-element (PoM, post-fork): address, job_id, nonce, opoi_tag, ipfs_cid (or ""),
    // pom_proof_hex. Fixed slot layout — CID stays at params[4] even when empty so the
    // proof is always params[5]. See POM_STRATUM_RECIPE.md (pool side reconciled).
    MiningSubmitWithPom((String, String, String, String, String, String)),
    // 5-element: address, job_id, nonce, opoi_tag, ipfs_cid (Phase 2 full inference submit)
    MiningSubmitWithCID((String, String, String, String, String)),
    MiningSubmitWithTag((String, String, String, String)), // address, job_id, nonce, opoi_tag
    MiningSubmitShort((String, String, String)),
}

/// Interactive chat inference request (pool → miner, `mining.inference_request`). Off-chain
/// product path — NOT the consensus AiResponse flow: no tx, no escrow, text returned inline. The
/// `params` value is this object directly (not wrapped in an array).
#[derive(Serialize, Deserialize, Debug, Clone)]
pub(crate) struct InferenceRequestParams {
    #[serde(rename = "reqId")]
    pub req_id: String,
    /// 64-hex tier model id the chat should be answered by.
    pub model_id: String,
    pub prompt: String,
    pub max_tokens: usize,
    #[serde(default)]
    pub stream: bool,
    /// Wall-clock budget the pool allots for routing this chat to a free card (ms). 0/absent ⇒ the
    /// router's default (30s). If every eligible card stays busy past it, the miner replies busy.
    #[serde(default)]
    pub deadline_ms: u64,
}

/// Interactive chat inference result (miner → pool, `mining.inference_result`). On success:
/// `{ reqId, ok:true, text, tokens, ms }`; on failure/timeout/unready-model: `{ reqId, ok:false,
/// error }`. Optional fields are omitted when absent so both shapes serialize cleanly.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub(crate) struct InferenceResultParams {
    #[serde(rename = "reqId")]
    pub req_id: String,
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub ms: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub error: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(untagged)]
pub enum MiningSubscribe {
    MiningSubscribeDefault((String,)),
    MiningSubscribeOptions((String, String)),
    /// User agent, DAA capability and one extension request such as `keryx.notify_encoding=zstd`.
    MiningSubscribeOptions3((String, String, String)),
}

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(untagged)]
pub enum SetExtranonce {
    SetExtranoncePlain((String, u32)),
    SetExtranoncePlainEth((String,)),
}

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(tag = "method", content = "params")]
pub(crate) enum StratumCommand {
    #[serde(rename = "mining.set_extranonce", alias = "set_extranonce")]
    SetExtranonce(SetExtranonce),
    #[serde(rename = "mining.set_difficulty")]
    MiningSetDifficulty((f32,)),
    #[serde(rename = "mining.notify")]
    MiningNotify(MiningNotify),
    #[serde(rename = "mining.subscribe")]
    Subscribe(MiningSubscribe),
    #[serde(rename = "mining.authorize")]
    Authorize((String, String)),
    #[serde(rename = "mining.submit")]
    MiningSubmit(MiningSubmit),
    // Phase 2 OPoI: miner → bridge — declare loaded SLM model IDs (sent after authorize)
    #[serde(rename = "mining.declare_capabilities")]
    MiningDeclareCapabilities(Vec<String>),
    // Telemetry (v0.7.0): miner → pool — STATIC rig identity, sent once after subscribe. params =
    // [ hello-object ]. DISPLAY/OPS ONLY (spoofable). Best-effort; pool may reply error 20.
    #[serde(rename = "mining.hello")]
    MiningHello((Value,)),
    // Telemetry (v0.7.0): miner → pool — DYNAMIC per-GPU metrics, sent periodically. params =
    // [ metrics-object ]. DISPLAY/OPS ONLY (spoofable).
    #[serde(rename = "mining.telemetry")]
    MiningTelemetry((Value,)),
    // Pool-dispatched AI inference (upstream 2cf7ab5; the H14 private-inference pool path): pool →
    // miner [task_id, txid, request_hash, model_id_hex, prompt_b64, max_tokens, reward] plus, from
    // 0.15.3, an OPTIONAL 8th object `{"trace":{"tier","prompt_len","chain","attention"}}` asking for
    // an H15 traced answer.
    #[serde(rename = "mining.ai_request")]
    MiningAiRequest(AiRequestParams),
    // miner → pool [worker, task_id, request_hash, model_id_hex, answer_b64] plus, for a traced
    // answer, a 6th object `{"trace": hex TraceCommitment, "body": hex answer::encode(text, ids)}`.
    #[serde(rename = "mining.ai_response")]
    MiningAiResponse(Vec<Value>),
    // 0.15.3: pool → miner — build the opening of a traced answer this rig produced:
    // [request_hash, response_txid, seed_hex, attention_path (array of u64), prev_partials_hex].
    #[serde(rename = "mining.ai_opening")]
    MiningAiOpening(Vec<Value>),
    // miner → pool [worker, request_hash, response_txid, attention_path, body_hex, error].
    #[serde(rename = "mining.ai_opening_result")]
    MiningAiOpeningResult(Vec<Value>),
    // Phase 2 OPoI: bridge → miner — "model_id_hex:nonce_hex" capability challenge
    #[serde(rename = "mining.challenge")]
    MiningChallenge((String, String)),
    // Phase 2 OPoI: miner → bridge — [model_id_hex, nonce_hex, result_text] challenge
    // response. The nonce is echoed back so the bridge can reject replayed/stale responses.
    #[serde(rename = "mining.challenge_response")]
    MiningChallengeResponse((String, String, String)),
    // H6 interactive chat (protocol extension): pool → miner — off-chain, low-latency inference
    // request. `params` is the object itself (reqId/model_id/prompt/max_tokens/stream). Separate
    // from consensus AiResponse; the miner answers inline via `mining.inference_result`.
    #[serde(rename = "mining.inference_request")]
    MiningInferenceRequest(InferenceRequestParams),
    // H6 interactive chat (protocol extension): miner → pool — the chat answer (text inline) or an
    // error. `params` is the object itself (reqId/ok/text/tokens/ms | reqId/ok/error).
    #[serde(rename = "mining.inference_result")]
    MiningInferenceResult(InferenceResultParams),
    /*#[serde(rename = "mining.submit_hashrate")]
    MiningSubmitHashrate {
        params: (String, String),
        worker: String,
    },*/ //{"id":9,"method":"mining.submit_hashrate","jsonrpc":"2.0","worker":"rig","params":["0x00000000000000000000000000000000","0x85198cd10b915d560722cdfdf490d4d93892d2cc3fa5f2ff2195d499d04ee54c"]}
}

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(untagged)]
pub(crate) enum StratumResult {
    Plain(Option<bool>),
    Eth((bool, String)),
    Subscribe((Vec<(String, String)>, String, u32)),
}

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(untagged)]
pub(crate) enum StratumLinePayload {
    StratumCommand(StratumCommand),
    StratumResult { result: StratumResult },
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub(crate) struct StratumLine {
    pub(crate) id: Option<u32>,
    #[serde(flatten)]
    pub(crate) payload: StratumLinePayload,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) jsonrpc: Option<String>,
    pub(crate) error: Option<StratumError>,
}

impl StratumLine {
    /// Error reply to the pool's command `id` (`{"id":id,"result":null,"error":[code,msg,null]}`).
    pub(crate) fn error_reply(id: u32, code: ErrorCode, message: &str) -> Self {
        Self {
            id: Some(id),
            payload: StratumLinePayload::StratumResult { result: StratumResult::Plain(None) },
            jsonrpc: Some("2.0".into()),
            error: Some(StratumError(code, message.into(), None)),
        }
    }
}

/// An error occurred while encoding or decoding a line.
#[derive(Debug)]
#[allow(dead_code)]
pub(crate) enum NewLineJsonCodecError {
    JsonParseError(String),
    JsonEncodeError,
    LineSplitError,
    LineEncodeError,
    Io(io::Error),
}

impl fmt::Display for NewLineJsonCodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Some error occured")
    }
}
impl From<io::Error> for NewLineJsonCodecError {
    fn from(e: io::Error) -> NewLineJsonCodecError {
        NewLineJsonCodecError::Io(e)
    }
}
impl std::error::Error for NewLineJsonCodecError {}

impl From<(String, String)> for NewLineJsonCodecError {
    fn from(e: (String, String)) -> Self {
        NewLineJsonCodecError::JsonParseError(format!("{}: {}", e.0, e.1))
    }
}

pub(crate) struct NewLineJsonCodec {
    lines_codec: LinesCodec,
}

impl NewLineJsonCodec {
    pub fn new() -> Self {
        Self { lines_codec: LinesCodec::new_with_max_length(MAX_STRATUM_LINE_BYTES) }
    }
}

impl Decoder for NewLineJsonCodec {
    type Item = StratumLine;
    type Error = NewLineJsonCodecError;

    fn decode(&mut self, src: &mut BytesMut) -> Result<Option<Self::Item>, Self::Error> {
        loop {
            match self.lines_codec.decode(src) {
                Ok(Some(s)) => {
                    return serde_json::from_str::<StratumLine>(s.as_str())
                        .map_err(|e| (e.to_string(), s).into())
                        .map(Some)
                }
                // One oversized line is dropped, not the connection: LinesCodec discards the rest
                // of that line and resumes at the next newline. Ending the stream here used to cost
                // a full reconnect (and every in-flight share) for a single too-large message.
                Err(tokio_util::codec::LinesCodecError::MaxLineLengthExceeded) => {
                    log::warn!(
                        "stratum: dropped a pool message longer than {} bytes (connection kept)",
                        MAX_STRATUM_LINE_BYTES
                    );
                    continue;
                }
                Err(_) => return Err(NewLineJsonCodecError::LineSplitError),
                Ok(None) => return Ok(None),
            }
        }
    }

    fn decode_eof(&mut self, buf: &mut BytesMut) -> Result<Option<Self::Item>, Self::Error> {
        match self.lines_codec.decode_eof(buf) {
            Ok(Some(s)) => serde_json::from_str(s.as_str()).map_err(|e| (e.to_string(), s).into()),
            Err(_) => Err(NewLineJsonCodecError::LineSplitError),
            _ => Ok(None),
        }
    }
}

impl Encoder<StratumLine> for NewLineJsonCodec {
    type Error = NewLineJsonCodecError;

    fn encode(&mut self, item: StratumLine, dst: &mut BytesMut) -> Result<(), Self::Error> {
        match serde_json::to_string(&item) {
            Ok(json) => self.lines_codec.encode(json, dst).map_err(|_| NewLineJsonCodecError::LineEncodeError),
            Err(e) => {
                error!("Error! {:?}", e);
                Err(NewLineJsonCodecError::JsonEncodeError)
            }
        }
    }
}

impl Default for NewLineJsonCodec {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drops_an_oversized_line_and_keeps_decoding() {
        // Never buffers past the cap, never ends the connection: the oversized line is discarded
        // up to its newline and the next message decodes normally.
        let mut codec = NewLineJsonCodec::new();
        let mut bytes = BytesMut::from(vec![b'x'; MAX_STRATUM_LINE_BYTES + 1].as_slice());
        assert!(matches!(codec.decode(&mut bytes), Ok(None)));
        assert!(bytes.is_empty());
        bytes.extend_from_slice(b"xxxx\n{\"id\":1,\"result\":true,\"error\":null}\n");
        assert!(matches!(codec.decode(&mut bytes), Ok(Some(_))));
    }

    #[test]
    fn accepts_a_full_size_private_ai_request() {
        // 1 MiB prompt (the inflate bound) base64-encoded inside a mining.ai_request line.
        use base64::Engine as _;
        let prompt = "a".repeat(1 << 20);
        let b64 = base64::engine::general_purpose::STANDARD.encode(prompt);
        let h = "ab".repeat(32);
        let line = format!(
            "{{\"id\":null,\"method\":\"mining.ai_request\",\"params\":[\"{h}\",\"{h}\",\"{h}\",\"{h}\",\"{b64}\",64,\"200000000\"]}}\n"
        );
        assert!(line.len() < MAX_STRATUM_LINE_BYTES);
        let mut codec = NewLineJsonCodec::new();
        let mut bytes = BytesMut::from(line.as_bytes());
        assert!(matches!(codec.decode(&mut bytes), Ok(Some(_))));
    }

    /// H6 unsigned AiResponse submit: the wire must be exactly
    /// [address, job_id, nonce, opoi_tag, ipfs_cid, pom_proof_hex, reqId, response_length]
    /// with response_length as a JSON number, and must round-trip back to the same variant.
    #[test]
    fn unsigned_response_submit_roundtrip() {
        let line = StratumLine {
            id: Some(7),
            payload: StratumLinePayload::StratumCommand(StratumCommand::MiningSubmit(
                MiningSubmit::MiningSubmitWithUnsignedResponse((
                    "keryx:qaddr".to_string(),
                    "job_500000".to_string(),
                    "00000000deadbeef".to_string(),
                    "opoitag".to_string(),
                    "QmCidV0".to_string(),
                    "aabbcc".to_string(),
                    "req-42".to_string(),
                    17u32,
                )),
            )),
            jsonrpc: None,
            error: None,
        };

        let json = serde_json::to_string(&line).unwrap();
        // Exact wire shape: params is an 8-element array, reqId at [6], response_length (number) at [7].
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(v["method"], "mining.submit");
        let params = v["params"].as_array().unwrap();
        assert_eq!(params.len(), 8);
        assert_eq!(params[0], "keryx:qaddr");
        assert_eq!(params[4], "QmCidV0");
        assert_eq!(params[5], "aabbcc");
        assert_eq!(params[6], "req-42");
        assert_eq!(params[7], 17); // JSON number, not string
        assert!(params[7].is_u64());

        // Round-trips back to the same variant with identical fields.
        let back: StratumLine = serde_json::from_str(&json).unwrap();
        match back.payload {
            StratumLinePayload::StratumCommand(StratumCommand::MiningSubmit(
                MiningSubmit::MiningSubmitWithUnsignedResponse((addr, job, nonce, tag, cid, proof, rid, len)),
            )) => {
                assert_eq!(addr, "keryx:qaddr");
                assert_eq!(job, "job_500000");
                assert_eq!(nonce, "00000000deadbeef");
                assert_eq!(tag, "opoitag");
                assert_eq!(cid, "QmCidV0");
                assert_eq!(proof, "aabbcc");
                assert_eq!(rid, "req-42");
                assert_eq!(len, 17u32);
            }
            other => panic!("wrong variant: {:?}", other),
        }
    }

    /// The plain 6-element PoM submit must still decode as `MiningSubmitWithPom` (not mistaken for
    /// the new 8-element unsigned-response shape).
    #[test]
    fn plain_pom_submit_still_decodes() {
        let raw = r#"{"id":1,"method":"mining.submit","params":["addr","job","nonce","tag","","aabb"],"error":null}"#;
        let line: StratumLine = serde_json::from_str(raw).unwrap();
        match line.payload {
            StratumLinePayload::StratumCommand(StratumCommand::MiningSubmit(MiningSubmit::MiningSubmitWithPom(_))) => {}
            other => panic!("expected MiningSubmitWithPom, got {:?}", other),
        }
    }

    /// `mining.inference_request` (pool → miner): params is the object itself; decodes the fields.
    #[test]
    fn inference_request_decode() {
        let raw = r#"{"id":null,"method":"mining.inference_request","params":{"reqId":"c-1","model_id":"aa","prompt":"hi","max_tokens":128,"stream":false},"error":null}"#;
        let line: StratumLine = serde_json::from_str(raw).unwrap();
        match line.payload {
            StratumLinePayload::StratumCommand(StratumCommand::MiningInferenceRequest(p)) => {
                assert_eq!(p.req_id, "c-1");
                assert_eq!(p.model_id, "aa");
                assert_eq!(p.prompt, "hi");
                assert_eq!(p.max_tokens, 128);
                assert!(!p.stream);
            }
            other => panic!("expected MiningInferenceRequest, got {:?}", other),
        }
    }

    /// `mining.inference_result` (miner → pool): OK shape carries text/tokens/ms and no error;
    /// error shape carries error and omits text/tokens/ms. Both round-trip.
    #[test]
    fn inference_result_roundtrip() {
        // success
        let ok = StratumLine {
            id: None,
            payload: StratumLinePayload::StratumCommand(StratumCommand::MiningInferenceResult(InferenceResultParams {
                req_id: "c-1".to_string(),
                ok: true,
                text: Some("hello world".to_string()),
                tokens: Some(2),
                ms: Some(42),
                error: None,
            })),
            jsonrpc: None,
            error: None,
        };
        let json = serde_json::to_string(&ok).unwrap();
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(v["method"], "mining.inference_result");
        assert_eq!(v["params"]["reqId"], "c-1");
        assert_eq!(v["params"]["ok"], true);
        assert_eq!(v["params"]["text"], "hello world");
        assert_eq!(v["params"]["tokens"], 2);
        assert_eq!(v["params"]["ms"], 42);
        assert!(v["params"].get("error").is_none()); // omitted when None
        let back: StratumLine = serde_json::from_str(&json).unwrap();
        match back.payload {
            StratumLinePayload::StratumCommand(StratumCommand::MiningInferenceResult(p)) => {
                assert!(p.ok);
                assert_eq!(p.text.as_deref(), Some("hello world"));
                assert_eq!(p.tokens, Some(2));
                assert_eq!(p.ms, Some(42));
                assert!(p.error.is_none());
            }
            other => panic!("wrong variant: {:?}", other),
        }

        // failure
        let err = StratumLine {
            id: None,
            payload: StratumLinePayload::StratumCommand(StratumCommand::MiningInferenceResult(InferenceResultParams {
                req_id: "c-2".to_string(),
                ok: false,
                text: None,
                tokens: None,
                ms: None,
                error: Some("model not ready".to_string()),
            })),
            jsonrpc: None,
            error: None,
        };
        let json = serde_json::to_string(&err).unwrap();
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(v["params"]["ok"], false);
        assert_eq!(v["params"]["error"], "model not ready");
        assert!(v["params"].get("text").is_none()); // omitted when None
    }

    /// keryx-stratum-v3 notify dispatch — guards the `serde(untagged)` DECLARATION ORDER.
    ///
    /// This is the exact bug that made v0.12.7 fail against a v3 pool: our 5-element V2 arm ends in
    /// `Value`, which matches ANY JSON type including the V3 integer, so a V2-first ordering
    /// swallowed every V3 notify and then died downstream with
    /// "failed to parse task JSON: invalid type: integer". These cases fail if anyone reorders the
    /// enum (or retypes the task field) in a way that reintroduces it.
    #[test]
    fn mining_notify_v3_and_v2_dispatch_by_shape() {
        let hash = "[1,2,3,4]";
        let parse = |params: String| -> MiningNotify {
            serde_json::from_str::<MiningNotify>(&params).expect("notify must deserialize")
        };

        // 6 elements, numeric 5th + task object -> V3 with task
        match parse(format!(r#"["job1",{hash},111,222,490707704,{{"m":"x"}}]"#)) {
            MiningNotify::MiningNotifyWithTaskV3((id, _, ts, daa, bits, task)) => {
                assert_eq!((id.as_str(), ts, daa, bits), ("job1", 111, 222, 490707704));
                assert!(task.is_object(), "task must survive as an object");
            }
            other => panic!("6-element notify must be WithTaskV3, got {other:?}"),
        }

        // 5 elements, NUMERIC 5th -> V3 short (this is the one V2-first ordering steals)
        match parse(format!(r#"["job2",{hash},333,444,490707704]"#)) {
            MiningNotify::MiningNotifyShortV3((id, _, ts, daa, bits)) => {
                assert_eq!((id.as_str(), ts, daa, bits), ("job2", 333, 444, 490707704));
            }
            other => panic!("5-element NUMERIC notify must be ShortV3, got {other:?}"),
        }

        // 5 elements, OBJECT 5th -> V2 with task (must still fall through past the V3 arms)
        match parse(format!(r#"["job3",{hash},555,666,{{"m":"y"}}]"#)) {
            MiningNotify::MiningNotifyWithTask((id, _, ts, daa, task)) => {
                assert_eq!((id.as_str(), ts, daa), ("job3", 555, 666));
                assert!(task.is_object());
            }
            other => panic!("5-element OBJECT notify must be WithTask, got {other:?}"),
        }

        // 4 elements -> V2 short, unchanged
        match parse(format!(r#"["job4",{hash},777,888]"#)) {
            MiningNotify::MiningNotifyShortV2((id, _, ts, daa)) => {
                assert_eq!((id.as_str(), ts, daa), ("job4", 777, 888));
            }
            other => panic!("4-element notify must be ShortV2, got {other:?}"),
        }
    }

    /// v4 (H15): a notify whose field 1 is a STRING (the prost header hex) must match
    /// `MiningNotifyV4` and never a v3 arm, and a v3 notify (field 1 = array) must still NOT match
    /// v4. The 7-tuple submit must round-trip as `MiningSubmitWithPomTask`.
    #[test]
    fn mining_notify_v4_and_submit_task_roundtrip() {
        // v4: string at slot 1 -> MiningNotifyV4
        let v4 = serde_json::from_str::<MiningNotify>(
            r#"["jobV4","0a02deadbeef",111,222,490707704,"ff00ff00"]"#,
        )
        .expect("v4 notify must deserialize");
        match v4 {
            MiningNotify::MiningNotifyV4((id, header_hex, ts, daa, bits, seed)) => {
                assert_eq!((id.as_str(), ts, daa, bits, seed.as_str()), ("jobV4", 111, 222, 490707704, "ff00ff00"));
                assert_eq!(header_hex, "0a02deadbeef");
            }
            other => panic!("string-at-slot-1 notify must be V4, got {other:?}"),
        }
        // empty window seed stays a valid v4 line
        assert!(matches!(
            serde_json::from_str::<MiningNotify>(r#"["j","00",1,2,3,""]"#).unwrap(),
            MiningNotify::MiningNotifyV4(_)
        ));
        // v3 (array at slot 1) must NOT be mistaken for v4
        assert!(!matches!(
            serde_json::from_str::<MiningNotify>(r#"["j3",[1,2,3,4],5,6,490707704]"#).unwrap(),
            MiningNotify::MiningNotifyV4(_)
        ));
        // 7-tuple submit round-trips as MiningSubmitWithPomTask
        let s = MiningSubmit::MiningSubmitWithPomTask((
            "addr".into(), "job".into(), "000000000000002a".into(), "tag".into(), "".into(), "abcd".into(), "ff".repeat(32),
        ));
        let json = serde_json::to_string(&s).unwrap();
        match serde_json::from_str::<MiningSubmit>(&json).unwrap() {
            MiningSubmit::MiningSubmitWithPomTask((a, _, n, _, _, p, root)) => {
                assert_eq!((a.as_str(), n.as_str(), p.as_str()), ("addr", "000000000000002a", "abcd"));
                assert_eq!(root.len(), 64);
            }
            other => panic!("7-tuple submit must be WithPomTask, got {other:?}"),
        }
    }
}

#[cfg(test)]
mod busy_reply_tests {
    use super::*;

    #[test]
    fn busy_reply_wire_format() {
        let line = StratumLine::error_reply(17, ErrorCode::Busy, "busy: all eligible GPUs are running inference");
        let json = serde_json::to_value(&line).unwrap();
        assert_eq!(json["id"], 17);
        assert!(json["result"].is_null());
        assert_eq!(json["error"][0], 46);
        assert_eq!(json["error"][1], "busy: all eligible GPUs are running inference");
        assert!(json["error"][2].is_null());
        assert!(json.get("method").is_none());
    }

    #[test]
    fn pool_reply_with_code_46_parses() {
        let line: StratumLine = serde_json::from_str(r#"{"id":5,"result":null,"error":[46,"busy",null]}"#).unwrap();
        assert!(matches!(line.error, Some(StratumError(ErrorCode::Busy, _, _))));
    }
}
