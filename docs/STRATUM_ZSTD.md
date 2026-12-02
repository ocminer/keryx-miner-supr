# zstd on the stratum connection

Two things on a Keryx pool connection are large: the block header in every `mining.notify`
(10–52 KB as hex, about twice a second) and the proof in every `mining.submit` (330–490 KB raw).
The miner can carry both zstd-compressed. Neither changes what is mined or proven: after decoding,
the bytes are the ones that would have travelled as hex.

## Job headers (pool → miner)

- The miner adds a third parameter to `mining.subscribe`: `"keryx.notify_encoding=zstd"`.
- A pool that supports it confirms with `["keryx.notify_encoding","zstd"]` in the subscribe result
  and may then send `mining.notify` params[1] as `"zstd:" + base64` (standard alphabet, padded) of
  one zstd frame holding the raw header bytes. Plain hex stays valid for every single job; the
  miner decides by the `zstd:` tag, not by the confirmation.
- A decoded header is limited to 1 MiB. A frame that would expand beyond that is refused without
  being unpacked.
- One undecodable header: that job is skipped and the previous one is mined on. Three in a row:
  the miner reconnects and no longer asks this pool for compressed headers.
- A pool that answers the three-parameter subscribe with an error is subscribed to the old way
  from then on.
- A connection that closes before the subscribe is answered makes only the next attempt subscribe
  the old way, because a pool that is restarting looks the same. The pool is no longer asked once
  this has happened twice with the plain subscribe answered each time and no answered request in
  between.

On 44 mainnet headers the compressed form was about 6 % of the hex form.

## Proofs (miner → pool)

A pool lists what it accepts as `["keryx.proof_encoding", <name>]` entries in the subscribe result.
The miner uses the smallest one offered:

| Offered | Sent in `mining.submit` params[5] |
|---|---|
| `zstd` | `"zstd:" + base64(one zstd frame)` |
| `b64` | `"b64:" + base64(proof)` |
| neither | hex |

- The frame is made in one shot at level 1, so its header states the proof size; pools use that to
  tell a truncated frame from a complete one.
- If a pool answers a zstd proof with an error, the miner uses base64 for that pool from then on,
  and hex after a refused base64 proof. This holds across reconnects until the miner restarts.
- Stale, duplicate and low-difficulty replies are ordinary share results and do not change the
  encoding, unless five arrive in a row with no accepted share in between.

On two real proofs zstd was 8–11 % smaller than base64.

## Switches

| Flag | Environment | Effect |
|---|---|---|
| `--no-notify-zstd` | `KERYX_NOTIFY_ZSTD=0` | Subscribe the old way; job headers arrive as hex. |
| `--no-proof-zstd` | `KERYX_PROOF_ZSTD=0` | Never send zstd proofs; base64 or hex as before. |
