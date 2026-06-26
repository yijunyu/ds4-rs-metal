//! Minimal HTTP/1.1 + SSE over `std::net` — no async runtime, no framework
//! (the workspace vendors neither). Mirrors how the antirez ds4-server serves
//! raw sockets. Single connection at a time (the GPU session is single-threaded).

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::sync::mpsc;
use std::thread::JoinHandle;
use std::time::Duration;

#[derive(Debug)]
pub struct Request {
    pub method: String,
    pub path: String,
    pub body: Vec<u8>,
}

const CORS: &str = "Access-Control-Allow-Origin: *\r\n\
Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
Access-Control-Allow-Headers: *\r\n";

/// The routable PATH of a request target: everything before any `?query`.
///
/// Claude Code sends `POST /v1/messages?beta=true`. Routing on the RAW target made every
/// such call 404 — and Claude Code surfaces that 404 to the user as "There's an issue with
/// the selected model … it may not exist or you may not have access to it", so a routing bug
/// looked like a model/auth failure and made the whole agent integration unusable.
pub fn route_path(target: &str) -> &str {
    target.split('?').next().unwrap_or(target)
}

/// Largest request body we will accept, and so the largest buffer a single unauthenticated
/// request can make us allocate.
///
/// `Content-Length` is attacker-controlled and the body buffer used to be allocated from it
/// *before* reading a single byte, with no ceiling — so `Content-Length: 9999999999999999` and
/// an empty body was a one-packet kill: the allocation fails, `handle_alloc_error` **aborts**
/// (it does not unwind, so no `catch_unwind` can contain it), and the process dies with the
/// model unloaded. 64 MiB is far above any real chat request — the largest legitimate body is a
/// long prompt plus base64 image parts — and far below a size that threatens the box.
pub const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;

/// Largest single header/request line. Bounds the *other* unbounded allocation in this
/// function: `read_line` grows a `String` until it sees `\n`, so a peer that sends headers and
/// never a newline could otherwise grow it without limit.
const MAX_LINE_BYTES: u64 = 64 * 1024;

/// Largest number of header lines, so many small headers cannot substitute for one huge one.
const MAX_HEADERS: usize = 200;

fn too_large(what: &str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{what} too large"))
}

/// Read one line, refusing to buffer more than `MAX_LINE_BYTES`.
fn read_line_capped(reader: &mut impl BufRead, line: &mut String) -> std::io::Result<usize> {
    let mut limited = reader.take(MAX_LINE_BYTES);
    let n = limited.read_line(line)?;
    // A full buffer with no terminator means the line exceeded the cap (or the peer is
    // dribbling); either way we refuse rather than keep growing.
    if n as u64 == MAX_LINE_BYTES && !line.ends_with('\n') {
        return Err(too_large("header line"));
    }
    Ok(n)
}

/// Read one HTTP request (request line + headers + Content-Length body).
/// Returns `Ok(None)` on a cleanly closed connection.
///
/// Every allocation this performs is bounded by [`MAX_BODY_BYTES`] / `MAX_LINE_BYTES` /
/// `MAX_HEADERS`, because all three inputs come from an unauthenticated peer.
pub fn read_request(stream: &TcpStream) -> std::io::Result<Option<Request>> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut line = String::new();
    if read_line_capped(&mut reader, &mut line)? == 0 {
        return Ok(None);
    }
    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    // The request TARGET may carry a query string ("/v1/messages?beta=true"). Route on the
    // PATH alone: Claude Code appends `?beta=true` to every /v1/messages call, and matching
    // the raw target made those 404 — which Claude Code reports to the user as "There's an
    // issue with the selected model … it may not exist or you may not have access to it",
    // so the server looked like a model/auth problem when it was a routing bug.
    let path = route_path(parts.next().unwrap_or("")).to_string();

    let mut content_length = 0usize;
    let mut n_headers = 0usize;
    loop {
        let mut h = String::new();
        if read_line_capped(&mut reader, &mut h)? == 0 {
            break;
        }
        let t = h.trim_end();
        if t.is_empty() {
            break;
        }
        n_headers += 1;
        if n_headers > MAX_HEADERS {
            return Err(too_large("header block"));
        }
        if let Some((k, v)) = t.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                // `parse::<usize>()` already rejects values past usize::MAX, but a value that
                // merely FITS is still not one we should allocate. Refuse before sizing the
                // buffer — the peer has sent no body bytes at this point, so an unbounded
                // `vec![0u8; content_length]` here is free for them and fatal for us.
                content_length = v.trim().parse().unwrap_or(0);
                if content_length > MAX_BODY_BYTES {
                    return Err(too_large("request body"));
                }
            }
        }
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }
    Ok(Some(Request { method, path, body }))
}

fn status_text(status: u16) -> &'static str {
    match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "OK",
    }
}

/// Write a buffered JSON response.
pub fn write_json(stream: &mut TcpStream, status: u16, body: &str) -> std::io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{CORS}Connection: close\r\n\r\n",
        status,
        status_text(status),
        body.len()
    )?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

/// Write a JSON response carrying a `Retry-After` header (RFC 9110 delay-seconds).
///
/// Used for the 429 we return when a NON-streaming request arrives while the GPU is busy.
/// A streaming request can be told to wait (we open its SSE response and ping it), but a
/// non-streaming reply is a single JSON body — opening it early would commit us to 200 and
/// make a later error impossible. So instead of holding the socket silently until the GPU
/// frees up, we refuse fast with a retry hint; the Anthropic SDK reads `Retry-After` and
/// comes back on its own.
pub fn write_json_retry_after(
    stream: &mut TcpStream,
    status: u16,
    body: &str,
    retry_after_secs: u64,
) -> std::io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nRetry-After: {}\r\nContent-Length: {}\r\n{CORS}Connection: close\r\n\r\n",
        status,
        status_text(status),
        retry_after_secs,
        body.len()
    )?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

/// 204 for CORS preflight (OPTIONS).
pub fn write_no_content(stream: &mut TcpStream) -> std::io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 204 No Content\r\nContent-Length: 0\r\n{CORS}Connection: close\r\n\r\n"
    )?;
    stream.flush()
}

/// Begin an SSE response (`text/event-stream`); caller then streams events.
pub fn write_sse_headers(stream: &mut TcpStream) -> std::io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n{CORS}Connection: close\r\n\r\n"
    )?;
    stream.flush()
}

/// Write one SSE `data:` event (and flush so the client sees it immediately).
pub fn write_sse_data(stream: &mut TcpStream, data: &str) -> std::io::Result<()> {
    write!(stream, "data: {data}\n\n")?;
    stream.flush()
}

/// Write an SSE event with an explicit `event:` type (Anthropic protocol).
pub fn write_sse_event(stream: &mut TcpStream, event: &str, data: &str) -> std::io::Result<()> {
    write!(stream, "event: {event}\ndata: {data}\n\n")?;
    stream.flush()
}

/// Keeps an SSE connection warm during a long silent phase. Prefill emits no
/// tokens — on a big prompt or an SSD-streamed model it can run for minutes with
/// zero bytes on the wire, which trips a client's idle-read timeout (the macOS
/// app aborts after 900 s) and the whole request fails before the first token.
///
/// `start` spawns a thread that writes an SSE comment line (`: ka\n\n`, which
/// every SSE client ignores) every `interval` on a *clone* of the socket. The
/// clone is why this is safe: the pinger and the main thread never write at the
/// same time because [`KeepAlive::stop`] joins the pinger BEFORE the caller
/// resumes writing. Call `stop()` at the first real event; it is idempotent, and
/// `Drop` stops it too, so a path that never emits still cleans up.
/// Ceiling on one keepalive ping write; see [`KeepAlive::start`].
/// Mirrors the acceptor's `DS4_WRITE_TIMEOUT_SECS` so both halves stay consistent.
fn ping_write_timeout() -> Option<Duration> {
    let secs = std::env::var("DS4_WRITE_TIMEOUT_SECS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(30);
    (secs > 0).then(|| Duration::from_secs(secs))
}

pub struct KeepAlive {
    // Dropping the sender disconnects the pinger's `recv_timeout`, waking it
    // immediately (no polling, instant stop).
    tx: Option<mpsc::Sender<()>>,
    handle: Option<JoinHandle<()>>,
}

impl KeepAlive {
    /// Spawn the pinger. `sock` should be `stream.try_clone()?`.
    pub fn start(mut sock: TcpStream, interval: Duration) -> Self {
        // `stop()` JOINS this thread, so a ping that blocks forever blocks the caller — and
        // the caller is the single GPU worker. A dead peer with a full send buffer would do
        // exactly that. `try_clone` dups the fd (socket options are shared, so the acceptor's
        // timeout already applies), but set it here too so KeepAlive is safe on ANY socket
        // handed to it and the guarantee doesn't depend on a distant call site.
        let _ = sock.set_write_timeout(ping_write_timeout());
        let (tx, rx) = mpsc::channel::<()>();
        let handle = std::thread::spawn(move || loop {
            match rx.recv_timeout(interval) {
                // Sender dropped (stop) — leave without another write.
                Ok(()) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
                // A write error means the client is gone; the main thread will
                // see it on its next write, so just exit quietly.
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if sock
                        .write_all(b": ka\n\n")
                        .and_then(|_| sock.flush())
                        .is_err()
                    {
                        break;
                    }
                }
            }
        });
        Self {
            tx: Some(tx),
            handle: Some(handle),
        }
    }

    /// Stop pinging and join the pinger. Idempotent; safe to call from the hot
    /// emit path — after the first call it is a no-op.
    pub fn stop(&mut self) {
        self.tx = None; // disconnect → pinger wakes and breaks
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for KeepAlive {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// REGRESSION GUARD. Claude Code posts `/v1/messages?beta=true`; routing on the raw
    /// request target 404'd it, and Claude Code reports that 404 to the user as "There's an
    /// issue with the selected model (…). It may not exist or you may not have access to
    /// it" — so every model id looked broken and the agent integration was unusable.
    #[test]
    fn query_string_is_stripped_before_routing() {
        assert_eq!(route_path("/v1/messages?beta=true"), "/v1/messages");
        assert_eq!(route_path("/v1/messages"), "/v1/messages");
        assert_eq!(route_path("/v1/models?a=1&b=2"), "/v1/models");
        assert_eq!(
            route_path("/v1/chat/completions?stream=true"),
            "/v1/chat/completions"
        );
        assert_eq!(route_path("/health"), "/health");
        assert_eq!(route_path(""), "");
    }
    use std::io::Read;
    use std::net::{TcpListener, TcpStream};
    use std::time::{Duration, Instant};

    /// Serve exactly one connection: write `raw` at it, then run `read_request` on the
    /// server side and hand back what it decided.
    fn read_request_for(raw: &[u8]) -> std::io::Result<Option<Request>> {
        read_request_timed(raw).0
    }

    /// As above, but also reports how long the SERVER side spent in `read_request` — the
    /// client's deliberate hold-open sleep must not be counted against it.
    fn read_request_timed(raw: &[u8]) -> (std::io::Result<Option<Request>>, Duration) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let raw = raw.to_vec();
        let client = std::thread::spawn(move || {
            if let Ok(mut s) = TcpStream::connect(addr) {
                let _ = s.write_all(&raw);
                // Hold the socket open: the attack is that the SERVER allocates from
                // Content-Length before any body arrives, so we must not send a FIN that
                // would let read_exact fail first and mask the defect.
                std::thread::sleep(Duration::from_millis(400));
            }
        });
        let (server, _) = listener.accept().expect("accept");
        let started = Instant::now();
        let out = read_request(&server);
        let elapsed = started.elapsed();
        drop(server);
        let _ = client.join();
        (out, elapsed)
    }

    /// DoS REGRESSION GUARD. `Content-Length` is attacker-controlled and unauthenticated
    /// (the crate has no auth layer at all), and the body buffer was allocated from it before
    /// reading a single body byte:
    ///
    /// ```text
    /// POST /v1/messages HTTP/1.1
    /// Content-Length: 18446744073709551615
    /// ```
    ///
    /// `usize::MAX` panics with "capacity overflow"; a merely enormous value such as
    /// 9999999999999999 (10 PB) instead fails the allocation, and `handle_alloc_error`
    /// **aborts** — which no `catch_unwind` in the worker loop can contain, and which happens
    /// in the acceptor-spawned parse thread anyway. Either way one packet with no body ends
    /// the process and unloads the model.
    ///
    /// The requirement is not "does not crash" but "refuses BEFORE allocating".
    #[test]
    fn absurd_content_length_is_refused_not_allocated() {
        for cl in [
            "18446744073709551615", // usize::MAX — capacity overflow
            "9999999999999999",     // 10 PB — allocation failure => abort
            "999999999999",         // 1 TB — lazily succeeds on Linux/macOS overcommit
            &format!("{}", MAX_BODY_BYTES + 1),
        ] {
            let raw =
                format!("POST /v1/messages HTTP/1.1\r\nHost: x\r\nContent-Length: {cl}\r\n\r\n");
            let (got, elapsed) = read_request_timed(raw.as_bytes());
            assert!(
                got.is_err(),
                "Content-Length: {cl} must be refused, got {:?}",
                got.map(|r| r.map(|r| r.body.len()))
            );
            // Refusal must be a header-time decision, not the result of trying and failing.
            assert!(
                elapsed < Duration::from_millis(200),
                "Content-Length: {cl} took {elapsed:?} — it looks like we tried to \
                 allocate or read the body first rather than refusing at header time"
            );
        }
    }

    /// Discrimination guard for the test above: the cap must not have been implemented by
    /// refusing everything. A normal request still parses, and a body exactly AT the limit is
    /// still allowed (the boundary is inclusive).
    #[test]
    fn ordinary_bodies_still_parse_after_the_cap() {
        let body = br#"{"model":"ds4","messages":[{"role":"user","content":"hi"}]}"#;
        let mut raw = format!(
            "POST /v1/chat/completions?beta=true HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n",
            body.len()
        )
        .into_bytes();
        raw.extend_from_slice(body);

        let got = read_request_for(&raw).expect("io").expect("some");
        assert_eq!(got.method, "POST");
        assert_eq!(
            got.path, "/v1/chat/completions",
            "query string must still be stripped"
        );
        assert_eq!(got.body, body);

        // A Content-Length exactly at the cap is accepted at header time (we then block on
        // the body, which never arrives — so this asserts the LIMIT, not the read).
        let at_limit =
            format!("POST /v1/messages HTTP/1.1\r\nContent-Length: {MAX_BODY_BYTES}\r\n\r\n");
        let err = read_request_for(at_limit.as_bytes()).unwrap_err();
        assert_ne!(
            err.kind(),
            std::io::ErrorKind::InvalidData,
            "a body exactly at the cap must not be refused as too large; got {err}"
        );
    }

    /// The same unbounded-allocation shape one layer up: `read_line` grows a `String` until
    /// it sees `\n`, so headers that never terminate a line grow it without limit. Needs no
    /// plausible header value at all.
    #[test]
    fn endless_header_line_is_refused() {
        let mut raw = b"POST /v1/messages HTTP/1.1\r\nX: ".to_vec();
        raw.extend(std::iter::repeat(b'A').take(256 * 1024)); // no CR, no LF, ever
        let got = read_request_for(&raw);
        assert!(
            got.is_err(),
            "an unterminated header line must be refused, got {got:?}"
        );
    }

    /// ...and many small headers must not substitute for one huge one.
    #[test]
    fn unbounded_header_count_is_refused() {
        let mut raw = b"POST /v1/messages HTTP/1.1\r\n".to_vec();
        for i in 0..(MAX_HEADERS + 50) {
            raw.extend_from_slice(format!("X-Pad-{i}: v\r\n").as_bytes());
        }
        raw.extend_from_slice(b"\r\n");
        let got = read_request_for(&raw);
        assert!(
            got.is_err(),
            "an oversized header block must be refused, got {got:?}"
        );
    }

    /// Regression: KeepAlive must emit SSE comment pings during a silent phase
    /// (so a long prefill can't trip a client's idle timeout), and stop() must
    /// halt them and join the pinger. Guards the fix for the app's Speed tab
    /// showing no prefill number when a long prefill exceeded URLSession's 900 s
    /// idle timeout with zero bytes on the wire.
    #[test]
    fn keepalive_pings_then_stops() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let mut client = TcpStream::connect(addr).unwrap();
        let (server, _) = listener.accept().unwrap();
        client
            .set_read_timeout(Some(Duration::from_millis(120)))
            .unwrap();

        let mut ka = KeepAlive::start(server, Duration::from_millis(40));

        // Collect for ~200 ms (≈5 intervals) → expect several ": ka" frames.
        let mut got = Vec::new();
        let until = Instant::now() + Duration::from_millis(200);
        let mut buf = [0u8; 1024];
        while Instant::now() < until {
            match client.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => got.extend_from_slice(&buf[..n]),
                Err(_) => {} // read timeout — keep looping until the deadline
            }
        }
        let pings = String::from_utf8_lossy(&got).matches(": ka").count();
        assert!(
            pings >= 2,
            "expected >=2 keepalive pings in ~200ms, got {pings}"
        );

        // stop() must join the pinger (this call blocks until the thread exits);
        // if it hangs, the test hangs — that itself catches a stop() regression.
        ka.stop();

        // stop() joined the pinger and dropped its socket clone, so the stream
        // must END (EOF = Ok(0)) or go quiet (read timeout) — not stream pings
        // forever. Drain any trailing buffered bytes, then confirm it ended.
        let mut ended = false;
        for _ in 0..8 {
            match client.read(&mut buf) {
                Ok(0) | Err(_) => {
                    ended = true;
                    break;
                }
                Ok(_) => {} // trailing buffered bytes written before stop — keep draining
            }
        }
        assert!(
            ended,
            "keepalive never went quiet after stop() — pinger still alive?"
        );
    }

    /// REGRESSION GUARD for the worker wedge. `stop()` joins the pinger, so if a ping write
    /// can block forever, `stop()` blocks the single GPU worker forever — the server then sat
    /// at 0% CPU with no connections yet 429'd every new request, permanently, until
    /// restarted. Here the client is dropped and the socket stuffed until the send buffer
    /// fills; `stop()` must still return.
    #[test]
    fn stop_returns_even_when_the_peer_is_gone() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let client = TcpStream::connect(addr).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        server
            .set_write_timeout(Some(Duration::from_millis(200)))
            .unwrap();

        // Peer vanishes without reading: its receive buffer, then our send buffer, fill up.
        drop(client);
        let junk = vec![0u8; 1 << 16];
        for _ in 0..64 {
            if server.write_all(&junk).is_err() {
                break;
            }
        }

        let mut ka = KeepAlive::start(server, Duration::from_millis(10));
        std::thread::sleep(Duration::from_millis(60)); // let it attempt a ping

        // The real assertion is that this RETURNS. Run it off-thread so a regression fails
        // the test instead of hanging the whole suite.
        let (done_tx, done_rx) = mpsc::channel();
        std::thread::spawn(move || {
            ka.stop();
            let _ = done_tx.send(());
        });
        assert!(
            done_rx.recv_timeout(Duration::from_secs(10)).is_ok(),
            "KeepAlive::stop() blocked on a dead peer — this wedges the GPU worker",
        );
    }

    /// stop() is idempotent and Drop also stops — neither should panic/hang.
    #[test]
    fn keepalive_stop_idempotent_and_drop_safe() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let _client = TcpStream::connect(addr).unwrap();
        let (server, _) = listener.accept().unwrap();
        let mut ka = KeepAlive::start(server, Duration::from_millis(30));
        ka.stop();
        ka.stop(); // second call is a no-op
        drop(ka); // Drop::stop on an already-stopped keepalive is fine
    }
}
