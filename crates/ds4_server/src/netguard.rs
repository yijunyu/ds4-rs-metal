//! Irreversible network lockdown for the process that holds the model.
//!
//! The claim we want to make is "your prompts never leave this Mac". A bandwidth
//! graph cannot support it: the app drawing the graph is the same app you are being
//! asked to trust. This is the version the KERNEL enforces.
//!
//! `sandbox_init(kSBXProfileNoNetwork)` drops all network capability from the
//! calling process, and **a process cannot undo it** — there is no un-sandbox call.
//! After it returns, this process can never `connect()` anywhere, never `bind` a new
//! socket, never open a network endpoint at all, no matter what any later code does.
//!
//! ## Why it can be called from a server that is about to serve HTTP
//!
//! Because it runs AFTER `TcpListener::bind`. Measured 2026-07-15 on this box:
//!
//! ```text
//! bind+listen 127.0.0.1:18779, THEN sandbox_init -> 0
//!   accept()                    -> OK, read 6 bytes "PROMPT"   <- pre-bound listener STILL SERVES
//!   connect(1.1.1.1:80)         -> EPERM Operation not permitted
//!   connect(127.0.0.1:8000)     -> EPERM  (loopback blocked too)
//!   AF_UNIX socket() OK, bind() -> EPERM
//!   pipe(), fopen()             -> OK
//! ```
//!
//! An already-bound listener keeps accepting; everything outbound is dead. So the
//! engine can serve the app (and, if the user opts in, LAN clients) while being
//! structurally incapable of phoning home.
//!
//! ## Scope — this does NOT touch your SSH
//!
//! The sandbox is per-process (and is inherited by children — a fork inherits it).
//! `sshd` and your login shell are a different process tree. Verified:
//!
//! ```text
//! CHILD  (sandboxed): connect(1.1.1.1:80) -> EPERM
//! PARENT (the shell): connect(1.1.1.1:80) -> OK      <- unaffected
//! PARENT ssh :22                          -> OK
//! ```
//!
//! Remote access during testing keeps working: from an SSH session on this Mac,
//! `curl 127.0.0.1:<port>` is loopback and unaffected; from another machine,
//! `ssh -L <port>:127.0.0.1:<port> <mac>` tunnels it — which is strictly safer than
//! binding `0.0.0.0`, since it is authenticated and encrypted.
//!
//! ## Deliberately NOT the app
//!
//! Only `ds4-server` (the process holding the weights, the KV cache and every prompt)
//! locks down. The app keeps network for model downloads. When the app runs the engine
//! IN-PROCESS (the MAS build compiles it in), this must NOT be called — it would kill
//! the downloader too; the caller gates that.
//!
//! `sandbox_init` is deprecated-but-functional and lives in libSystem, so no extra
//! link. There is no supported replacement that a process can self-apply: App Sandbox
//! entitlements are assigned at signing, and a NetworkExtension filter needs a system
//! extension plus user approval.

#[cfg(target_os = "macos")]
mod imp {
    use std::os::raw::{c_char, c_int};

    // sandbox.h. `kSBXProfileNoNetwork` is `extern const char[]`, so the SYMBOL's
    // address is the string — take `&` of it rather than reading a pointer value.
    extern "C" {
        fn sandbox_init(profile: *const c_char, flags: u64, errorbuf: *mut *mut c_char) -> c_int;
        fn sandbox_free_error(errorbuf: *mut c_char);
        static kSBXProfileNoNetwork: c_char;
    }
    const SANDBOX_NAMED: u64 = 1;

    /// Drop ALL network capability from this process, permanently.
    ///
    /// Call AFTER the listener is bound (a pre-bound listener keeps serving) and
    /// BEFORE serving any request. Irreversible by design: there is no way back,
    /// which is the entire point — no later code path, bug, or injected library can
    /// re-enable networking.
    pub fn drop_network_forever() -> Result<(), String> {
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            sandbox_init(
                &kSBXProfileNoNetwork as *const c_char,
                SANDBOX_NAMED,
                &mut err,
            )
        };
        if rc == 0 {
            return Ok(());
        }
        let msg = if err.is_null() {
            format!("sandbox_init returned {rc}")
        } else {
            let s = unsafe { std::ffi::CStr::from_ptr(err) }
                .to_string_lossy()
                .into_owned();
            unsafe { sandbox_free_error(err) };
            s
        };
        Err(msg)
    }

    /// Prove the lockdown from inside the locked-down process: try to reach out and
    /// require it to fail. Cheap (one non-blocking socket) and worth it — a guard that
    /// silently no-ops is worse than no guard, because it is advertised.
    pub fn verify_locked_down() -> bool {
        use std::os::raw::c_void;
        #[repr(C)]
        struct SockaddrIn {
            len: u8,
            family: u8,
            port: u16,
            addr: u32,
            zero: [u8; 8],
        }
        extern "C" {
            fn socket(domain: c_int, ty: c_int, proto: c_int) -> c_int;
            fn connect(fd: c_int, addr: *const c_void, len: u32) -> c_int;
            fn close(fd: c_int) -> c_int;
        }
        const AF_INET: c_int = 2;
        const SOCK_STREAM: c_int = 1;
        unsafe {
            let s = socket(AF_INET, SOCK_STREAM, 0);
            if s < 0 {
                return true; // cannot even create a socket ⇒ locked down
            }
            let sa = SockaddrIn {
                len: std::mem::size_of::<SockaddrIn>() as u8,
                family: AF_INET as u8,
                port: 80u16.to_be(),
                addr: u32::from_be_bytes([1, 1, 1, 1]).to_be(),
                zero: [0; 8],
            };
            let rc = connect(
                s,
                &sa as *const _ as *const c_void,
                std::mem::size_of::<SockaddrIn>() as u32,
            );
            close(s);
            // Locked down ⇒ EPERM immediately. Un-sandboxed ⇒ 0, or EINPROGRESS/
            // ETIMEDOUT/ECONNREFUSED — all of which mean the syscall was PERMITTED.
            const EPERM: i32 = 1;
            rc != 0 && std::io::Error::last_os_error().raw_os_error() == Some(EPERM)
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod imp {
    pub fn drop_network_forever() -> Result<(), String> {
        Err("no-network sandbox is macOS-only".into())
    }
    pub fn verify_locked_down() -> bool {
        false
    }
}

/// Lock this process out of the network for good, then PROVE it took effect.
///
/// `DS4_NET_GUARD=0` opts out (e.g. a build that must fetch something). Default ON:
/// the guard is the claim, so it should not be something a user has to discover.
///
/// Returns whether the lockdown is active, as decided by a kernel outbound probe — so it
/// reads true whether the block comes from our own `sandbox_init` (Developer-ID) or from an
/// outer App Sandbox with no `network.client` capability (Mac App Store). Never panics: on a
/// platform or OS version where nothing blocks outbound, it reports honestly rather than
/// pretending — an unenforceable guard that claims success is the one outcome worse than none.
pub fn engage() -> bool {
    if std::env::var("DS4_NET_GUARD")
        .map(|v| v == "0")
        .unwrap_or(false)
    {
        eprintln!(
            "ds4-server: NETWORK GUARD DISABLED (DS4_NET_GUARD=0) — this process CAN reach the network"
        );
        return false;
    }
    // Try to drop network from THIS process. On the Developer-ID (unsandboxed) build this
    // `sandbox_init` is what enforces the lockdown. On the Mac App Store build the engine
    // already runs under the App Sandbox — its helper entitlements grant `network.server`
    // but NOT `network.client`, so outbound is already dead — and layering a second named
    // profile on an already-sandboxed process FAILS. A `sandbox_init` error is therefore
    // NOT decisive; the outbound probe below is the source of truth in every case.
    let applied = match imp::drop_network_forever() {
        Ok(()) => true,
        Err(e) => {
            eprintln!(
                "ds4-server: sandbox_init(no-network) did not apply ({e}) — probing whether an \
                 outer sandbox already blocks outbound"
            );
            false
        }
    };

    // The kernel's own answer: reach out and require EPERM. True whether the lockdown came
    // from our `sandbox_init` or from an outer App Sandbox with no `network.client`.
    if imp::verify_locked_down() {
        if applied {
            eprintln!(
                "ds4-server: network guard ENGAGED — this process can no longer open any outbound \
                 connection (kernel-enforced, irreversible). Prompts cannot leave this Mac from here."
            );
        } else {
            eprintln!(
                "ds4-server: network guard ACTIVE via the App Sandbox — this process has no \
                 `network.client` capability, so the kernel refuses every outbound connection."
            );
        }
        eprintln!(
            "ds4-server:   verify from outside:  lsof -i -a -p {}",
            std::process::id()
        );
        true
    } else {
        // Neither our sandbox_init nor any outer sandbox blocks outbound: the probe connected.
        eprintln!(
            "ds4-server: WARNING network guard is NOT active — an outbound probe connection was \
             PERMITTED; treat this process as NETWORK-CAPABLE."
        );
        false
    }
}

/// Whether the lockdown is active in this process. Published on `/health` so the UI can
/// SHOW the guard instead of asserting it — and it only reads true after `engage()`
/// probed an outbound connect and got EPERM, so it reports the kernel's answer, not ours.
static ENGAGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_engaged(v: bool) {
    ENGAGED.store(v, std::sync::atomic::Ordering::SeqCst);
}

pub fn is_engaged() -> bool {
    ENGAGED.load(std::sync::atomic::Ordering::SeqCst)
}
