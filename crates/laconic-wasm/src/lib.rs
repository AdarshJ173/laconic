//! A tiny C ABI over laconic-core for WebAssembly (and any FFI host).
//!
//! No wasm-bindgen, no JS glue generator: the host copies bytes into memory
//! from [`lc_alloc`], calls a function, and reads the result from
//! [`lc_out_ptr`] / [`lc_out_len`]. Every call is synchronous and
//! deterministic; the same model and input give the same bytes on any
//! platform.
//!
//! Return codes: `>= 0` success (usually an output length), `< 0` error:
//! -1 no model loaded, -2 bad model, -3 text too long, -4 corrupt or
//! truncated payload, -5 payload for a different model, -6 other.

use laconic_core::armor;
use laconic_core::codec::{Codec, CodecError};
use laconic_core::engine::logit_digest;
use laconic_core::model::Model;
use std::cell::RefCell;

struct State {
    model: &'static Model<'static>,
    codec: Codec<'static>,
}

thread_local! {
    static STATE: RefCell<Option<State>> = const { RefCell::new(None) };
    static OUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn set_out(bytes: Vec<u8>) -> i32 {
    let n = bytes.len() as i32;
    OUT.with(|o| *o.borrow_mut() = bytes);
    n
}

fn code(e: CodecError) -> i32 {
    match e {
        CodecError::TooLong { .. } => -3,
        CodecError::WrongModel => -5,
        CodecError::NoEnd | CodecError::BadMode(_) | CodecError::Empty => -4,
    }
}

/// # Safety
/// `ptr..ptr+len` must be memory previously returned by [`lc_alloc`].
unsafe fn input<'a>(ptr: *const u8, len: usize) -> &'a [u8] {
    if len == 0 {
        &[]
    } else {
        core::slice::from_raw_parts(ptr, len)
    }
}

/// Allocate `len` bytes for the host to write input into.
#[no_mangle]
pub extern "C" fn lc_alloc(len: usize) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(len.max(1));
    let p = v.as_mut_ptr();
    core::mem::forget(v);
    p
}

/// Free memory from [`lc_alloc`].
///
/// # Safety
/// `ptr` and `len` must come from one [`lc_alloc`] call.
#[no_mangle]
pub unsafe extern "C" fn lc_free(ptr: *mut u8, len: usize) {
    drop(Vec::from_raw_parts(ptr, 0, len.max(1)));
}

/// Pointer to the last result.
#[no_mangle]
pub extern "C" fn lc_out_ptr() -> *const u8 {
    OUT.with(|o| o.borrow().as_ptr())
}

/// Length in bytes of the last result.
#[no_mangle]
pub extern "C" fn lc_out_len() -> usize {
    OUT.with(|o| o.borrow().len())
}

/// Load a model (`.lcm` bytes). Returns 0, or -2 if the file is invalid.
/// The result buffer holds a JSON description of the model.
///
/// # Safety
/// See [`input`].
#[no_mangle]
pub unsafe extern "C" fn lc_load(ptr: *const u8, len: usize) -> i32 {
    let bytes: &'static [u8] = Box::leak(input(ptr, len).to_vec().into_boxed_slice());
    let model: &'static Model<'static> = match Model::parse(bytes) {
        Ok(m) => Box::leak(Box::new(m)),
        Err(_) => return -2,
    };
    let c = model.config;
    let info = format!(
        "{{\"hash\":\"{:016x}\",\"bytes\":{},\"params\":{},\"d_model\":{},\"n_layer\":{},\"n_head\":{},\"d_ff\":{},\"ctx\":{},\"max_len\":{}}}",
        model.hash,
        bytes.len(),
        model.n_params(),
        c.d_model,
        c.n_layer,
        c.n_head,
        c.d_ff,
        c.ctx,
        c.ctx as usize - 1
    );
    STATE.with(|s| {
        *s.borrow_mut() = Some(State { model, codec: Codec::new(model) });
    });
    set_out(info.into_bytes());
    0
}

fn with_state(f: impl FnOnce(&mut State) -> i32) -> i32 {
    STATE.with(|s| match s.borrow_mut().as_mut() {
        Some(st) => f(st),
        None => -1,
    })
}

/// Compress `text`. `framed != 0` adds the one-byte header (mode + model tag)
/// and guarantees the output is never more than one byte longer than the text.
///
/// # Safety
/// See [`input`].
#[no_mangle]
pub unsafe extern "C" fn lc_encode(ptr: *const u8, len: usize, framed: i32) -> i32 {
    let text = input(ptr, len);
    with_state(|st| {
        let r = if framed != 0 { st.codec.encode(text) } else { st.codec.encode_bare(text) };
        match r {
            Ok(v) => set_out(v),
            Err(e) => code(e),
        }
    })
}

/// Decompress a payload produced by [`lc_encode`] with the same `framed` flag.
///
/// # Safety
/// See [`input`].
#[no_mangle]
pub unsafe extern "C" fn lc_decode(ptr: *const u8, len: usize, framed: i32) -> i32 {
    let data = input(ptr, len);
    with_state(|st| {
        let r = if framed != 0 { st.codec.decode(data) } else { st.codec.decode_bare(data) };
        match r {
            Ok(v) => set_out(v),
            Err(e) => code(e),
        }
    })
}

/// Information content of each byte of `text`, plus the end marker.
///
/// The result buffer holds `len + 1` little-endian u32 values: the model's
/// frequency for each actual symbol, out of [`lc_total`]. Cost in bits is
/// `log2(total / freq)`. Returns the number of values.
///
/// # Safety
/// See [`input`].
#[no_mangle]
pub unsafe extern "C" fn lc_analyze(ptr: *const u8, len: usize) -> i32 {
    let text = input(ptr, len);
    with_state(|st| match st.codec.frequencies(text) {
        Ok(f) => {
            let n = f.len() as i32;
            set_out(f.iter().flat_map(|x| x.to_le_bytes()).collect());
            n
        }
        Err(e) => code(e),
    })
}

/// Probability denominator used by [`lc_analyze`] and [`lc_predict`].
#[no_mangle]
pub extern "C" fn lc_total() -> u32 {
    STATE.with(|s| s.borrow().as_ref().map(|st| st.codec.total()).unwrap_or(0))
}

/// The model's `k` most likely next symbols after `prefix`.
///
/// Result: `k` pairs of little-endian (u32 symbol, u32 frequency out of
/// [`lc_total`]), most likely first. Symbol 256 is end-of-message. Returns the
/// number of pairs.
///
/// # Safety
/// See [`input`].
#[no_mangle]
pub unsafe extern "C" fn lc_predict(ptr: *const u8, len: usize, k: u32) -> i32 {
    let prefix = input(ptr, len);
    with_state(|st| {
        let cdf = match st.codec.next(prefix) {
            Ok(c) => c,
            Err(e) => return code(e),
        };
        let mut order: Vec<u32> = (0..cdf.len() as u32).collect();
        order.sort_by_key(|&s| (core::cmp::Reverse(cdf.range(s as usize).1), s));
        let k = (k as usize).min(order.len());
        let mut out = Vec::with_capacity(8 * k);
        for &s in &order[..k] {
            out.extend_from_slice(&s.to_le_bytes());
            out.extend_from_slice(&cdf.range(s as usize).1.to_le_bytes());
        }
        set_out(out);
        k as i32
    })
}

/// Hex FNV-1a-64 digest of every logit the engine produces on `text`: the
/// value the test suite pins on x86_64, aarch64, s390x and wasm32.
///
/// # Safety
/// See [`input`].
#[no_mangle]
pub unsafe extern "C" fn lc_digest(ptr: *const u8, len: usize) -> i32 {
    let text = input(ptr, len);
    with_state(|st| set_out(format!("{:016x}", logit_digest(st.model, text)).into_bytes()))
}

/// Armour a binary payload as GSM-safe SMS text (base 84).
///
/// # Safety
/// See [`input`].
#[no_mangle]
pub unsafe extern "C" fn lc_armor(ptr: *const u8, len: usize) -> i32 {
    set_out(armor::encode(input(ptr, len)).into_bytes())
}

/// Reverse [`lc_armor`]; whitespace is ignored. Returns -4 on bad text.
///
/// # Safety
/// See [`input`].
#[no_mangle]
pub unsafe extern "C" fn lc_dearmor(ptr: *const u8, len: usize) -> i32 {
    let Ok(text) = core::str::from_utf8(input(ptr, len)) else { return -4 };
    match armor::decode(text) {
        Ok(v) => set_out(v),
        Err(_) => -4,
    }
}
