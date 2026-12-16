//! `laconic`: encode, decode, analyse and benchmark with a Laconic model.

use clap::{Parser, Subcommand, ValueEnum};
use laconic_core::armor;
use laconic_core::codec::Codec;
use laconic_core::engine::logit_digest;
use laconic_core::model::Model;
use std::io::Read;
use std::process::ExitCode;
use std::time::Instant;

#[derive(Parser)]
#[command(name = "laconic", version, about = "Neural text codec for links that charge by the byte")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Clone, Copy, ValueEnum)]
enum Format {
    Hex,
    Base64,
    Raw,
    /// GSM-safe base-84 text: paste it into any SMS app (127 bytes per SMS).
    Sms,
}

#[derive(Subcommand)]
enum Cmd {
    /// Show a model's hyperparameters, size and identity.
    Info { model: String },
    /// Compress a message (argument, or stdin if omitted).
    Encode {
        #[arg(short, long)]
        model: String,
        /// Omit the one-byte header (both sides must agree on the model).
        #[arg(long)]
        bare: bool,
        #[arg(short, long, value_enum, default_value = "hex")]
        format: Format,
        text: Option<String>,
    },
    /// Decompress a message (argument, or stdin if omitted).
    Decode {
        #[arg(short, long)]
        model: String,
        #[arg(long)]
        bare: bool,
        #[arg(short, long, value_enum, default_value = "hex")]
        format: Format,
        data: Option<String>,
    },
    /// Show how many bits each character of a message costs.
    Analyze {
        #[arg(short, long)]
        model: String,
        text: String,
    },
    /// Round-trip every message in a file (one per line, or a JSON array of
    /// strings) and report real coded sizes.
    Bench {
        #[arg(short, long)]
        model: String,
        file: String,
        /// Print one JSON object instead of a table.
        #[arg(long)]
        json: bool,
    },
    /// Print "framed bare" payload sizes, one line per message, after checking
    /// every round trip (used by bench/baselines.py).
    Sizes {
        #[arg(short, long)]
        model: String,
        file: String,
    },
    /// Print the logit digest and bare payload of each message: the values
    /// every platform must reproduce exactly.
    Golden {
        #[arg(short, long)]
        model: String,
        file: String,
    },
}

fn read_model(path: &str) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|e| format!("cannot read model {path}: {e}"))
}

fn stdin_or(arg: Option<String>) -> Result<Vec<u8>, String> {
    match arg {
        Some(s) => Ok(s.into_bytes()),
        None => {
            let mut v = Vec::new();
            std::io::stdin().read_to_end(&mut v).map_err(|e| e.to_string())?;
            while v.last() == Some(&b'\n') {
                v.pop();
            }
            Ok(v)
        }
    }
}

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn to_text(bytes: &[u8], f: Format) -> Vec<u8> {
    match f {
        Format::Raw => bytes.to_vec(),
        Format::Sms => armor::encode(bytes).into_bytes(),
        Format::Hex => bytes.iter().flat_map(|b| format!("{b:02x}").into_bytes()).collect(),
        Format::Base64 => {
            let mut out = Vec::new();
            for c in bytes.chunks(3) {
                let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
                for i in 0..4 {
                    if i <= c.len() {
                        out.push(B64[(n >> (18 - 6 * i) & 63) as usize]);
                    } else {
                        out.push(b'=');
                    }
                }
            }
            out
        }
    }
}

fn from_text(t: &[u8], f: Format) -> Result<Vec<u8>, String> {
    match f {
        Format::Raw => Ok(t.to_vec()),
        Format::Sms => armor::decode(std::str::from_utf8(t).map_err(|e| e.to_string())?).map_err(|e| e.to_string()),
        Format::Hex => {
            let s: Vec<u8> = t.iter().copied().filter(|c| !c.is_ascii_whitespace()).collect();
            if s.len() % 2 != 0 {
                return Err("odd-length hex".into());
            }
            s.chunks(2)
                .map(|p| u8::from_str_radix(std::str::from_utf8(p).map_err(|e| e.to_string())?, 16).map_err(|e| e.to_string()))
                .collect()
        }
        Format::Base64 => {
            let mut out = Vec::new();
            let mut acc = 0u32;
            let mut n = 0;
            for &c in t.iter().filter(|c| !c.is_ascii_whitespace() && **c != b'=') {
                let v = B64.iter().position(|&x| x == c).ok_or("bad base64")? as u32;
                acc = acc << 6 | v;
                n += 6;
                if n >= 8 {
                    n -= 8;
                    out.push((acc >> n) as u8);
                }
            }
            Ok(out)
        }
    }
}

fn load_messages(path: &str) -> Result<Vec<String>, String> {
    let s = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    if s.trim_start().starts_with('[') {
        serde_json::from_str(&s).map_err(|e| format!("{path}: {e}"))
    } else {
        Ok(s.lines().map(str::to_owned).collect())
    }
}

fn run(cli: Cli) -> Result<(), String> {
    match cli.cmd {
        Cmd::Info { model } => {
            let b = read_model(&model)?;
            let m = Model::parse(&b).map_err(|e| e.to_string())?;
            let c = m.config;
            println!("model      {model}");
            println!("identity   {:016x}", m.hash);
            println!("size       {} bytes ({:.2} MB)", b.len(), b.len() as f64 / 1e6);
            println!("params     {} ({:.2} M, int8)", m.n_params(), m.n_params() as f64 / 1e6);
            println!("shape      d={} layers={} heads={} ff={} ctx={}", c.d_model, c.n_layer, c.n_head, c.d_ff, c.ctx);
            println!("max msg    {} bytes", c.ctx - 1);
        }
        Cmd::Encode { model, bare, format, text } => {
            let b = read_model(&model)?;
            let m = Model::parse(&b).map_err(|e| e.to_string())?;
            let mut codec = Codec::new(&m);
            let t = stdin_or(text)?;
            let out = if bare { codec.encode_bare(&t) } else { codec.encode(&t) }.map_err(|e| e.to_string())?;
            let s = to_text(&out, format);
            use std::io::Write;
            std::io::stdout().write_all(&s).map_err(|e| e.to_string())?;
            if !matches!(format, Format::Raw) {
                println!();
            }
            eprint!("{} bytes -> {} bytes ({:.2}x)", t.len(), out.len(), t.len() as f64 / out.len().max(1) as f64);
            if matches!(format, Format::Sms) {
                let n = s.len();
                eprint!(", {n} GSM characters = {} SMS", if n <= 160 { 1 } else { n.div_ceil(153) });
            }
            eprintln!();
        }
        Cmd::Decode { model, bare, format, data } => {
            let b = read_model(&model)?;
            let m = Model::parse(&b).map_err(|e| e.to_string())?;
            let mut codec = Codec::new(&m);
            let d = from_text(&stdin_or(data)?, format)?;
            let out = if bare { codec.decode_bare(&d) } else { codec.decode(&d) }.map_err(|e| e.to_string())?;
            println!("{}", String::from_utf8_lossy(&out));
        }
        Cmd::Analyze { model, text } => {
            let b = read_model(&model)?;
            let m = Model::parse(&b).map_err(|e| e.to_string())?;
            let mut codec = Codec::new(&m);
            let f = codec.frequencies(text.as_bytes()).map_err(|e| e.to_string())?;
            let tot = codec.total() as f64;
            let bits: Vec<f64> = f.iter().map(|&x| (tot / x as f64).log2()).collect();
            let mut i = 0;
            for ch in text.chars() {
                let n = ch.len_utf8();
                let c: f64 = bits[i..i + n].iter().sum();
                println!("{:>8.2}  {:?}", c, ch);
                i += n;
            }
            println!("{:>8.2}  <end>", bits[i]);
            let sum: f64 = bits.iter().sum();
            println!("total {:.1} bits = {:.1} bytes for {} chars ({:.2} bits/char)", sum, sum / 8.0, text.chars().count(), sum / text.chars().count().max(1) as f64);
        }
        Cmd::Bench { model, file, json } => {
            let b = read_model(&model)?;
            let m = Model::parse(&b).map_err(|e| e.to_string())?;
            let mut codec = Codec::new(&m);
            let msgs = load_messages(&file)?;
            let (mut raw, mut bare, mut framed, mut chars, mut ideal) = (0usize, 0usize, 0usize, 0usize, 0f64);
            let mut skipped = 0;
            let t0 = Instant::now();
            for msg in &msgs {
                let t = msg.as_bytes();
                if t.len() > codec.max_len() {
                    skipped += 1;
                    continue;
                }
                let p = codec.encode_bare(t).map_err(|e| e.to_string())?;
                let back = codec.decode_bare(&p).map_err(|e| e.to_string())?;
                if back != t {
                    return Err(format!("ROUND-TRIP FAILURE on {msg:?}"));
                }
                let f = codec.encode(t).map_err(|e| e.to_string())?;
                let fr = codec.frequencies(t).map_err(|e| e.to_string())?;
                ideal += fr.iter().map(|&x| (codec.total() as f64 / x as f64).log2()).sum::<f64>();
                raw += t.len();
                bare += p.len();
                framed += f.len();
                chars += msg.chars().count();
            }
            let secs = t0.elapsed().as_secs_f64();
            let n = (msgs.len() - skipped).max(1) as f64;
            if json {
                println!(
                    "{}",
                    serde_json::json!({
                        "file": file, "messages": msgs.len() - skipped, "skipped": skipped,
                        "raw_bytes_per_msg": raw as f64 / n, "bare_bytes_per_msg": bare as f64 / n,
                        "framed_bytes_per_msg": framed as f64 / n, "ideal_bits_per_msg": ideal / n,
                        "bare_bits_per_char": bare as f64 * 8.0 / chars as f64,
                        "ratio_bare": raw as f64 / bare as f64, "seconds": secs,
                    })
                );
            } else {
                println!("messages        {} ({} skipped: longer than context)", msgs.len() - skipped, skipped);
                println!("raw             {:>8.1} bytes/msg", raw as f64 / n);
                println!("laconic bare    {:>8.1} bytes/msg   {:.3} bits/char   {:.2}x", bare as f64 / n, bare as f64 * 8.0 / chars as f64, raw as f64 / bare as f64);
                println!("laconic framed  {:>8.1} bytes/msg", framed as f64 / n);
                println!("ideal           {:>8.1} bits/msg  (coder overhead {:.2} bits/msg)", ideal / n, bare as f64 * 8.0 / n - ideal / n);
                println!("all {} round trips verified byte-exact; {:.1} ms/msg (encode+decode+analyse)", msgs.len() - skipped, secs * 1e3 / n);
            }
        }
        Cmd::Sizes { model, file } => {
            let b = read_model(&model)?;
            let m = Model::parse(&b).map_err(|e| e.to_string())?;
            let mut codec = Codec::new(&m);
            for msg in load_messages(&file)? {
                let t = msg.as_bytes();
                let f = codec.encode(t).map_err(|e| e.to_string())?;
                if codec.decode(&f).map_err(|e| e.to_string())? != t {
                    return Err(format!("ROUND-TRIP FAILURE on {msg:?}"));
                }
                let bare = if t.len() <= codec.max_len() {
                    let p = codec.encode_bare(t).map_err(|e| e.to_string())?;
                    if codec.decode_bare(&p).map_err(|e| e.to_string())? != t {
                        return Err(format!("ROUND-TRIP FAILURE on {msg:?}"));
                    }
                    p.len()
                } else {
                    f.len()
                };
                println!("{} {}", f.len(), bare);
            }
        }
        Cmd::Golden { model, file } => {
            let b = read_model(&model)?;
            let m = Model::parse(&b).map_err(|e| e.to_string())?;
            let mut codec = Codec::new(&m);
            println!("model {:016x}", m.hash);
            for msg in load_messages(&file)? {
                let t = msg.as_bytes();
                let p = codec.encode_bare(t).map_err(|e| e.to_string())?;
                let hex: String = p.iter().map(|x| format!("{x:02x}")).collect();
                println!("{:016x} {hex}", logit_digest(&m, t));
            }
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
