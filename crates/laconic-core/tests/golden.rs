//! Golden vectors: exact bytes and logit digests that every platform must
//! reproduce. They were produced once on x86_64 and are checked, unchanged, on
//! aarch64, big-endian s390x and wasm32 (see `scripts/determinism.sh`).
//! If an engine change alters any value here, the format version must change.

use laconic_core::codec::Codec;
use laconic_core::engine::logit_digest;
use laconic_core::model::{random_model_bytes, Model};

const MESSAGES: &[&str] = &[
    "",
    "If.",
    "Meet at the north ridge at 6, bring water",
    "Ninaomba msaada, tumekwama mtoni",
    "मैं ठीक हूँ, चिंता मत करो",
    "我们在山顶，天气很冷，请派人来",
    "Нужна помощь, двое раненых 🚑",
];

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn model_bytes() -> Vec<u8> {
    random_model_bytes(64, 2, 4, 128, 96, 0x1ac0_17c5)
}

#[test]
fn golden_vectors() {
    let bytes = model_bytes();
    let m = Model::parse(&bytes).unwrap();
    let mut codec = Codec::new(&m);
    let mut got = Vec::new();
    for msg in MESSAGES {
        let payload = codec.encode_bare(msg.as_bytes()).unwrap();
        assert_eq!(codec.decode_bare(&payload).unwrap(), msg.as_bytes());
        got.push(format!("{:016x} {}", logit_digest(&m, msg.as_bytes()), hex(&payload)));
    }
    let all = got.join("\n");
    println!("{all}");
    let expect = include_str!("golden.txt").trim_end();
    assert_eq!(all, expect, "engine output changed on this platform");
}
