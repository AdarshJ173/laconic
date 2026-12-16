#!/usr/bin/env python3
"""Turn benchmark results and models into the website's data files.

    python bench/make_web_data.py --bench results.json --model small=web/models/small.lcm ...
writes web/data/bench.json and web/data/golden-<id>.json (logit digests from the
native CLI, which the page recomputes in the browser).
"""
import argparse
import json
import subprocess
import tempfile

NAMES = {
    "en": "English", "ar_EG": "Arabic (Egypt)", "ar_SA": "Arabic (Saudi)", "bg_BG": "Bulgarian", "bn_IN": "Bengali",
    "ca_ES": "Catalan", "cs_CZ": "Czech", "da_DK": "Danish", "de_DE": "German", "el_GR": "Greek",
    "es_MX": "Spanish (Mexico)", "et_EE": "Estonian", "fa_IR": "Persian", "fi_FI": "Finnish", "fil_PH": "Filipino",
    "fr_CA": "French (Canada)", "fr_FR": "French", "gu_IN": "Gujarati", "he_IL": "Hebrew", "hi_IN": "Hindi",
    "hr_HR": "Croatian", "hu_HU": "Hungarian", "id_ID": "Indonesian", "is_IS": "Icelandic", "it_IT": "Italian",
    "ja_JP": "Japanese", "kn_IN": "Kannada", "ko_KR": "Korean", "lt_LT": "Lithuanian", "lv_LV": "Latvian",
    "ml_IN": "Malayalam", "mr_IN": "Marathi", "nl_NL": "Dutch", "no_NO": "Norwegian", "pa_IN": "Punjabi",
    "pl_PL": "Polish", "pt_BR": "Portuguese (Brazil)", "pt_PT": "Portuguese", "ro_RO": "Romanian", "ru_RU": "Russian",
    "sk_SK": "Slovak", "sl_SI": "Slovenian", "sr_RS": "Serbian", "sv_SE": "Swedish", "sw_KE": "Swahili (Kenya)",
    "sw_TZ": "Swahili (Tanzania)", "ta_IN": "Tamil", "te_IN": "Telugu", "th_TH": "Thai", "tr_TR": "Turkish",
    "uk_UA": "Ukrainian", "ur_PK": "Urdu", "vi_VN": "Vietnamese", "zh_CN": "Chinese (Simplified)",
    "zh_TW": "Chinese (Traditional)", "zu_ZA": "Zulu",
}
GOLDEN = [
    "If.",
    "Meet at the north ridge at 6, bring water",
    "Ninaomba msaada, tumekwama mtoni",
    "मैं ठीक हूँ, चिंता मत करो",
    "我们在山顶，天气很冷，请派人来",
    "Нужна помощь, двое раненых 🚑",
    "¿Dónde estás? Te espero en la plaza a las 8",
    "நாங்கள் பாதுகாப்பாக இருக்கிறோம்",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--model", action="append", default=[], help="id=path")
    ap.add_argument("--cli", default="target/release/laconic")
    ap.add_argument("--out", default="web/data")
    ap.add_argument("--also", action="append", default=[],
                    help="label=results.json: extra Laconic column, e.g. 'Laconic small=bench/results/small.json'")
    a = ap.parse_args()

    r = json.load(open(a.bench))["sets"]
    langs = []
    for k, v in r.items():
        if k.startswith("wmt_social200/"):
            code = k.split("/", 1)[1]
            langs.append({"code": code, "name": NAMES.get(code, code), "utf8": v["utf8"], "laconic": v["laconic"]})
    en = next(x for x in langs if x["code"] == "en")
    worst_u = max(langs, key=lambda x: x["utf8"])
    spread_u = max(x["utf8"] for x in langs) / min(x["utf8"] for x in langs)
    spread_l = max(x["laconic"] for x in langs) / min(x["laconic"] for x in langs)
    mean = lambda key: sum(x[key] for x in langs) / len(langs)
    wm = {k: sum(v.get(k) or 0 for n, v in r.items() if n.startswith("wmt_")) / len(langs)
          for k in ("utf8", "brotli", "zstd_dict", "unishox2", "smaz", "laconic")}
    sms = r.get("sms300", {})
    out = {
        "title": f"In UTF-8 the same sentence costs up to {spread_u:.1f}× more by language. With Laconic, {spread_l:.1f}×.",
        "lede": (f"The same 200 social-media messages, professionally translated into {len(langs) - 1} languages "
                 f"(WMT24++, never seen in training). {worst_u['name']} pays {worst_u['utf8'] / en['utf8']:.1f}× English in "
                 f"UTF-8; Laconic sends every language in {mean('laconic'):.0f} bytes on average, versus {mean('utf8'):.0f}."),
        "note": "Bars: mean bytes per message. Laconic sizes are real payloads with the 1-byte header, all decoded and verified.",
        "languages": langs,
        "methods": [{"key": "utf8", "label": "UTF-8"}, {"key": "brotli", "label": "Brotli 11"},
                    {"key": "zstd_dict", "label": "zstd 19 + dictionary"}, {"key": "unishox2", "label": "Unishox2"},
                    {"key": "laconic", "label": "Laconic"}],
        "sets": [
            {"label": "Real English SMS (300)", **{k: sms.get(k) for k in ("utf8", "brotli", "zstd_dict", "unishox2", "laconic")}},
            {"label": f"WMT24++ social, English + {len(langs) - 1} translations (200 each)", **wm},
        ],
        "numNote": ("zstd uses a 64 KiB dictionary trained on Laconic's own training corpus, magicless frames and no checksum: "
                    "the strongest classical setting for short messages. Unishox2 is what Meshtastic uses for text. "
                    "Brotli includes its built-in dictionary."),
    }
    for i, spec in enumerate(a.also):
        label, path = spec.split("=", 1)
        rr = json.load(open(path))["sets"]
        key = f"laconic_{i + 2}"
        out["methods"].append({"key": key, "label": label})
        w = [v["laconic"] for n, v in rr.items() if n.startswith("wmt_")]
        out["sets"][0][key] = rr["sms300"]["laconic"]
        out["sets"][1][key] = sum(w) / len(w)
    if a.also:
        out["methods"][4]["label"] = "Laconic tiny"
    if sms.get("laconic"):
        out["numTitle"] = (f"{sms['utf8'] / sms['laconic']:.1f}× smaller than plain text on real SMS; "
                           f"{sms['unishox2'] / sms['laconic']:.1f}× smaller than Meshtastic's compressor")
    json.dump(out, open(f"{a.out}/bench.json", "w"), ensure_ascii=False, indent=1)

    for spec in a.model:
        mid, path = spec.split("=", 1)
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
            json.dump(GOLDEN, f, ensure_ascii=False)
        lines = subprocess.run([a.cli, "golden", "-m", path, f.name], capture_output=True, text=True, check=True).stdout.split("\n")
        model = lines[0].split()[1]
        cases = [{"text": t, "digest": l.split()[0]} for t, l in zip(GOLDEN, lines[1:])]
        json.dump({"model": model, "cases": cases}, open(f"{a.out}/golden-{mid}.json", "w"), ensure_ascii=False, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
