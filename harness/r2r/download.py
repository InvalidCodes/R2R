"""HF asset downloads (doc 7.5). Run on the A100 box, not a laptop:
the MWM dataset alone is ~156 GB.

Verified online 2026-07-04 (page-level): all repos below exist.
Licenses: MWM repos are "other" -- read terms on download; OS-Genesis is MIT.
"""

from __future__ import annotations

import argparse

ASSETS: dict[str, tuple[str, str, str]] = {
    # name: (repo_type, repo_id, note)
    "mwm-html": ("model", "xwk123/MobileWorld-html-8B", "world model, ~9B BF16"),
    "mwm-text": ("model", "xwk123/MobileWorld-TEXT-8B", "text WM (aux)"),
    "mwm-delta": ("model", "xwk123/MobileWorld-Delta-TEXT-8B", "delta-text WM (aux)"),
    "mwm-diffusion": ("model", "xwk123/MobileWorld-Diffusion", "hard-mode audit source"),
    "mwm-dataset": ("dataset", "xwk123/Mobile-GUI-Worldmodel-SFT",
                    "~156 GB; tarballs aitw/amex/aitz/android_control/gui-odyssey + GUI-agent-main scripts"),
    "os-genesis-mobile": ("dataset", "OS-Copilot/OS-Genesis-mobile-data", "51,114 rows, 2.73 GB, MIT"),
    "qwen3-vl-8b": ("model", "Qwen/Qwen3-VL-8B-Instruct", "action model / SFT policy"),
}

PRIORITY_DAY1 = ("mwm-html", "qwen3-vl-8b", "mwm-dataset", "os-genesis-mobile")


def download(name: str, local_root: str = "data/hf") -> str:
    from huggingface_hub import snapshot_download  # optional dep [cloud]

    repo_type, repo_id, _note = ASSETS[name]
    return snapshot_download(
        repo_id=repo_id,
        repo_type=repo_type,
        local_dir=f"{local_root}/{name}",
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="download HF assets")
    ap.add_argument("--only", nargs="*", default=list(PRIORITY_DAY1),
                    choices=list(ASSETS), help=f"default: {PRIORITY_DAY1}")
    ap.add_argument("--local-root", default="data/hf")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list:
        for k, (t, rid, note) in ASSETS.items():
            print(f"{k:18s} {t:8s} {rid:40s} {note}")
        return
    for name in args.only:
        print(f"downloading {name}: {ASSETS[name][1]} ...")
        path = download(name, args.local_root)
        print(f"  -> {path}")


if __name__ == "__main__":
    main()
