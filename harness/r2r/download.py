"""HF asset downloads (doc 7.5). Run on the A100 box, not a laptop:
the MWM dataset alone is ~156 GB.

Verified online 2026-07-04 (page-level): all repos below exist.
Licenses: MWM repos are "other" -- read terms on download; OS-Genesis is MIT.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable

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

_RETRYABLE_ERROR_NAMES = {
    "ChunkedEncodingError",
    "ConnectError",
    "ConnectTimeout",
    "ConnectionError",
    "ConnectionResetError",
    "IncompleteRead",
    "NetworkError",
    "ProtocolError",
    "ReadError",
    "ReadTimeout",
    "RemoteDisconnected",
    "RemoteProtocolError",
    "Timeout",
    "TimeoutError",
    "TimeoutException",
}


def _is_retryable_download_error(exc: BaseException) -> bool:
    """Return True for transient network/server failures from HF downloads."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        response = getattr(current, "response", None)
        status_code = getattr(response, "status_code", None)
        if status_code is not None:
            if status_code in {408, 409, 425, 429} or status_code >= 500:
                return True
            return False

        cls = type(current)
        module = cls.__module__
        name = cls.__name__
        if name in _RETRYABLE_ERROR_NAMES:
            return True
        if module.startswith(("httpx", "httpcore", "requests", "urllib3")):
            lowered = name.lower()
            if any(
                token in lowered
                for token in ("connection", "network", "protocol", "timeout")
            ):
                return True
        current = current.__cause__ or current.__context__
    return False


def _retry_delay(base_delay: float, retry_index: int) -> float:
    if base_delay <= 0:
        return 0.0
    return min(base_delay * (2 ** max(retry_index - 1, 0)), 300.0)


def download(
    name: str,
    local_root: str = "data/hf",
    *,
    retries: int = 5,
    retry_delay: float = 15.0,
    max_workers: int = 4,
    etag_timeout: float = 60.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> str:
    from huggingface_hub import snapshot_download  # optional dep [cloud]

    repo_type, repo_id, _note = ASSETS[name]
    total_attempts = max(1, retries + 1)
    for attempt in range(1, total_attempts + 1):
        try:
            return snapshot_download(
                repo_id=repo_id,
                repo_type=repo_type,
                local_dir=f"{local_root}/{name}",
                max_workers=max_workers,
                etag_timeout=etag_timeout,
            )
        except Exception as exc:
            if attempt == total_attempts or not _is_retryable_download_error(exc):
                raise
            delay = _retry_delay(retry_delay, attempt)
            print(
                f"download {name} failed on attempt {attempt}/{total_attempts} "
                f"with {type(exc).__name__}: {exc}; retrying in {delay:g}s ...",
                file=sys.stderr,
                flush=True,
            )
            if delay:
                sleep_fn(delay)
    raise RuntimeError("unreachable")


def main() -> None:
    ap = argparse.ArgumentParser(description="download HF assets")
    ap.add_argument("--only", nargs="*", default=list(PRIORITY_DAY1),
                    choices=list(ASSETS), help=f"default: {PRIORITY_DAY1}")
    ap.add_argument("--local-root", default="data/hf")
    ap.add_argument("--retries", type=int, default=5,
                    help="retry transient network/server failures this many times")
    ap.add_argument("--retry-delay", type=float, default=15.0,
                    help="base seconds for exponential backoff; 0 retries immediately")
    ap.add_argument("--max-workers", type=int, default=4,
                    help="parallel Hugging Face file downloads")
    ap.add_argument("--etag-timeout", type=float, default=60.0,
                    help="seconds to wait for Hugging Face metadata requests")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list:
        for k, (t, rid, note) in ASSETS.items():
            print(f"{k:18s} {t:8s} {rid:40s} {note}")
        return
    for name in args.only:
        print(f"downloading {name}: {ASSETS[name][1]} ...")
        path = download(
            name,
            args.local_root,
            retries=args.retries,
            retry_delay=args.retry_delay,
            max_workers=args.max_workers,
            etag_timeout=args.etag_timeout,
        )
        print(f"  -> {path}")


if __name__ == "__main__":
    main()
