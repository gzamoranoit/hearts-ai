"""Zero-dependency GitHub Draft Release checkpoint sync for Colab Pro (single-repo PAT).

Uses ONLY Python stdlib (`urllib.request`) + a fine-grained PAT scoped strictly to
`Contents: Read and write` on ONE repo (e.g. `gzamoranoit/hearts-ai`).
Stores checkpoints as assets on a single `draft=True` Release (hidden from public view
and zero git-history bloat!). All network operations are wrapped safely so a transient
GitHub hiccup can NEVER crash a training run.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
import urllib.error
import urllib.parse
import urllib.request


class _StripAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip Authorization header on cross-host redirects (required for GitHub -> S3 asset downloads!)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            old_host = urllib.parse.urlparse(req.full_url).netloc
            new_host = urllib.parse.urlparse(newurl).netloc
            if old_host != new_host:
                new_req.remove_header("Authorization")
        return new_req


_DL_OPENER = urllib.request.build_opener(_StripAuthRedirectHandler())


class GitHubReleaseSync:
    """Sync checkpoints to/from a GitHub Draft Release using a fine-grained PAT."""

    def __init__(self, repo: str, tag: str, token: str | None = None) -> None:
        self.repo = repo.strip()
        self.tag = tag.strip()
        self.token = (token if token is not None else os.environ.get("GH_TOKEN", "")).strip()
        self.enabled = bool(self.repo and self.tag and self.token)
        self._release_id: int | None = None
        self._upload_url: str | None = None

    def _headers(self, content_type: str | None = "application/json") -> dict[str, str]:
        h = {
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "utt-v3-colab-sync",
        }
        if content_type:
            h["Content-Type"] = content_type
        return h

    def _api_json(self, method: str, url: str, payload: dict[str, Any] | None = None, timeout: int = 30) -> Any:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(url, data=data, headers=self._headers(), method=method)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            return json.loads(raw.decode("utf-8")) if raw else {}

    def _ensure_release(self) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        # List releases (includes draft releases for authenticated repo owner/PAT!)
        url = f"https://api.github.com/repos/{self.repo}/releases?per_page=50"
        releases = self._api_json("GET", url)
        for rel in releases:
            if rel.get("tag_name") == self.tag or rel.get("name") == self.tag:
                self._release_id = int(rel["id"])
                self._upload_url = rel["upload_url"].split("{", 1)[0]
                return rel

        # Create a new DRAFT release (hidden from public, zero git-history bloat)
        create_url = f"https://api.github.com/repos/{self.repo}/releases"
        rel = self._api_json(
            "POST",
            create_url,
            {
                "tag_name": self.tag,
                "name": self.tag,
                "body": "Automated UTT v3 (Phase 3) Colab Pro checkpoint backups.",
                "draft": True,
                "prerelease": True,
            },
        )
        self._release_id = int(rel["id"])
        self._upload_url = rel["upload_url"].split("{", 1)[0]
        return rel

    def download_if_present(self, asset_names: list[str], dest_dir: Path) -> list[Path]:
        """Download requested assets from the draft Release into `dest_dir` if not already present locally."""
        if not self.enabled:
            return []
        downloaded: list[Path] = []
        try:
            rel = self._ensure_release()
            if not rel:
                return []
            assets_by_name = {a["name"]: a for a in rel.get("assets", [])}
            dest_dir.mkdir(parents=True, exist_ok=True)
            for name in asset_names:
                dst = dest_dir / name
                if dst.exists() and dst.stat().st_size > 0:
                    continue
                asset = assets_by_name.get(name)
                if not asset:
                    continue
                # Download via authenticated GitHub API asset endpoint (works for draft & private releases!)
                dl_url = asset["url"]
                req = urllib.request.Request(
                    dl_url,
                    headers={
                        "Authorization": f"Bearer {self.token}",
                        "Accept": "application/octet-stream",
                        "X-GitHub-Api-Version": "2022-11-28",
                        "User-Agent": "utt-v3-colab-sync",
                    },
                    method="GET",
                )
                tmp = dst.with_suffix(dst.suffix + ".part")
                with _DL_OPENER.open(req, timeout=120) as resp, open(tmp, "wb") as f:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                tmp.replace(dst)
                downloaded.append(dst)
                print(f"  [GH-Sync] Downloaded {name} ({dst.stat().st_size / (1024*1024):.1f} MB) for auto-resume", flush=True)
        except Exception as exc:
            print(f"  [GH-Sync] Warning: auto-resume download skipped ({type(exc).__name__}: {exc})", flush=True)
        return downloaded

    def upload_files(self, paths: list[Path], *, replace_existing: bool = True) -> int:
        """Upload one or more files to the draft Release (replacing same-name assets when requested)."""
        if not self.enabled:
            return 0
        uploaded = 0
        try:
            rel = self._ensure_release()
            if not rel or not self._upload_url:
                return 0
            existing = {a["name"]: int(a["id"]) for a in rel.get("assets", [])}
            for p in paths:
                if not p.exists():
                    continue
                name = p.name
                if name in existing:
                    if not replace_existing:
                        continue
                    del_url = f"https://api.github.com/repos/{self.repo}/releases/assets/{existing[name]}"
                    req_del = urllib.request.Request(del_url, headers=self._headers(None), method="DELETE")
                    try:
                        with urllib.request.urlopen(req_del, timeout=30):
                            pass
                    except urllib.error.HTTPError as he:
                        if he.code != 404:
                            raise
                up_url = f"{self._upload_url}?name={urllib.parse.quote(name)}"
                raw = p.read_bytes()
                req_up = urllib.request.Request(
                    up_url,
                    data=raw,
                    headers=self._headers("application/octet-stream"),
                    method="POST",
                )
                with urllib.request.urlopen(req_up, timeout=180) as resp:
                    resp.read()
                uploaded += 1
        except Exception as exc:
            print(f"  [GH-Sync] Warning: backup upload failed (training continues safely): {type(exc).__name__}: {exc}", flush=True)
        return uploaded
