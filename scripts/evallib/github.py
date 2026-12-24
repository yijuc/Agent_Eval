"""Read-only GitHub REST client for the upstream watch, on the standard library.

The token comes from GH_TOKEN or GITHUB_TOKEN, or from `gh auth token`. It is sent in the
Authorization header only, never written to a file and never printed.
"""

from __future__ import annotations

import json
import os
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable

from .common import QuantError

API = "https://api.github.com"
USER_AGENT = "agent-quant/1"
PER_PAGE = 100


class GitHubError(QuantError):
    pass


def find_token(env: dict | None = None, run: Callable = subprocess.run) -> str | None:
    env = os.environ if env is None else env
    for name in ("GH_TOKEN", "GITHUB_TOKEN"):
        if env.get(name):
            return env[name]
    try:
        out = run(["gh", "auth", "token"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    token = (out.stdout or "").strip()
    return token if out.returncode == 0 and token else None


Opener = Callable[[urllib.request.Request, float], Any]


def _default_opener(request: urllib.request.Request, timeout: float):
    return urllib.request.urlopen(request, timeout=timeout)


class GitHubClient:
    def __init__(self, token: str | None = None, endpoint: str = API, opener: Opener | None = None, timeout: float = 30):
        self.token = token
        self.endpoint = endpoint.rstrip("/")
        self.opener = opener or _default_opener
        self.timeout = timeout
        self.calls = 0

    def get(self, path: str, params: dict | None = None) -> Any:
        url = f"{self.endpoint}{path}" + ("?" + urllib.parse.urlencode(params) if params else "")
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json",
                                                       "X-GitHub-Api-Version": "2022-11-28"})
        if self.token:
            request.add_unredirected_header("Authorization", f"Bearer {self.token}")
        self.calls += 1
        try:
            with self.opener(request, self.timeout) as response:
                body = response.read()
        except urllib.error.HTTPError as exc:
            headers = exc.headers or {}
            if exc.code in (403, 429) and str(headers.get("X-RateLimit-Remaining", "")) == "0":
                hint = "" if self.token else "; set GH_TOKEN or log in with `gh auth login` for a higher limit"
                raise GitHubError(f"GitHub rate limit reached at {path}{hint}") from exc
            raise GitHubError(f"{exc.code} from GitHub {path}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise GitHubError(f"cannot reach GitHub for {path}: {exc}") from exc
        try:
            return json.loads(body)
        except json.JSONDecodeError as exc:
            raise GitHubError(f"GitHub {path} did not return JSON") from exc

    def _pages(self, path: str, params: dict, limit: int, stop: Callable[[dict], bool] | None = None) -> list[dict]:
        out: list[dict] = []
        page = 1
        while len(out) < limit:
            batch = self.get(path, {**params, "per_page": PER_PAGE, "page": page})
            if not isinstance(batch, list):
                raise GitHubError(f"GitHub {path} did not return a list")
            for item in batch:
                if stop and stop(item):
                    return out
                out.append(item)
            if len(batch) < PER_PAGE:
                break
            page += 1
        return out[:limit]

    def commits(self, repo: str, branch: str, since: str, until: str, path: str | None = None, limit: int = 500) -> list[dict]:
        params = {"sha": branch, "since": since, "until": until}
        if path:
            params["path"] = path
        return self._pages(f"/repos/{repo}/commits", params, limit)

    def commit(self, repo: str, sha: str) -> dict:
        return self.get(f"/repos/{repo}/commits/{sha}")

    def open_pulls(self, repo: str, since: str, limit: int = 200) -> list[dict]:
        """Open pull requests updated at or after ``since``, newest first."""
        return self._pages(f"/repos/{repo}/pulls", {"state": "open", "sort": "updated", "direction": "desc"}, limit,
                           stop=lambda pr: (pr.get("updated_at") or "") < since)

    def pull_files(self, repo: str, number: int) -> list[dict]:
        return self._pages(f"/repos/{repo}/pulls/{number}/files", {}, 3000)
