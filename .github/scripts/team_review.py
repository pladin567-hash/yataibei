"""Review saved proposal commits using trusted scripts and Git object data."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import html
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tomllib
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener


ROOT = Path(__file__).resolve().parents[2]
SETTINGS = json.loads((ROOT / ".github/team.json").read_text(encoding="utf-8"))
MARKER = "<!-- yataibei-snapshot-comparison -->"
SHA = re.compile(r"[0-9a-f]{40}")
HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)\s*#*\s*$")
LATEX_HEADING = re.compile(r"^\s*\\((?:sub){0,2}section|chapter|paragraph)\*?\{([^}]+)\}")
FENCE = re.compile(r"^ {0,3}(\x60{3,}|~{3,})")
AUTOMATION_FILES = {"README.md", ".gitattributes"}
MAX_TEXT = 2 * 1024 * 1024
FINAL_TITLE = "定稿｜"


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, url):
        return None


class GitHub:
    def __init__(self, repository, token, api_url):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
            raise ValueError("Invalid repository name")
        self.api = f"{api_url.rstrip('/')}/repos/{repository}"
        self.repository = repository
        self.token = token
        self.opener = build_opener(NoRedirects())

    def request(self, path, method="GET", payload=None):
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = Request(
            self.api + path,
            method=method,
            data=data,
            headers={
                "Authorization": "Bearer " + self.token,
                "Accept": "application/vnd.github+json",
                "Content-Type": "application/json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "YATAIBEI-team-review",
            },
        )
        try:
            with self.opener.open(request, timeout=30) as response:
                return json.load(response), response.headers.get("Link", "")
        except HTTPError as error:
            payload = error.read().decode("utf-8", "replace")
            raise RuntimeError(f"GitHub {method} {path} returned HTTP {error.code}: {payload[:500]}") from None

    def pages(self, path, **parameters):
        for page in range(1, 1000):
            query = urlencode({**parameters, "per_page": 100, "page": page})
            items, links = self.request(path + "?" + query)
            yield from items
            if 'rel="next"' not in links:
                return
        raise RuntimeError(f"GitHub pagination limit exceeded for {path}")

    def open_proposals(self):
        return [
            item for item in self.pages("/pulls", state="open", base="main")
            if (item["head"].get("repo") or {}).get("full_name", "").casefold() == self.repository.casefold()
            and item["head"]["ref"] in SETTINGS["branches"]
        ]

    def update_report(self, number, body):
        for comment in self.pages(f"/issues/{number}/comments"):
            if comment["user"]["login"] == "github-actions[bot]" and comment["body"].startswith(MARKER):
                if comment["body"] != body:
                    self.request(f"/issues/comments/{comment['id']}", "PATCH", {"body": body})
                return
        self.request(f"/issues/{number}/comments", "POST", {"body": body})


class Git:
    def __init__(self, root):
        self.root = root

    def run(self, *arguments, allow_missing=False):
        result = subprocess.run(
            ["git", "-C", str(self.root), *arguments],
            capture_output=True,
            env={**os.environ, "GIT_LITERAL_PATHSPECS": "1", "GIT_TERMINAL_PROMPT": "0"},
        )
        if result.returncode:
            if allow_missing:
                return None
            raise RuntimeError(
                f"git {arguments[0]} failed: {result.stderr.decode('utf-8', 'replace').strip()}"
            )
        return result.stdout

    def text(self, *arguments):
        return self.run(*arguments).decode("utf-8").strip()

    def has_commit(self, revision):
        return self.run("cat-file", "-e", revision + "^{commit}", allow_missing=True) is not None

    @lru_cache(maxsize=1024)
    def entry(self, revision, path):
        record = self.run("ls-tree", "-z", revision, "--", path)
        if not record:
            return None
        mode, kind, object_id = record.split(b"\t", 1)[0].split()
        return object_id.decode() if kind == b"blob" and mode in (b"100644", b"100755") else None

    def blob(self, revision, path, limit=None):
        object_id = self.entry(revision, path)
        if not object_id:
            return None
        if limit is not None and int(self.text("cat-file", "-s", object_id)) > limit:
            raise ValueError("File is too large for text comparison")
        return self.run("cat-file", "blob", object_id)

    def changed(self, before, after):
        raw = self.run("diff", "--name-only", "-z", "--no-renames", before, after)
        return [name.decode("utf-8") for name in raw.split(b"\0") if name]

    def commits(self, base, head):
        return self.text("rev-list", "--reverse", "--no-merges", f"{base}..{head}").splitlines()


@dataclass(frozen=True)
class Snapshot:
    branch: str
    sha: str
    title: str
    url: str


@dataclass(frozen=True)
class Change:
    kind: str
    key: str
    label: str
    previous: str
    current: str


def sections(text, latex):
    headings = []
    chunks = {("导语",): []}
    location = ("导语",)
    duplicate_count = defaultdict(int)
    fence = None
    levels = {"chapter": 1, "section": 2, "subsection": 3, "subsubsection": 4, "paragraph": 5}
    for line in text.splitlines():
        marker = FENCE.match(line) if not latex else None
        if marker:
            token = marker[1]
            if fence is None:
                fence = token
            elif token[0] == fence[0] and len(token) >= len(fence) and not line[marker.end():].strip():
                fence = None
            chunks[location].append(line)
            continue
        heading = None if fence else (LATEX_HEADING if latex else HEADING).match(line)
        if heading:
            level = levels[heading[1]] if latex else len(heading[1])
            while headings and headings[-1][0] >= level:
                headings.pop()
            title = heading[2].strip()
            key = tuple(label for _, label in headings) + (title,)
            duplicate_count[key] += 1
            if duplicate_count[key] > 1:
                title += f"（{duplicate_count[key]}）"
            headings.append((level, title))
            location = tuple(label for _, label in headings)
            chunks[location] = []
        else:
            chunks[location].append(line)
    return {
        " / ".join(key): hashlib.sha256(body.encode()).hexdigest()[:12]
        for key, lines in chunks.items()
        if (body := "\n".join(line.rstrip() for line in lines).strip())
    }


def flatten(document, prefix=()):
    if isinstance(document, dict):
        fields = {}
        for name, value in document.items():
            fields.update(flatten(value, (*prefix, name)))
        return fields
    path = ".".join(str(part).replace("\\", "\\\\").replace(".", "\\.") for part in prefix) or "根值"
    return {path: json.dumps(document, ensure_ascii=False, sort_keys=True, default=str)}


def parse_manifest(text):
    items = {}
    files = set()
    for row in csv.DictReader(io.StringIO(text)):
        number, filename, checksum = (row[key].strip() for key in ("附件", "归档文件", "SHA-256"))
        if (not number.isdecimal() or not re.fullmatch(r"[^/\\:\x00-\x1f]+\.xlsb", filename, re.I)
                or not re.fullmatch(r"[0-9a-fA-F]{64}", checksum)):
            raise ValueError("Invalid B data manifest row")
        key = str(int(number))
        if key in items or filename.casefold() in files:
            raise ValueError("Duplicate B data manifest attachment")
        files.add(filename.casefold())
        items[key] = (filename, checksum.lower(), (row.get("版本") or "").strip())
    return items


def describe_content(path, content):
    if content is None:
        return {}
    text = content.decode("utf-8-sig")
    if path == SETTINGS["data_manifest"]:
        return {
            f"附件 {number}": f"{filename} / {version or '未标版本'} / SHA-256 {digest}"
            for number, (filename, digest, version) in parse_manifest(text).items()
        }
    if path.lower().endswith(".json"):
        return flatten(json.loads(text))
    if path.lower().endswith(".toml"):
        return flatten(tomllib.loads(text))
    return sections(text, path.lower().endswith(".tex"))


@lru_cache(maxsize=256)
def snapshot_changes(git, baseline, sha):
    parent = git.text("merge-base", baseline, sha)
    changes = []
    for path in git.changed(parent, sha):
        if path in AUTOMATION_FILES or path.startswith(".github/"):
            continue
        kind = None
        if path == SETTINGS["data_manifest"]:
            kind = "数据清单"
        elif path.startswith(SETTINGS["data_directory"] + "/"):
            kind = "数据文件"
        elif path.lower().endswith((".json", ".toml")):
            kind = "参数"
        elif path.lower().endswith((".md", ".tex")):
            kind = "段落"
        if kind in {"数据清单", "参数", "段落"}:
            try:
                old = describe_content(path, git.blob(parent, path, MAX_TEXT))
                new = describe_content(path, git.blob(sha, path, MAX_TEXT))
            except (ValueError, KeyError, TypeError, csv.Error):
                kind = "整文件"
            else:
                for field in sorted(old.keys() | new.keys()):
                    previous, current = old.get(field, "〈无〉"), new.get(field, "〈无〉")
                    if previous != current:
                        changes.append(Change(kind, f"{path}\0{field}", f"{path} · {field}", previous, current))
                continue
        previous, current = (git.entry(rev, path) or "〈无〉" for rev in (parent, sha))
        changes.append(Change(kind or "整文件", path, path, previous, current))
    return changes


def verify_data(git, revision):
    manifest = git.blob(revision, SETTINGS["data_manifest"], MAX_TEXT)
    if manifest is None:
        raise ValueError("B data manifest missing")
    items = parse_manifest(manifest.decode("utf-8-sig"))
    if set(items) != {str(n) for n in range(1, 11)}:
        raise ValueError("B data manifest must cover attachments 1 through 10")
    folder = SETTINGS["data_directory"]
    expected_paths = {f"{folder}/{filename}" for filename, _, _ in items.values()}
    tree_paths = {
        name.decode("utf-8")
        for name in git.run("ls-tree", "-r", "-z", "--name-only", revision, "--", folder).split(b"\0")
        if name.lower().endswith(b".xlsb")
    }
    if tree_paths != expected_paths:
        raise ValueError("B data manifest and tracked XLSB files do not match")
    for filename, checksum, _ in items.values():
        raw = git.blob(revision, f"{folder}/{filename}")
        if raw is None or hashlib.sha256(raw).hexdigest() != checksum:
            raise ValueError(f"B data checksum mismatch: {filename}")
    return len(items)


def cell(text, limit=240):
    value = str(text).replace("\r", " ").replace("\n", " ")
    value = value if len(value) <= limit else value[:limit - 1] + "…"
    return html.escape(value).translate(str.maketrans({
        "|": "&#124;", "\x60": "&#96;", "@": "&#64;", "[": "&#91;", "]": "&#93;",
    }))


def snapshot_link(snapshot, show_title=False):
    label = f"{snapshot.branch}/{snapshot.sha[:7]}"
    if show_title:
        label += " " + snapshot.title
    return f"[{cell(label, 130)}]({snapshot.url})" if snapshot.url else cell(label, 130)


def render(git, baseline, snapshots, focus=None):
    lines = [MARKER, "### 草稿提交与方案对照", "", f"参照 main 的提交 {baseline[:7]}。"]
    grouped = defaultdict(list)
    by_snapshot = {}
    for snapshot in snapshots:
        changes = snapshot_changes(git, baseline, snapshot.sha)
        by_snapshot[snapshot] = changes
        for change in changes:
            grouped[(change.kind, change.key)].append((snapshot, change))

    lines.extend(["", "每条链接固定到一次提交。最上面的 PR 文件差异随分支最新提交更新。", ""])
    for snapshot, changes in by_snapshot.items():
        lines.append(f"- {snapshot_link(snapshot, show_title=True)} · {len(changes)} 处可对照改动")

    lines.extend(["", "#### 同一处出现不同结果", ""])
    found = False
    for entries in grouped.values():
        if len({change.current for _, change in entries}) < 2:
            continue
        if focus and all(snapshot.branch != focus for snapshot, _ in entries):
            continue
        found = True
        lines.append(f"**{cell(entries[0][1].label)}**")
        for snapshot, change in entries:
            lines.append(f"- {snapshot_link(snapshot)} · {cell(change.previous)} → {cell(change.current)}")
        lines.append("")
    if not found:
        lines.append("已登记的快照中未发现同一处出现不同结果。")

    data = [s for s, edits in by_snapshot.items() if any(e.kind.startswith("数据") for e in edits)]
    parameters = [s for s, edits in by_snapshot.items() if any(e.kind == "参数" for e in edits)]
    if data:
        lines.extend(["", "#### 数据版本变化", ""])
        for snapshot in data:
            for edit in by_snapshot[snapshot]:
                if edit.kind.startswith("数据"):
                    lines.append(f"- {snapshot_link(snapshot)} · {cell(edit.label)} · {cell(edit.previous)} → {cell(edit.current)}")
    if any(a.branch != b.branch for a in data for b in parameters):
        lines.extend(["", "不同个人分支同时涉及数据和参数。优先用同一数据版本重跑对照实验。"])
    lines.extend(["", "段落显示内容摘要，参数和清单显示值。实验效果需要实际运行确认。"])
    return "\n".join(lines)


def hosted_report(git, github, server_url):
    baseline = github.request("/branches/main")[0]["commit"]["sha"]
    if not git.has_commit(baseline):
        git.run("fetch", "--no-tags", "--filter=blob:none", "origin", baseline)
    proposals = github.open_proposals()
    all_snapshots = []
    for pull in proposals:
        branch, head = pull["head"]["ref"], pull["head"]["sha"]
        if not SHA.fullmatch(head):
            raise ValueError("Invalid PR head SHA")
        if not git.has_commit(head):
            git.run("fetch", "--no-tags", "--filter=blob:none", "origin", f"refs/pull/{pull['number']}/head")
        revisions = git.commits(baseline, head)
        if revisions and revisions[-1] != head:
            revisions.append(head)
        for commit in revisions:
            title = git.text("log", "-1", "--format=%s", commit)
            url = f"{server_url}/{github.repository}/pull/{pull['number']}/commits/{commit}"
            all_snapshots.append(Snapshot(branch, commit, title, url))
    overview = render(git, baseline, all_snapshots)
    run_url = f"{server_url}/{github.repository}/actions/runs/{os.environ.get('GITHUB_RUN_ID', '')}"
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        Path(summary).write_text(overview + "\n", encoding="utf-8")
    print(f"Compared {len(all_snapshots)} commits across {len(proposals)} open PRs")
    for pull in proposals:
        recent = github.request(f"/pulls/{pull['number']}")[0]
        if recent["state"] != "open" or recent["head"]["sha"] != pull["head"]["sha"]:
            continue
        body = render(git, baseline, all_snapshots, focus=pull["head"]["ref"])
        if len(body.encode("utf-8")) > 60_000:
            body = f"{MARKER}\n### 草稿提交与方案对照\n\n[打开 Actions 运行摘要]({run_url})查看完整对照。"
        github.update_report(pull["number"], body)


def check_approval_rules(github):
    rules = list(github.pages("/rules/branches/main"))
    valid = [
        rule for rule in rules
        if rule["type"] == "pull_request"
        and rule["parameters"].get("required_approving_review_count") == len(SETTINGS["reviewers"])
        and rule["parameters"].get("dismiss_stale_reviews_on_push") is True
    ]
    if not valid:
        raise RuntimeError("main needs an active ruleset requiring three approvals and dismissing stale reviews")
    eligible = {
        item["login"].casefold()
        for item in github.pages("/collaborators")
        if item.get("permissions", {}).get("push")
    }
    if eligible != set(SETTINGS["reviewers"]):
        raise RuntimeError("Repository writers do not match the three configured reviewers")


def publish_final(git, github, branch, expected_sha, close_draft):
    actor = os.environ["GITHUB_ACTOR"].casefold()
    if actor not in SETTINGS["reviewers"] or branch not in SETTINGS["branches"]:
        raise ValueError("Only team members and the three personal branches are supported")
    if not SHA.fullmatch(expected_sha):
        raise ValueError("Enter the full SHA of the agreed final commit")
    check_approval_rules(github)
    main = github.request("/branches/main")[0]
    head = github.request("/git/ref/heads/" + quote(branch, safe=""))[0]["object"]["sha"]
    if head != expected_sha:
        raise RuntimeError("The branch has changed since the team selected this version")
    if not git.has_commit(head):
        git.run("fetch", "--no-tags", "--filter=blob:none", "origin", head)
    base = main["commit"]["sha"]
    if not git.has_commit(base):
        git.run("fetch", "--no-tags", "--filter=blob:none", "origin", base)
    if git.text("merge-base", base, head) != base or head == base:
        raise RuntimeError("Update the proposal to the current main and save the candidate as a new commit")
    verify_data(git, head)
    candidates = [pull for pull in github.open_proposals() if pull["head"]["ref"] == branch]
    previous = candidates[0] if candidates else None
    if previous and previous["user"]["login"] == "github-actions[bot]" and previous["title"].startswith(FINAL_TITLE):
        if previous["head"]["sha"] != head:
            raise RuntimeError("Found a final PR with a different head")
        print(previous["html_url"])
        return
    if previous and (not previous["draft"] or not close_draft):
        raise RuntimeError("This branch has an open PR. Only an explicitly selected draft can be closed for promotion.")
    title = f"{FINAL_TITLE}{branch} · {head[:7]}"
    body = "\n".join([
        "请在当前提交上由三位队员分别选择 Approve，符合 main 分支保护条件后手动合并。",
        "",
        f"确认版本为 {head}。B 题 10 个工作簿已通过清单校验。",
        *(["", f"讨论及之前提交见草稿 #{previous['number']}。"] if previous else []),
    ])
    if previous:
        github.request(f"/pulls/{previous['number']}", "PATCH", {"state": "closed"})
    try:
        result = github.request("/pulls", "POST", {"title": title, "head": branch, "base": "main", "body": body})[0]
    except Exception:
        if previous and not any(p["head"]["ref"] == branch for p in github.open_proposals()):
            github.request(f"/pulls/{previous['number']}", "PATCH", {"state": "open"})
        raise
    if result["head"]["sha"] != head:
        github.request(f"/pulls/{result['number']}", "PATCH", {"state": "closed"})
        if previous:
            github.request(f"/pulls/{previous['number']}", "PATCH", {"state": "open"})
        raise RuntimeError("The branch changed while opening the final PR. The unsolicited final PR was closed.")
    print(result["html_url"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    local = modes.add_parser("local")
    local.add_argument("--base", default="origin/main")
    local.add_argument("--ref", action="append", default=[])
    data = modes.add_parser("verify-data")
    data.add_argument("--ref", default="HEAD")
    modes.add_parser("report")
    final = modes.add_parser("final")
    final.add_argument("--branch", required=True)
    final.add_argument("--sha", required=True)
    final.add_argument("--close-draft", action="store_true")
    args = parser.parse_args()
    git = Git(ROOT)
    if args.mode == "verify-data":
        revision = git.text("rev-parse", "--verify", args.ref + "^{commit}")
        print(f"Verified {verify_data(git, revision)} B workbooks at {revision[:7]}")
    elif args.mode == "local":
        baseline = git.text("rev-parse", "--verify", args.base + "^{commit}")
        snapshots = []
        for reference in args.ref or ["origin/" + branch for branch in SETTINGS["branches"]]:
            head = git.text("rev-parse", "--verify", reference + "^{commit}")
            for commit in git.commits(baseline, head):
                snapshots.append(Snapshot(reference.removeprefix("origin/"), commit, git.text("log", "-1", "--format=%s", commit), ""))
        print(render(git, baseline, snapshots))
    else:
        github = GitHub(os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_TOKEN"], os.environ["GITHUB_API_URL"])
        if args.mode == "report":
            hosted_report(git, github, os.environ["GITHUB_SERVER_URL"])
        else:
            publish_final(git, github, args.branch, args.sha, args.close_draft)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
