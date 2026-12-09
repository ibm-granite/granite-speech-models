#!/usr/bin/env python3
"""Find companies that newly use IBM Granite Speech models and add them to ADOPTERS.md.

Sources:
  * Hugging Face: repos whose base model is an official ibm-granite speech model, or whose
    name matches granite-speech, owned by an HF *organization* (individual users are skipped).
  * GitHub: code search (needs SEARCH_TOKEN, a token that can search public code) or, if that
    is missing, repository search, for repos owned by a GitHub *organization*.

Owners already linked anywhere in ADOPTERS.md, or listed in .github/adopters/ignore.txt, are skipped.
New owners are written to the "Auto-discovered" section between the marker comments.

Standard library only. Usage: python .github/adopters/discover.py [--dry-run]
"""
import datetime as dt
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # repo root (this file is .github/adopters/discover.py)
ADOPTERS = os.path.join(ROOT, "ADOPTERS.md")
IGNORE = os.path.join(HERE, "ignore.txt")
START, END = "<!-- auto-discovered:start -->", "<!-- auto-discovered:end -->"
MAX_NEW_PER_RUN = int(os.environ.get("MAX_NEW_PER_RUN", "25"))
GH_MIN_STARS = int(os.environ.get("GH_MIN_STARS", "5"))
GH_QUERIES = ["granite-speech", "granite_speech", "GraniteSpeechForConditionalGeneration",
              "GraniteSpeech5ForCTC", "granite5-speech"]
# Repos that only list or link models (awesome lists, directories, job boards) rather than use them.
LISTY = re.compile(r"awesome|curated|list|jobs|icons|papers|survey|tracked|directory|catalogue|news|digest|resources", re.I)
# A GitHub match counts if the repo is about speech or the match sits in code or config, not just prose.
SPEECHY = re.compile(r"speech|voice|asr|stt|transcri|audio|dictat|whisper|caption|subtitle|diariz", re.I)
PROSE = re.compile(r"\.(md|mdx|rst|txt|html?)$|(^|/)readme", re.I)
UA = {"User-Agent": "granite-speech-adopters-bot"}
# Links in model cards that say nothing about the uploader's product.
BORING_URL = re.compile(
    r"huggingface\.co|hf\.co|github\.com/(ggml-org|ibm-granite|huggingface|vllm-project)|arxiv\.org|"
    r"apache\.org|creativecommons|shields\.io|ldc\.upenn|colab\.research|ibm\.com|ibm\.biz|localhost|"
    r"127\.0\.0\.1|github\.com/handy-computer|github\.com/0xShug0|github\.com/Blaizzy|openslr\.org|mozilla|commonvoice|pytorch\.org|python\.org|ollama\.com/download|docs\.vllm|brew\.sh|cdn-", re.I)


def get(url, headers=None, retries=3):
    hdrs = dict(UA, **(headers or {}))
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=hdrs), timeout=60) as r:
                body = r.read().decode("utf-8", "replace")
                return r.status, body
        except urllib.error.HTTPError as e:
            if e.code in (403, 429) and attempt < retries - 1:  # rate limited
                time.sleep(int(e.headers.get("Retry-After", "60")))
                continue
            return e.code, ""
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(5)
                continue
            print(f"warning: {url}: {e!r}", file=sys.stderr)
            return 0, ""
    return 0, ""


def get_json(url, headers=None):
    code, body = get(url, headers)
    try:
        return code, json.loads(body) if body else None
    except json.JSONDecodeError:
        return code, None


# ---------------------------------------------------------------- known owners

def known_owners(text):
    owners = set()
    for host, owner in re.findall(r"https?://(huggingface\.co|github\.com)/(?:spaces/)?([A-Za-z0-9_.-]+)", text):
        owners.add(owner.lower())
    if os.path.exists(IGNORE):
        for line in open(IGNORE, encoding="utf-8"):
            line = line.split("#", 1)[0].strip()
            if line:
                owners.add(line.lower())
    return owners


# ---------------------------------------------------------------- Hugging Face

def hf_official_models():
    _, models = get_json("https://huggingface.co/api/models?author=ibm-granite&search=speech&limit=200")
    return sorted(m["id"] for m in (models or []))


def hf_candidates(known):
    repos = {}  # id -> info
    official = hf_official_models()
    queries = []
    for mid in official:
        for prefix in ("", "finetune:", "quantized:", "adapter:", "merge:"):
            queries.append("filter=" + urllib.parse.quote(f"base_model:{prefix}{mid}"))
    for term in ("granite-speech", "granite_speech", "granite-4.0-1b-speech", "granite5-speech"):
        queries.append("search=" + urllib.parse.quote(term))
    for q in queries:
        _, models = get_json(f"https://huggingface.co/api/models?{q}&limit=1000&full=false")
        for m in models or []:
            repos.setdefault(m["id"], m)

    by_owner = {}
    for rid, m in repos.items():
        owner = rid.split("/", 1)[0]
        if owner.lower() in known:
            continue
        by_owner.setdefault(owner, []).append(m)

    out = []
    for owner, models in sorted(by_owner.items()):
        code, org = get_json(f"https://huggingface.co/api/organizations/{owner}/overview")
        if code != 200 or not org:
            continue  # a user account, not an organization
        models.sort(key=lambda m: m.get("createdAt", ""), reverse=True)
        top = models[0]
        _, info = get_json(f"https://huggingface.co/api/models/{top['id']}")
        base = ""
        if info:
            for tag in info.get("tags", []):
                if tag.startswith("base_model:") and "ibm-granite/" in tag:
                    base = tag.split("ibm-granite/", 1)[1]
                    break
        if not base:
            match = re.search(r"granite[-_]?(?:speech[-_]?)?[0-9][-_.0-9a-z]*", top["id"], re.I)
            base = match.group(0) if match else "granite-speech"
        _, readme = get(f"https://huggingface.co/{top['id']}/raw/main/README.md")
        product = next((u for u in re.findall(r"https?://[^\s)\]>\"'`]+", readme or "")
                       if not BORING_URL.search(u)), "")
        created = (top.get("createdAt") or "")[:10]
        signal = f"[{top['id']}](https://huggingface.co/{top['id']})" + (f" ({created})" if created else "")
        if product:
            signal += f"; [{urllib.parse.urlparse(product).netloc}]({product})"
        if len(models) > 1:
            signal += f"; {len(models)} repos in total"
        out.append({
            "owner": owner,
            "company": org.get("fullname") or owner,
            "use": (org.get("details") or "").strip().replace("|", "/")[:140] or "Hugging Face uploads",
            "model": base,
            "signal": signal,
            "source": "Hugging Face",
        })
    return out


# ---------------------------------------------------------------- GitHub

def gh_candidates(known):
    token = os.environ.get("SEARCH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    hits = {}  # full_name -> (html_url of evidence file or repo, matched term)

    use_code = bool(os.environ.get("SEARCH_TOKEN"))
    for term in GH_QUERIES:
        for page in range(1, 4):
            if use_code:
                url = ("https://api.github.com/search/code?per_page=100&page=%d&q=%s"
                       % (page, urllib.parse.quote(f'"{term}"')))
            else:
                url = ("https://api.github.com/search/repositories?per_page=100&page=%d&q=%s"
                       % (page, urllib.parse.quote(f"{term} in:name,description,readme fork:false")))
            code, data = get_json(url, headers)
            items = (data or {}).get("items", [])
            for it in items:
                repo = it["repository"] if use_code else it
                full = repo["full_name"]
                if full.split("/")[0].lower() in known:
                    continue
                hits.setdefault(full, (it.get("html_url") or repo["html_url"], term))
            if len(items) < 100:
                break
            time.sleep(7 if use_code else 2)  # code search allows about 10 requests a minute
        time.sleep(7 if use_code else 2)

    best = {}  # owner -> candidate (most-starred repo)
    for full, (evidence, term) in hits.items():
        code, repo = get_json(f"https://api.github.com/repos/{full}", headers)
        if code != 200 or not repo or repo.get("fork") or repo.get("archived"):
            continue
        if repo["owner"]["type"] != "Organization" or repo.get("stargazers_count", 0) < GH_MIN_STARS:
            continue
        desc = (repo.get("description") or "")
        if LISTY.search(full) or LISTY.search(desc):
            continue
        in_code = "/blob/" in evidence and not PROSE.search(evidence)
        if not (in_code or SPEECHY.search(full) or SPEECHY.search(desc)):
            continue
        owner = repo["owner"]["login"]
        if owner in best and best[owner]["stars"] >= repo["stargazers_count"]:
            continue
        desc = desc.strip().replace("|", "/")[:140]
        path = urllib.parse.unquote(evidence.split("/blob/", 1)[-1].split("/", 1)[-1]) if "/blob/" in evidence else full
        best[owner] = {
            "owner": owner,
            "company": owner,
            "use": desc or f"Mentions `{term}` in {full}",
            "model": term,
            "signal": (f"[{full}: {path}]({evidence})" if path != full else f"[{full}]({evidence})")
                      + f" (★{repo['stargazers_count']})",
            "source": "GitHub",
            "stars": repo["stargazers_count"],
        }
    return sorted(best.values(), key=lambda c: -c["stars"])


# ---------------------------------------------------------------- write

def write_rows(text, rows, today):
    if START not in text:
        text = text.rstrip() + "\n\n" + SECTION_TEMPLATE + "\n"
    head, rest = text.split(START, 1)
    body, tail = rest.split(END, 1)
    lines = body.strip("\n").splitlines()
    for c in rows:
        lines.append(f"| {c['company']} | {c['use']} | {c['model']} | {c['signal']} | {c['source']} | {today} |")
    return head + START + "\n" + "\n".join(lines) + "\n" + END + tail


SECTION_TEMPLATE = f"""## Recently discovered (pending review)

A discovery job ([.github/adopters/discover.py](.github/adopters/discover.py), run by hand from the Actions tab) proposes organizations that newly
publish Granite Speech artifacts on Hugging Face or GitHub, in a pull request. Rows here were found
automatically and are **not yet verified**. When reviewing: move a confirmed row into the tables above, and
for a false positive delete the row and add its owner to [.github/adopters/ignore.txt](.github/adopters/ignore.txt).

{START}
| Organization | Description | Granite Speech model / match | Signal | Source | Found |
|---|---|---|---|---|---|
{END}"""


def main():
    dry = "--dry-run" in sys.argv
    text = open(ADOPTERS, encoding="utf-8").read()
    known = known_owners(text)
    cands = hf_candidates(known) + gh_candidates(known)
    seen, rows = set(), []
    for c in cands:
        key = c["owner"].lower()
        if key in seen:
            continue
        seen.add(key)
        rows.append(c)
    rows = rows[:MAX_NEW_PER_RUN]
    print(f"{len(rows)} new organization(s)")
    for c in rows:
        print(f"  - {c['company']} [{c['source']}] {c['signal']}")
    if dry or not rows:
        return
    today = dt.date.today().isoformat()
    open(ADOPTERS, "w", encoding="utf-8").write(write_rows(text, rows, today))
    summary = os.environ.get("SUMMARY_FILE")
    if summary:
        with open(summary, "w", encoding="utf-8") as f:
            f.write("\n".join(f"- **{c['company']}** ({c['source']}): {c['signal']}" for c in rows) + "\n")


if __name__ == "__main__":
    main()
