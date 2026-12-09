#!/usr/bin/env python3
"""Find companies that newly use IBM Granite Speech models and add them to ADOPTERS.md.

Sources:
  * Hugging Face: repos whose base model is an official ibm-granite speech model, or whose
    name matches granite-speech, owned by an HF *organization* (individual users are skipped).
  * GitHub: code search (needs SEARCH_TOKEN, a token that can search public code) or, if that
    is missing, repository search, for repos owned by a GitHub *organization*.

Owners already linked anywhere in ADOPTERS.md, or listed in .github/adopters/ignore.txt, are skipped.
Each new owner is sorted into one of the ADOPTERS.md tables (products, platforms, evaluation) by keywords in
its name, description and model card / README, together with the Granite Speech models it mentions.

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


# ---------------------------------------------------------------- model names and categories

MODEL_RE = re.compile(
    r"granite[-_ ]?(?:speech[-_ ]?)?(\d)[._](\d)[-_ ]?(\d+(?:\.\d+)?[mb])?(?:[-_ ]?speech)?"
    r"((?:[-_](?:plus|nar|turboctc|nc))*)|granite5[-_]speech", re.I)


def models_in(text):
    """Short Granite Speech model names mentioned in text, e.g. {'5.0-2b', '4.1-2b-plus'}."""
    found = set()
    for m in MODEL_RE.finditer(text or ""):
        if m.group(0).lower().startswith("granite5"):
            found.add("5.0-2b")
            continue
        major, minor, size, suffix = m.group(1), m.group(2), (m.group(3) or "").lower(), (m.group(4) or "").lower()
        if f"{major}.{minor}" not in {"3.2", "3.3", "4.0", "4.1", "5.0"}:
            continue
        if not re.search(r"speech|turboctc", m.group(0), re.I):
            continue  # a Granite language model, not a speech model
        found.add(f"{major}.{minor}-{size}{suffix.replace('_', '-')}" if size else f"{major}.{minor}")
    # drop a bare version ("4.1") when a specific model of that version was also found
    return {f for f in found if "-" in f or not any(g.startswith(f + "-") for g in found)}


def fmt_models(found, fallback):
    def key(x):
        return [-int(n) if n.isdigit() else 0 for n in re.findall(r"\d+", x)] + [len(x)]
    return ", ".join(sorted(found, key=key)) if found else fallback


# Order matters: on a tie, the earlier category wins.
CATEGORIES = {
    "Products that ship Granite Speech":
        r"\bapps?\b|application|dictation|desktop|mobile|\bios\b|android|macos|windows|assistant|notes|meeting|"
        r"subtitle|caption|plugin|extension|hotkey|keyboard|translator|voice typing|transcription tool",
    "Evaluation and research use":
        r"benchmark|leaderboard|evaluat|\beval\b|hallucinat|\bwer\b|research|\bstudy\b",
    "Platforms and infrastructure that offer or serve Granite Speech":
        r"inference|runtime|engine|server|gateway|framework|\bsdk\b|library|quantiz|gguf|onnx|tensorrt|\bmlx\b|coreml|"
        r"litert|conver(?:sion|ted)|weights|deploy|serving|\bapi\b|kernel|compiler|\btpu\b|\bnpu\b|cluster|hosting",
}


def classify(headline, body, default):
    """Pick a table by keyword hits: words in the name/description count 4x, other text 1x (at most 4)."""
    best, best_score, best_words = default, 0, []
    for table, pattern in CATEGORIES.items():
        rx = re.compile(pattern, re.I)
        head_hits = {m.group(0).lower() for m in rx.finditer(headline)}
        body_hits = {m.group(0).lower() for m in rx.finditer(body)} - head_hits
        score = 4 * len(head_hits) + min(len(body_hits), 4)
        if score > best_score:
            best, best_score, best_words = table, score, sorted(head_hits) + sorted(body_hits)
    reason = ("matched " + ", ".join(f"`{w}`" for w in best_words[:5])) if best_words else "no keywords matched; default"
    return best, reason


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
        details = (org.get("details") or "").strip()
        found = models_in(" ".join(m["id"] for m in models) + " " + base + " " + (readme or "")[:4000])
        # Uploaded model cards are mostly copies of IBM's card, so only the top (the uploader's own notes) is used.
        card_top = re.sub(r"^---.*?---", "", readme or "", count=1, flags=re.S)[:1500]
        table, reason = classify(f"{owner} {org.get('fullname', '')} {details}",
                                 card_top + " " + " ".join(m["id"] for m in models),
                                 "Platforms and infrastructure that offer or serve Granite Speech")
        signal = f"[{top['id']}](https://huggingface.co/{top['id']})" + (f" ({created})" if created else "")
        if product:
            signal += f"; [{urllib.parse.urlparse(product).netloc}]({product})"
        if len(models) > 1:
            signal += f"; {len(models)} repos in total"
        out.append({
            "owner": owner,
            "company": org.get("fullname") or owner,
            "use": details.replace("|", "/").replace("\n", " ")[:140]
                   or f"Publishes {len(models)} Granite Speech model repo(s) on Hugging Face",
            "model": fmt_models(found, base),
            "table": table,
            "reason": reason,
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
        _, readme = get(f"https://raw.githubusercontent.com/{full}/HEAD/README.md")
        ev_text = ""
        if "/blob/" in evidence:
            raw = evidence.replace("https://github.com/", "https://raw.githubusercontent.com/").replace("/blob/", "/", 1)
            _, ev_text = get(raw)
        found = models_in((readme or "")[:20000] + " " + (ev_text or "")[:200000] + " " + full)
        table, reason = classify(f"{full} {desc}", (readme or "")[:6000], "Products that ship Granite Speech")
        desc = desc.strip().replace("|", "/")[:140]
        path = urllib.parse.unquote(evidence.split("/blob/", 1)[-1].split("/", 1)[-1]) if "/blob/" in evidence else full
        best[owner] = {
            "owner": owner,
            "company": owner,
            "use": desc or f"Mentions `{term}` in {full}",
            "model": fmt_models(found, "Granite Speech (version not stated)"),
            "table": table,
            "reason": reason,
            "signal": (f"[{full}: {path}]({evidence})" if path != full else f"[{full}]({evidence})")
                      + f" (★{repo['stargazers_count']})",
            "source": "GitHub",
            "stars": repo["stargazers_count"],
        }
    return sorted(best.values(), key=lambda c: -c["stars"])


# ---------------------------------------------------------------- write

def write_rows(text, rows, today):
    """Append each row to the end of the table under its category heading."""
    lines = text.split("\n")
    for c in rows:
        row = f"| {c['company']} | {c['use']} | {c['model']} | {c['signal']}; found {today} by the discovery job |"
        heading = next((i for i, l in enumerate(lines) if l.strip() == f"## {c['table']}"), None)
        if heading is None:  # heading renamed or missing: add the section at the end
            lines += ["", f"## {c['table']}", "", "| Company | Use | Granite Speech model(s) | Signal |",
                      "|---|---|---|---|", row]
            continue
        i = heading + 1
        while i < len(lines) and not lines[i].startswith("|"):
            i += 1
        while i < len(lines) and lines[i].startswith("|"):
            i += 1
        lines.insert(i, row)
    return "\n".join(lines)


def short(table):
    return {"Products": "Products", "Platforms": "Platforms", "Evaluation": "Evaluation"}[table.split()[0]]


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
        print(f"  - {c['company']} -> {short(c['table'])} ({c['reason']}) [{c['model']}] {c['signal']}")
    if dry or not rows:
        return
    today = dt.date.today().isoformat()
    open(ADOPTERS, "w", encoding="utf-8").write(write_rows(text, rows, today))
    summary = os.environ.get("SUMMARY_FILE")
    if summary:
        with open(summary, "w", encoding="utf-8") as f:
            f.write("| Company | Added to | Why | Model(s) | Source |\n|---|---|---|---|---|\n")
            f.write("\n".join(f"| {c['company']} | {short(c['table'])} | {c['reason']} | {c['model']} | {c['source']} |"
                              for c in rows) + "\n")


if __name__ == "__main__":
    main()
