"""依存関係の脆弱性を調べ、結果を共通の形にまとめる(vuln-autofix.yml から呼ばれる)。

使い方: python3 audit.py {npm|go|dotnet|python} [requirements ファイル / pyproject.toml ...]

- 監査コマンド自体の失敗(通信エラーなど)は「脆弱性なし」と扱わず、異常終了にする。
- 対象は moderate 以上。Go は実際に呼び出しているもの、Python は修正版があるものに限る。
- 結果は vuln-report.md と、GITHUB_OUTPUT の vulnerable / fingerprint に書く。
  fingerprint は脆弱性の一覧のハッシュ。同じ内容で Claude Code を毎日起動しないために使う。
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys

SEVERE = {"moderate", "medium", "high", "critical"}


def run(cmd, ok=(0,)):
    p = subprocess.run([shutil.which(cmd[0]) or cmd[0], *cmd[1:]], capture_output=True, text=True, encoding="utf-8")
    if p.returncode not in ok:
        sys.exit(f"監査コマンドが失敗しました: {' '.join(cmd)}\n{p.stdout[-2000:]}\n{p.stderr[-4000:]}")
    return p.stdout


def audit_npm(_):
    data = json.loads(run(["npm", "audit", "--json"], ok=(0, 1)))
    if "vulnerabilities" not in data:
        sys.exit(f"npm audit の結果を読めません: {json.dumps(data)[:2000]}")
    for name, v in data["vulnerabilities"].items():
        for via in v["via"]:
            # 文字列は「依存先が原因」という意味。原因のパッケージ側で数える
            if isinstance(via, dict) and via["severity"] in SEVERE:
                yield name, via["range"], via["severity"], via["url"]


def audit_go(_):
    out = run(["govulncheck", "-format", "json", "./..."])
    decoder, pos = json.JSONDecoder(), 0
    while pos < len(out):
        if out[pos].isspace():
            pos += 1
            continue
        msg, pos = decoder.raw_decode(out, pos)
        finding = msg.get("finding")
        if finding and finding["trace"][0].get("function"):
            t = finding["trace"][0]
            yield t["module"], t.get("version", ""), "called", f"https://pkg.go.dev/vuln/{finding['osv']}"


def audit_dotnet(_):
    data = json.loads(run(["dotnet", "list", "package", "--vulnerable", "--include-transitive", "--format", "json"]))
    if any(p.get("level") == "error" for p in data.get("problems", [])):
        sys.exit(f"dotnet list package が失敗しました: {data['problems']}")
    for project in data["projects"]:
        for fw in project.get("frameworks", []):
            for pkg in fw.get("topLevelPackages", []) + fw.get("transitivePackages", []):
                for v in pkg.get("vulnerabilities", []):
                    if v["severity"].lower() in SEVERE:
                        yield pkg["id"], pkg["resolvedVersion"], v["severity"].lower(), v["advisoryurl"]


def audit_python(files):
    for f in files:
        extras = ["--all-extras"] if f.endswith("pyproject.toml") else []
        lock = os.path.join(os.environ.get("RUNNER_TEMP", "."), "vuln-audit-requirements.txt")
        run(["uv", "pip", "compile", "-q", "--python-version", "3.12", "--python-platform", "linux", *extras, f, "-o", lock])
        out = run(["uvx", "pip-audit", "-r", lock, "--no-deps", "--disable-pip", "-f", "json"], ok=(0, 1))
        os.remove(lock)
        for dep in json.loads(out)["dependencies"]:
            for v in dep.get("vulns", []):
                if v["fix_versions"]:
                    yield f"{dep['name']} ({f})", dep["version"], "-", f"https://osv.dev/vulnerability/{v['id']}"


def main():
    kind, files = sys.argv[1], sys.argv[2:]
    found = sorted(set({"npm": audit_npm, "go": audit_go, "dotnet": audit_dotnet, "python": audit_python}[kind](files)))
    lines = ["| パッケージ | 該当する版 | 深刻度 | アドバイザリ |", "|---|---|---|---|"]
    lines += [f"| {n} | `{ver}` | {sev} | {url} |".replace("||", "\\|\\|") for n, ver, sev, url in found]
    report = "\n".join(lines) if found else "該当する脆弱性はありません。"
    with open("vuln-report.md", "w", encoding="utf-8", newline="\n") as f:
        f.write(report + "\n")
    print(report)
    key = "\n".join(sorted({f"{n} {url}" for n, _, _, url in found}))
    fingerprint = hashlib.sha256(key.encode()).hexdigest()[:16]
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write(f"vulnerable={'true' if found else 'false'}\nfingerprint={fingerprint}\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
