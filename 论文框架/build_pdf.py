"""Build the paper PDF and check that it matches the sources in a commit."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


PAPER = Path(__file__).resolve().parent
PDF = PAPER / "B题论文.pdf"
BUILD_RECORD = PAPER / "pdf-build.json"
TEXT_INPUTS = {".tex", ".bib", ".sty", ".cls", ".py"}
FIGURE_INPUTS = {".eps", ".jpeg", ".jpg", ".pdf", ".png", ".svg"}


def source_digest():
    digest = hashlib.sha256()
    for path in sorted(PAPER.rglob("*"), key=lambda item: item.relative_to(PAPER).as_posix()):
        relative = path.relative_to(PAPER)
        if not path.is_file() or any(part.startswith(".") for part in relative.parts):
            continue
        suffix = path.suffix.lower()
        if suffix in TEXT_INPUTS:
            content = path.read_bytes().replace(b"\r\n", b"\n")
        elif relative.parts[0] == "figures" and suffix in FIGURE_INPUTS:
            content = path.read_bytes()
        else:
            continue
        name = relative.as_posix().encode("utf-8")
        digest.update(name + b"\0")
        digest.update(hashlib.sha256(content).digest())
    return digest.hexdigest()


def check():
    if not PDF.is_file() or not BUILD_RECORD.is_file():
        raise ValueError("缺少已编译的 PDF 或构建记录。请运行 build_pdf.py。")
    record = json.loads(BUILD_RECORD.read_text(encoding="utf-8"))
    if record.get("source_sha256") != source_digest():
        raise ValueError("论文源稿、代码或插图已更新。请运行 build_pdf.py 重编 PDF。")
    content = PDF.read_bytes()
    if not content.startswith(b"%PDF-") or record.get("pdf_sha256") != hashlib.sha256(content).hexdigest():
        raise ValueError("PDF 与构建记录不一致。请运行 build_pdf.py 重编。")
    print(f"已核对 {PDF.name} 与当前论文源稿。")


def build():
    sources = source_digest()
    with tempfile.TemporaryDirectory(prefix=".paper-build-", dir=PAPER) as temp:
        output = Path(temp)
        command = [
            "xelatex", "-interaction=nonstopmode", "-halt-on-error",
            "-file-line-error", f"-output-directory={output.as_posix()}", "main.tex",
        ]
        for _ in range(2):
            result = subprocess.run(command, cwd=PAPER, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
            if result.returncode:
                raise ValueError("\n".join(result.stdout.splitlines()[-40:]))

        log = result.stdout
        if "undefined references" in log or "Missing character:" in log:
            raise ValueError("编译后仍有未解析的引用或缺字。\n" + log)
        if source_digest() != sources:
            raise ValueError("编译期间源稿有改动。请重新运行 build_pdf.py。")

        compiled = output / "main.pdf"
        content = compiled.read_bytes()
        if not content.startswith(b"%PDF-"):
            raise ValueError("XeLaTeX 未生成有效 PDF。")
        record = {"source_sha256": sources, "pdf_sha256": hashlib.sha256(content).hexdigest()}
        record_path = output / BUILD_RECORD.name
        record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        compiled.replace(PDF)
        record_path.replace(BUILD_RECORD)
    check()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="仅检查 PDF 对应的源稿与构建记录")
    args = parser.parse_args()
    try:
        if args.check:
            check()
        else:
            build()
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
