"""Validate Overleaf pdfLaTeX safety, copy referenced figures, and build Overleaf upload ZIP (STEP-046)."""

from __future__ import annotations

import re
import shutil
import zipfile
from pathlib import Path

from pptx import Presentation

from src.data.load_dengue import get_project_root

REQUIRED_IDS = ("232-15-700", "232-15-258", "232-15-143", "232-15-146", "232-15-759")


def validate_tex(tex_path: Path, fig_dir_src: Path, release_dir: Path) -> Path:
    text = tex_path.read_text(encoding="utf-8")

    # 1. Zero non-ASCII characters (guarantees standard pdfLaTeX compiles cleanly on Overleaf)
    non_ascii = [(i + 1, c) for i, line in enumerate(text.splitlines()) for c in line if ord(c) > 127]
    assert not non_ascii, f"Non-ASCII chars found in .tex: {non_ascii[:5]}"

    # 2. Balanced environments
    begins = re.findall(r"\\begin\{([^}]+)\}", text)
    ends = re.findall(r"\\end\{([^}]+)\}", text)
    assert sorted(begins) == sorted(ends), f"Unbalanced environments: {set(begins) ^ set(ends)}"

    # 3. Verify all \section headings match Sections 2..17 (after Cover Page = Section 1)
    sections = re.findall(r"\\section\{([^}]+)\}", text)
    assert len(sections) == 16, f"Expected 16 numbered sections (2..17 after Cover Page 1), got {len(sections)}: {sections}"
    assert sections[0] == "Abstract"
    assert sections[-1] == "References"

    # 4. Check unescaped '_' outside $...$, \includegraphics{...}, \path{...}, \label{...}, \ref{...}
    cleaned = re.sub(r"\\(?:includegraphics(?:\[[^\]]*\])?|path|url|label|ref|cite)\{[^}]*\}", "", text)
    cleaned = re.sub(r"\$[^$]+\$", "", cleaned)
    cleaned = cleaned.replace(r"\_", "")
    bad_underscores = [(i + 1, ln.strip()) for i, ln in enumerate(cleaned.splitlines()) if "_" in ln]
    assert not bad_underscores, f"Unescaped underscores in text: {bad_underscores[:5]}"

    # 4b. Check unescaped '&' outside tabular/url/href/path
    no_tbl = re.sub(r"\\begin\{tabular\}.*?\\end\{tabular\}", "", text, flags=re.DOTALL)
    no_url_amps = re.sub(r"\\(?:url|href|path)\{[^}]*\}", "", no_tbl)
    bad_amps = [(i + 1, ln.strip()) for i, ln in enumerate(no_url_amps.splitlines()) if re.search(r"(?<!\\)&", ln)]
    assert not bad_amps, f"Unescaped ampersands outside tabular: {bad_amps[:5]}"

    # 5. Check tabular column counts on every data row
    for tbl_match in re.finditer(r"\\begin\{tabular\}\{((?:[^{}]|\{[^{}]*\})+)\}(.*?)\\end\{tabular\}", text, flags=re.DOTALL):
        colspec, body = tbl_match.group(1), tbl_match.group(2)
        colspec_clean = re.sub(r"@\{[^}]*\}", "", re.sub(r"p\{[^}]+\}", "p", colspec))
        ncols = len(re.findall(r"[lcrp]", colspec_clean))
        for row_idx, raw_row in enumerate(body.split(r"\\"), start=1):
            row = raw_row.strip()
            if not row or row in (r"\bottomrule", r"\midrule", r"\toprule"):
                continue
            row_no_hdr = re.sub(r"\\(?:toprule|midrule|bottomrule)", "", row).strip()
            if not row_no_hdr:
                continue
            # Count unescaped '&'
            n_amps = len(re.findall(r"(?<!\\)&", row_no_hdr))
            assert n_amps == ncols - 1, f"Tabular row #{row_idx} expected {ncols - 1} '&', got {n_amps}: {row_no_hdr[:120]}"

    # 6. Copy all referenced figures cleanly into release_dir/figures/
    out_fig_dir = release_dir / "figures"
    out_fig_dir.mkdir(parents=True, exist_ok=True)
    inc_figs = sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{figures/([^}]+)\}", text)))
    assert len(inc_figs) >= 10, f"Expected >=10 figures, got {len(inc_figs)}"
    for fname in inc_figs:
        src = fig_dir_src / fname
        assert src.exists(), f"Missing figure referenced in .tex: {src}"
        shutil.copy2(src, out_fig_dir / fname)

    # 7. Bundle Overleaf-ready ZIP
    zip_path = release_dir / "DengueWatch_Report_Overleaf.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(tex_path, arcname="DengueWatch_Project_Report.tex")
        for fname in inc_figs:
            zf.write(out_fig_dir / fname, arcname=f"figures/{fname}")

    return zip_path


def validate_pptx(pptx_path: Path) -> None:
    prs = Presentation(str(pptx_path))
    assert len(prs.slides) == 12, f"Expected 12 slides, got {len(prs.slides)}"
    for idx, slide in enumerate(prs.slides, start=1):
        all_text = "\n".join(shape.text for shape in slide.shapes if shape.has_text_frame)
        for sid in REQUIRED_IDS:
            assert sid in all_text, f"Slide {idx} missing mandatory Student ID {sid} in footer/content"


def main() -> None:
    root = get_project_root()
    release_dir = root / "reports" / "releases" / "COURSE_FINAL"
    tex_path = release_dir / "DengueWatch_Project_Report.tex"
    pptx_path = release_dir / "DengueWatch_Presentation_Group06.pptx"

    zip_path = validate_tex(tex_path, root / "reports" / "figures", release_dir)
    validate_pptx(pptx_path)
    print(f"LATEX_OK: {tex_path} ({tex_path.stat().st_size} bytes)")
    print(f"OVERLEAF_ZIP_OK: {zip_path} ({zip_path.stat().st_size} bytes)")
    print(f"PPTX_OK: {pptx_path} ({pptx_path.stat().st_size} bytes, 12/12 slides verified with all 5 student IDs)")


if __name__ == "__main__":
    main()
