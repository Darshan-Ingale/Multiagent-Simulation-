from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
from pathlib import Path


MERMAID_BLOCK_RE = re.compile(r"```mermaid\s*\n(.*?)```", re.DOTALL)
HEADING_RE = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)


def slugify(text: str) -> str:
    lowered = text.strip().lower()
    cleaned = re.sub(r"[^a-z0-9]+", "_", lowered)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned or "diagram"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract Mermaid diagrams from ARCHITECTURE_DIAGRAM.md and optionally export SVG/PNG files."
    )
    parser.add_argument(
        "--input",
        default="ARCHITECTURE_DIAGRAM.md",
        help="Markdown file containing Mermaid diagrams.",
    )
    parser.add_argument(
        "--output-dir",
        default="diagram_exports",
        help="Directory for extracted diagram sources and rendered outputs.",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        default=["svg"],
        choices=["svg", "png"],
        help="Rendered output formats to request when Mermaid CLI is available.",
    )
    parser.add_argument(
        "--theme",
        default="default",
        help="Mermaid theme passed to Mermaid CLI.",
    )
    parser.add_argument(
        "--background",
        default="white",
        help="Background color for PNG export via Mermaid CLI.",
    )
    parser.add_argument(
        "--mmdc",
        default=None,
        help="Optional full path to Mermaid CLI executable, for example %APPDATA%\\npm\\mmdc.cmd on Windows.",
    )
    return parser.parse_args()


def extract_diagrams(markdown_text: str) -> list[tuple[str, str]]:
    headings = list(HEADING_RE.finditer(markdown_text))
    blocks = list(MERMAID_BLOCK_RE.finditer(markdown_text))
    diagrams: list[tuple[str, str]] = []

    for index, block in enumerate(blocks, start=1):
        heading_text = f"diagram_{index}"
        for heading in headings:
            if heading.start() < block.start():
                heading_text = heading.group(1)
            else:
                break
        diagrams.append((heading_text, block.group(1).strip() + "\n"))
    return diagrams


def write_sources(diagrams: list[tuple[str, str]], source_dir: Path) -> list[Path]:
    source_dir.mkdir(parents=True, exist_ok=True)
    written_paths: list[Path] = []
    for index, (heading, source) in enumerate(diagrams, start=1):
        filename = f"{index:02d}_{slugify(heading)}.mmd"
        path = source_dir / filename
        path.write_text(source, encoding="utf-8")
        written_paths.append(path)
    return written_paths


def resolve_mmdc_executable() -> str | None:
    for candidate in ("mmdc.cmd", "mmdc"):
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    appdata = os.environ.get("APPDATA")
    if appdata:
        fallback = Path(appdata) / "npm" / "mmdc.cmd"
        if fallback.exists():
            return str(fallback)
    return None


def run_mmdc(executable: str, input_path: Path, output_path: Path, theme: str, background: str) -> None:
    command = [
        executable,
        "-i",
        str(input_path),
        "-o",
        str(output_path),
        "-t",
        theme,
    ]
    if output_path.suffix.lower() == ".png":
        command.extend(["-b", background])
    subprocess.run(command, check=True)


def main() -> int:
    args = parse_args()
    root_dir = Path(__file__).resolve().parent.parent
    input_path = (root_dir / args.input).resolve() if not Path(args.input).is_absolute() else Path(args.input).resolve()
    output_dir = (root_dir / args.output_dir).resolve() if not Path(args.output_dir).is_absolute() else Path(args.output_dir).resolve()

    markdown_text = input_path.read_text(encoding="utf-8")
    diagrams = extract_diagrams(markdown_text)
    if not diagrams:
        print("No Mermaid diagrams found.")
        return 1

    source_dir = output_dir / "src"
    render_dir = output_dir / "rendered"
    written_sources = write_sources(diagrams, source_dir)
    render_dir.mkdir(parents=True, exist_ok=True)

    print(f"Extracted {len(written_sources)} Mermaid source files to {source_dir}")

    mmdc_path = args.mmdc or resolve_mmdc_executable()
    if not mmdc_path:
        print("Mermaid CLI (mmdc) was not found on PATH.")
        print("Source .mmd files were created, but rendered PNG/SVG files were not generated.")
        print("To render later, install Mermaid CLI and re-run:")
        print(f"  python tools\\export_mermaid_diagrams.py --input {input_path.name} --output-dir {output_dir.name} --formats {' '.join(args.formats)}")
        print("Or pass the full Mermaid CLI path explicitly:")
        print(f"  python tools\\export_mermaid_diagrams.py --mmdc \"%APPDATA%\\npm\\mmdc.cmd\" --input {input_path.name} --output-dir {output_dir.name} --formats {' '.join(args.formats)}")
        print("Mermaid CLI install reference:")
        print("  npm install -g @mermaid-js/mermaid-cli")
        return 0

    rendered_count = 0
    for source_path in written_sources:
        for file_format in args.formats:
            output_path = render_dir / f"{source_path.stem}.{file_format}"
            run_mmdc(mmdc_path, source_path, output_path, args.theme, args.background)
            rendered_count += 1
            print(f"Rendered {output_path.name}")

    print(f"Rendered {rendered_count} diagram files to {render_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
