"""检查统一环境、源码、Notebook 和本地文档链接；不启动长时间模型训练。"""
import ast
import importlib.metadata
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit

import nbformat
from packaging.requirements import Requirement
import yaml


ROOT = Path(__file__).resolve().parents[1]


def repository_files():
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=ROOT, check=True, capture_output=True, text=True,
    )
    return sorted({ROOT / name for name in result.stdout.split("\0")
                   if name and (ROOT / name).is_file()})


def requirements(path, seen=None):
    seen = set() if seen is None else seen
    path = path.resolve()
    if path in seen:
        return
    seen.add(path)
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("-r "):
            yield from requirements(path.parent / line[3:].strip(), seen)
        else:
            yield Requirement(line)


def main():
    failures = []
    files = repository_files()
    environment = yaml.safe_load((ROOT / "environment.yml").read_text())
    if environment.get("name") != "newbie":
        failures.append("environment.yml 的环境名应为 newbie")
    if (Path(sys.prefix).name != "newbie"
            or not (Path(sys.prefix) / "conda-meta").is_dir()):
        failures.append("请先 conda activate newbie，再运行检查")
    pip_dependencies = [d["pip"] for d in environment["dependencies"]
                        if isinstance(d, dict) and "pip" in d]
    if len(pip_dependencies) != 1:
        failures.append("environment.yml 应集中声明一组 pip 依赖")
    declared = [Requirement(line) for group in pip_dependencies for line in group]
    declared_names = {r.name.lower().replace("_", "-") for r in declared}
    constraints = list(declared)
    for file in files:
        if file.name.startswith("requirements") and file.suffix == ".txt":
            for requirement in requirements(file):
                constraints.append(requirement)
                if requirement.name.lower().replace("_", "-") not in declared_names:
                    failures.append(f"environment.yml 未覆盖课程依赖：{requirement.name}")
    package_count = 0
    for requirement in sorted(set(constraints), key=str):
        if requirement.marker and not requirement.marker.evaluate():
            continue
        package_count += 1
        try:
            version = importlib.metadata.version(requirement.name)
        except importlib.metadata.PackageNotFoundError:
            failures.append(f"缺少依赖：{requirement}")
            continue
        if version not in requirement.specifier:
            failures.append(f"依赖版本不符：{requirement}，实际 {version}")

    python_count = notebook_count = link_count = 0
    for path in files:
        relative = path.relative_to(ROOT)
        if path.suffix == ".py":
            python_count += 1
            try:
                ast.parse(path.read_text(), filename=str(relative))
            except SyntaxError as error:
                failures.append(f"语法错误：{relative}: {error}")
        elif path.suffix == ".ipynb":
            notebook_count += 1
            try:
                notebook = nbformat.read(path, as_version=4)
                nbformat.validate(notebook)
                kernel = notebook.metadata.get("kernelspec", {})
                if kernel.get("name") != "newbie" or kernel.get("display_name") != "Python (newbie)":
                    failures.append(f"Notebook 内核未统一：{relative}")
                for index, cell in enumerate(notebook.cells, 1):
                    if cell.cell_type != "code":
                        continue
                    compile(cell.source, f"{relative}:cell{index}", "exec")
                    if any(o.output_type == "error" for o in cell.get("outputs", [])):
                        failures.append(f"Notebook 保留错误输出：{relative}:cell{index}")
            except Exception as error:
                failures.append(f"Notebook 检查失败：{relative}: {error}")
        elif path.suffix == ".md":
            text = path.read_text()
            for match in re.finditer(r"\]\(([^)]+)\)", text):
                target = match.group(1).strip().strip("<>")
                parts = urlsplit(target)
                if parts.scheme or parts.netloc or not parts.path:
                    continue
                link_count += 1
                if not (path.parent / unquote(parts.path)).exists():
                    failures.append(f"文档链接不存在：{relative} → {target}")
            if re.search(r"(?:python3?|py -3) -m venv|source \.venv/|\.venv[/\\]bin[/\\]python", text):
                failures.append(f"文档仍包含旧 venv 运行命令：{relative}")

    dependency_check = subprocess.run(
        [sys.executable, "-m", "pip", "check"], capture_output=True, text=True,
    )
    if dependency_check.returncode:
        failures.append(dependency_check.stdout.strip() or dependency_check.stderr.strip())
    if failures:
        print("FAIL：")
        for failure in failures:
            print("-", failure)
        raise SystemExit(1)
    print(f"PASS：newbie 环境；{package_count} 条依赖约束；"
          f"{python_count} 个 Python 文件；{notebook_count} 个 Notebook；"
          f"{link_count} 个本地文档链接；pip check。")
    print("课堂数值与端到端训练请继续运行各课的 check_experiments.py。")


if __name__ == "__main__":
    main()
