"""Validate the repository's Python notebooks without executing any cell."""
import ast
import json
from pathlib import Path


def check(path):
    book = json.loads(path.read_bytes())
    assert book["nbformat"] == 4 and isinstance(book["nbformat_minor"], int)
    assert book["metadata"]["language_info"]["name"] == "python"
    assert book["metadata"]["kernelspec"]["name"]
    assert isinstance(book["cells"], list) and book["cells"]
    for index, cell in enumerate(book["cells"], 1):
        kind = cell["cell_type"]
        assert kind in {"markdown", "raw", "code"} and isinstance(cell["metadata"], dict)
        source = cell["source"]
        assert isinstance(source, str) or (
            isinstance(source, list) and all(isinstance(line, str) for line in source)
        )
        if kind == "code":
            assert isinstance(cell["outputs"], list)
            assert cell["execution_count"] is None or isinstance(cell["execution_count"], int)
            ast.parse("".join(source), filename=f"{path}:cell {index}")


if __name__ == "__main__":
    paths = sorted(Path("notebooks").glob("*.ipynb"))
    assert paths, "No notebooks found"
    for path in paths:
        check(path)
    print(f"Validated {len(paths)} notebooks.")
