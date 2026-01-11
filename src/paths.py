from pathlib import Path


def find_project_root(marker=("data", "raw")) -> Path:
    cwd = Path.cwd()
    for p in (cwd, *cwd.parents):
        if (p / marker[0] / marker[1]).is_dir():
            return p
    raise FileNotFoundError(f"Cannot find '{marker[0]}/{marker[1]}' from {cwd}")


def get_paths() -> dict[str, Path]:
    root = find_project_root()

    raw = root / "data" / "raw"
    results = root / "results"
    plots = results / "plots"
    tables = results / "tables"

    plots.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    return {
        "root": root,
        "raw": raw,
        "results": results,
        "plots": plots,
        "tables": tables,
    }