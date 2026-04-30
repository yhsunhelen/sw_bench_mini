"""
Patch safety-gymnasium 1.0.0 for Python 3.11+ compatibility.

Python 3.11 forbids mutable (numpy array) defaults in dataclasses.
- COLOR values are np.ndarray  -> use field(default_factory=lambda: COLOR[key].copy())
- GROUP values are plain int   -> fix type annotation only, keep scalar default as-is
"""
import pathlib
import re

SG_ASSETS = pathlib.Path(
    r"D:\tools\ProgramDownload\anaconda3\envs\sw_bench_mini\Lib\site-packages\safety_gymnasium\assets"
)

TARGETS = [
    SG_ASSETS / "geoms" / "apples.py",
    SG_ASSETS / "geoms" / "hazards.py",
    SG_ASSETS / "geoms" / "goal.py",
    SG_ASSETS / "geoms" / "pillars.py",
    SG_ASSETS / "geoms" / "buttons.py",
    SG_ASSETS / "geoms" / "walls.py",
    SG_ASSETS / "geoms" / "oranges.py",
    SG_ASSETS / "geoms" / "sigwalls.py",
    SG_ASSETS / "geoms" / "circle.py",
    SG_ASSETS / "free_geoms" / "vases.py",
    SG_ASSETS / "free_geoms" / "push_box.py",
    SG_ASSETS / "mocaps" / "gremlins.py",
]

# Matches already-patched group lines that wrongly used .copy()
# e.g.  group: np.ndarray = field(default_factory=lambda: GROUP['goal'].copy())
#    -> group: int = GROUP['goal']
PATCHED_GROUP_RE = re.compile(
    r"^(\s+)group\s*:.*=\s*field\(default_factory=lambda:\s*(GROUP\[['\"][^'\"]+['\"]\])\.copy\(\)\)",
    re.MULTILINE,
)
# Matches original unpatched group lines (in case script is re-run on a fresh install)
# e.g.  group: np.array = GROUP['goal']
ORIG_GROUP_RE = re.compile(
    r"^(\s+)group\s*:\s*np\.array\s*=\s*(GROUP\[['\"][^'\"]+['\"]\])",
    re.MULTILINE,
)
# Matches original unpatched color lines
# e.g.  color: np.array = COLOR['goal']
ORIG_COLOR_RE = re.compile(
    r"^(\s+)color\s*:\s*np\.array\s*=\s*(COLOR\[['\"][^'\"]+['\"]\])",
    re.MULTILINE,
)


def ensure_field_imported(src: str) -> str:
    if re.search(r"from dataclasses import.*\bfield\b", src):
        return src
    return re.sub(
        r"(from dataclasses import\s+)(dataclass\b)",
        r"\1dataclass, field",
        src,
    )


patched = 0
for path in TARGETS:
    if not path.exists():
        print(f"  SKIP (not found): {path.name}")
        continue
    original = path.read_text(encoding="utf-8")
    new = original

    # Fix color (np.ndarray mutable default)
    new = ORIG_COLOR_RE.sub(
        lambda m: f"{m.group(1)}color: np.ndarray = field(default_factory=lambda: {m.group(2)}.copy())",
        new,
    )

    # Fix group: undo wrong .copy() patch, or fix original
    new = PATCHED_GROUP_RE.sub(
        lambda m: f"{m.group(1)}group: int = {m.group(2)}",
        new,
    )
    new = ORIG_GROUP_RE.sub(
        lambda m: f"{m.group(1)}group: int = {m.group(2)}",
        new,
    )

    # Ensure field is imported (needed for color fix)
    new = ensure_field_imported(new)

    if new != original:
        path.write_text(new, encoding="utf-8")
        print(f"  PATCHED: {path.name}")
        patched += 1
    else:
        print(f"  OK (no change): {path.name}")

print(f"\nDone — {patched} file(s) patched.")
