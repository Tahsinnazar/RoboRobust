"""Run each pytest file in a fresh interpreter so MuJoCo memory does not accumulate."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
files = sorted((ROOT / "tests").rglob("test_*.py"))
results = []

for path in files:
    rel = path.relative_to(ROOT).as_posix()
    print(f"\n===== {rel} =====", flush=True)
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, pytest; "
                "sys.argv = ['pytest']; "
                f"raise SystemExit(pytest.main([{rel!r}]))"
            ),
        ],
        cwd=ROOT,
    )
    results.append((rel, completed.returncode))

print("\n===== SUMMARY =====")
failed = 0
for rel, code in results:
    status = "PASS" if code == 0 else f"FAIL({code})"
    if code != 0:
        failed += 1
    print(f"{status} {rel}")
print(f"{len(results) - failed}/{len(results)} files passed")
raise SystemExit(1 if failed else 0)
