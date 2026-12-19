"""Copy release adapters into a separate, user-provided EmT classification checkout."""
import argparse
from pathlib import Path
import shutil

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("classification_dir",type=Path)
    ap.add_argument("--apply",action="store_true",help="Actually copy after backing up replaced files")
    a=ap.parse_args()
    root=a.classification_dir.resolve()
    src=Path(__file__).resolve().parent/"overlay"
    if not all((root/p).is_file() for p in ("model/EmT.py","base/cross_validation.py","datasets/FACED.py")):
        raise SystemExit("Not an EmT classification directory; check the path.")
    backup=root/".evodg_overlay_backup"
    if a.apply and backup.exists():
        raise SystemExit(f"Backup directory already exists: {backup}; use a clean checkout.")
    for f in sorted(src.rglob("*.py")):
        rel=f.relative_to(src)
        dest=root/rel
        print(("REPLACE" if dest.exists() else "ADD"),rel)
        if a.apply:
            if dest.exists():
                b=backup/rel;b.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(dest,b)
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(f,dest)
    print("Applied. Keep the backup." if a.apply else "Dry run; use --apply to copy.")
if __name__=="__main__":main()
