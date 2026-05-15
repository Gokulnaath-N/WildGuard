
"""
Reads the data.yaml inside every zip in data/roboflow_exports/
and shows class names + image counts.
We MUST verify class names before merging.
"""
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import yaml
from rich.console import Console
from rich.table import Table

console = Console()
EXPORTS_DIR = Path("data/roboflow_exports")

console.rule("[bold green]Inspecting all Roboflow zips")

table = Table(
    "Zip File", "Classes Found", "nc",
    "train imgs", "val imgs", "test imgs", "Action Needed"
)

# Our required mapping
REQUIRED = {
    "elephant": 0,
    "deer":     1,
    "tiger":    2,
}

zip_reports = []

for zip_path in sorted(EXPORTS_DIR.glob("*.zip")):
    try:
        with zipfile.ZipFile(zip_path, "r") as z:
            namelist = z.namelist()

            # Find data.yaml inside zip
            yaml_files = [f for f in namelist if f.endswith("data.yaml")]
            if not yaml_files:
                yaml_files = [f for f in namelist if f.endswith(".yaml")]

            if not yaml_files:
                table.add_row(zip_path.name, "❌ NO YAML", "-", "-", "-", "-", "CHECK MANUALLY")
                continue

            with z.open(yaml_files[0]) as yf:
                cfg = yaml.safe_load(yf)

            names = cfg.get("names", [])
            nc    = cfg.get("nc", len(names))

            # Count images per split
            def count_imgs(split):
                return sum(
                    1 for f in namelist
                    if f"/{split}/" in f and
                    f.lower().endswith((".jpg", ".jpeg", ".png"))
                )

            n_train = count_imgs("train")
            n_val   = count_imgs("valid") or count_imgs("val")
            n_test  = count_imgs("test")

            # Check if remapping needed
            names_lower = [n.lower().strip() for n in names]
            needs_remap = False
            remap_info  = []

            for i, name in enumerate(names_lower):
                if name in REQUIRED:
                    if REQUIRED[name] != i:
                        needs_remap = True
                        remap_info.append(f"{name}:{i}→{REQUIRED[name]}")
                else:
                    needs_remap = True
                    remap_info.append(f"UNKNOWN:{name}")

            action = "✅ READY" if not needs_remap else f"⚠️ REMAP: {', '.join(remap_info)}"

            table.add_row(
                zip_path.name[:35],
                str(names),
                str(nc),
                str(n_train),
                str(n_val),
                str(n_test),
                action,
            )

            zip_reports.append({
                "path":        zip_path,
                "names":       names_lower,
                "nc":          nc,
                "needs_remap": needs_remap,
                "remap_info":  remap_info,
                "n_train":     n_train,
                "n_val":       n_val,
                "n_test":      n_test,
            })

    except Exception as e:
        table.add_row(zip_path.name, f"❌ ERROR: {e}", "-", "-", "-", "-", "-")

console.print(table)

# Summary
total_imgs = sum(r["n_train"] + r["n_val"] + r["n_test"] for r in zip_reports)
console.print(f"\n[bold]Total images across all zips: {total_imgs:,}[/bold]")
console.print(f"Zips needing remap: {sum(1 for r in zip_reports if r['needs_remap'])}")
console.print(f"\nNEXT: python scripts/11_merge_and_prepare.py")