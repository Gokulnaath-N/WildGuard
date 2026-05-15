import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from rich.console import Console
from rich.table import Table

console = Console()


# ── Change these two paths to your actual files ──────────────────────────────
TRAIN_CSV    = Path(r"C:/Users/USER/Animal_motion_zoo_project/Animal_Monitering_System/data/raw/Animal_Kingdom/action_recognition/annotation/train.csv")
METADATA_XLS = Path(r"C:/Users/USER/Animal_motion_zoo_project/Animal_Monitering_System/data/raw/Animal_Kingdom/action_recognition/annotation/AR_metadata.xlsx")
# 


# ── STEP 1: Read raw bytes to detect the actual format ───────────────────────
console.rule("[bold red]STEP 1 — Raw file inspection (first 10 lines)")

with open(TRAIN_CSV, "r", encoding="utf-8", errors="replace") as f:
    raw_lines = [f.readline() for _ in range(10)]

for i, line in enumerate(raw_lines):
    console.print(f"[dim]Line {i}:[/dim] {repr(line)}")

# ── STEP 2: Detect separator ─────────────────────────────────────────────────
console.rule("[bold red]STEP 2 — Separator detection")

first_data_line = raw_lines[0]
tab_count   = first_data_line.count('\t')
comma_count = first_data_line.count(',')
semi_count  = first_data_line.count(';')
pipe_count  = first_data_line.count('|')
space_count = first_data_line.count(' ')

console.print(f"Tabs    (\\t) count : {tab_count}")
console.print(f"Commas  (,)  count : {comma_count}")
console.print(f"Semicol (;)  count : {semi_count}")
console.print(f"Pipe    (|)  count : {pipe_count}")
console.print(f"Spaces       count : {space_count}")

# Pick the most likely separator
if tab_count >= 3:
    sep = '\t'
    sep_name = "TAB"
elif comma_count >= 3:
    sep = ','
    sep_name = "COMMA"
elif semi_count >= 3:
    sep = ';'
    sep_name = "SEMICOLON"
elif pipe_count >= 3:
    sep = '|'
    sep_name = "PIPE"
else:
    sep = None
    sep_name = "UNKNOWN — will use Python csv sniffer"

console.print(f"\n[bold green]Detected separator: {sep_name}[/bold green]")

# ── STEP 3: Try loading with detected separator ───────────────────────────────
console.rule("[bold red]STEP 3 — Load CSV with detected separator")

if sep is not None:
    try:
        df = pd.read_csv(TRAIN_CSV, sep=sep, engine="python")
        console.print(f"[green]SUCCESS[/green] — Shape: {df.shape}")
    except Exception as e:
        console.print(f"[red]Failed with sep={sep_name}: {e}[/red]")
        df = None
else:
    df = None

# Fallback: try all separators
if df is None:
    console.print("Trying all separators as fallback...")
    for try_sep in ['\t', ',', ';', '|', ' ']:
        try:
            df = pd.read_csv(TRAIN_CSV, sep=try_sep, engine="python", on_bad_lines="skip")
            if df.shape[1] >= 3:
                console.print(f"[green]Works with sep={repr(try_sep)} → {df.shape[1]} columns[/green]")
                break
        except Exception as e:
            console.print(f"  sep={repr(try_sep)} failed: {e}")

# ── STEP 4: Show columns and sample rows ─────────────────────────────────────
if df is not None:
    console.rule("[bold green]STEP 4 — Column names and dtypes")
    console.print(f"Columns ({df.shape[1]}): {df.columns.tolist()}")
    console.print(f"Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")

    col_table = Table("Column", "Dtype", "Sample 1", "Sample 2", "Sample 3")
    for col in df.columns:
        samples = df[col].dropna().astype(str).head(3).tolist()
        while len(samples) < 3:
            samples.append("(empty)")
        col_table.add_row(col, str(df[col].dtype), samples[0][:60], samples[1][:60], samples[2][:60])
    console.print(col_table)

    console.rule("[bold green]STEP 5 — First 5 full rows")
    pd.set_option("display.max_colwidth", 80)
    pd.set_option("display.width", 200)
    console.print(df.head(5).to_string())

    console.rule("[bold green]STEP 6 — Search for elephant/deer/tiger anywhere in data")
    df_str = df.astype(str)
    for animal in ["elephant", "deer", "tiger", "mammal"]:
        mask = df_str.apply(lambda col: col.str.contains(animal, case=False, na=False)).any(axis=1)
        found = mask.sum()
        console.print(f"  '{animal}' appears in [bold]{found}[/bold] rows")
        if found > 0:
            # Show which column contains it
            for col in df.columns:
                hits = df_str[col].str.contains(animal, case=False, na=False).sum()
                if hits > 0:
                    console.print(f"    → column '{col}': {hits} matches")

# ── STEP 7: AR_metadata.xlsx ─────────────────────────────────────────────────
console.rule("[bold blue]STEP 7 — AR_metadata.xlsx")
try:
    xl = pd.ExcelFile(METADATA_XLS)
    console.print(f"Sheets: {xl.sheet_names}")
    for sheet in xl.sheet_names:
        meta_df = pd.read_excel(METADATA_XLS, sheet_name=sheet)
        console.print(f"\n[bold]Sheet '{sheet}'[/bold] — {meta_df.shape}")
        console.print(f"Columns: {meta_df.columns.tolist()}")
        console.print(meta_df.head(15).to_string())
        # Check for species info
        meta_str = meta_df.astype(str)
        for animal in ["elephant", "deer", "tiger"]:
            mask = meta_str.apply(lambda col: col.str.contains(animal, case=False, na=False)).any(axis=1)
            console.print(f"  '{animal}' in {mask.sum()} rows of this sheet")
except Exception as e:
    console.print(f"[red]Failed to read metadata: {e}[/red]")

console.rule("[bold green]DONE — paste this full output and we proceed")