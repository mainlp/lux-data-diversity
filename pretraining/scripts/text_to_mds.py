from streaming import MDSWriter
import os
import random
import argparse


parser = argparse.ArgumentParser()
parser.add_argument(
    "--input_path", type=str, required=True
)
parser.add_argument("--output_root", type=str, required=True)
parser.add_argument("--split_idx", type=int, default=1024)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--dry-run", action="store_true")
args = parser.parse_args()

random.seed(args.seed)

input_path = args.input_path
output_root = args.output_root
data_name = os.path.basename(input_path).split(".")[0]

output_root = os.path.join(output_root, data_name)
train_dir = os.path.join(output_root, "train")
val_dir = os.path.join(output_root, "val")

print(f"Writing to {train_dir} and {val_dir}...")
if args.dry_run:
    print("Dry run, not writing any files.")
    exit(0)

os.makedirs(train_dir, exist_ok=True)
os.makedirs(val_dir, exist_ok=True)

columns = {"text": "str"}

with open(input_path, "r", encoding="utf-8") as f:
    lines = [line.rstrip("\n") for line in f if line.strip()]

print(f"Total lines: {len(lines)}")
train_lines = lines[args.split_idx :]
val_lines = lines[: args.split_idx]

with MDSWriter(out=train_dir, columns=columns) as out:
    for line in train_lines:
        out.write({"text": line})

with MDSWriter(out=val_dir, columns=columns) as out:
    for line in val_lines:
        out.write({"text": line})
