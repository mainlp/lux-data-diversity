import json
import os


def data_path(rel_path: str) -> str:
    """Resolve a task data path relative to $FT_DATA_DIR."""
    root = os.environ.get("FT_DATA_DIR")
    if not root:
        raise RuntimeError(
            "FT_DATA_DIR is not set; point it to the fine-tuning data directory "
            "(see finetuning/README.md)"
        )
    return os.path.join(root, rel_path)


def _read_json_list(path):
    """
    Read a file that is either:
      - a JSON array:   [ {...}, {...}, ... ]
      - or JSONL:       one JSON object per line
    and return a list[dict].
    """
    records = []
    with open(path, "r", encoding="utf-8") as f:
        # Peek first non-whitespace char to guess the format
        first = f.read(1)
        while first.isspace():
            first = f.read(1)
            if not first:
                break
        f.seek(0)

        if first == "[":  # normal JSON array
            data = json.load(f)
            if isinstance(data, dict):
                # In case it's {"data": [...]}
                for v in data.values():
                    if isinstance(v, list) and v and isinstance(v[0], dict):
                        records = v
                        break
                if not records:
                    raise ValueError(
                        f"Don't know how to handle JSON structure in {path}"
                    )
            elif isinstance(data, list):
                records = data
            else:
                raise ValueError(f"Unexpected JSON structure in {path}: {type(data)}")
        else:
            # Assume JSON lines
            for line in f:
                line = line.strip()
                if not line:
                    continue
                records.append(json.loads(line))

    if not records:
        raise ValueError(f"No records found in {path}")

    return records
