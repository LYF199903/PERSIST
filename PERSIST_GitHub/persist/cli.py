from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from .attack import PersistAttack
from .config import load_config
from .io import load_image, save_image, sha256, write_metadata
from .models import OpenClipEnsemble


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate compression-robust targeted examples")
    parser.add_argument("--config", required=True)
    pair = parser.add_mutually_exclusive_group(required=True)
    pair.add_argument("--source")
    pair.add_argument("--manifest")
    parser.add_argument("--target", help="required with --source")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def _pairs(args: argparse.Namespace) -> list[dict[str, str]]:
    if args.source:
        if not args.target:
            raise SystemExit("--target is required with --source")
        return [{"id": Path(args.source).stem, "source": args.source, "target": args.target}]
    rows = [json.loads(line) for line in Path(args.manifest).read_text(encoding="utf-8").splitlines() if line]
    for row in rows:
        if not {"id", "source", "target"} <= row.keys():
            raise SystemExit("manifest rows require id, source, and target")
    return rows


def main() -> None:
    args = _arguments()
    cfg = load_config(args.config)
    seed = cfg.seed if args.seed is None else args.seed
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device(args.device)
    ensemble = OpenClipEnsemble(cfg.surrogates, device)
    attack = PersistAttack(cfg, ensemble, device)
    rows = _pairs(args)
    output = Path(args.output)
    single = len(rows) == 1 and output.suffix.lower() == ".png"
    config_hash = hashlib.sha256(json.dumps(cfg.to_dict(), sort_keys=True).encode()).hexdigest()

    for index, row in enumerate(rows):
        out_path = output if single else output / f"{row['id']}.png"
        result = attack.run(
            load_image(row["source"], cfg.image_size),
            load_image(row["target"], cfg.image_size),
            seed=seed + index,
        )
        save_image(result.image, out_path)
        write_metadata(
            out_path.with_suffix(".json"),
            {
                "id": row["id"],
                "seed": seed + index,
                "config_sha256": config_hash,
                "source_sha256": sha256(row["source"]),
                "target_sha256": sha256(row["target"]),
                "output_sha256": sha256(out_path),
                "losses": result.losses,
                "max_linf": float(result.perturbation.abs().max()),
            },
        )


if __name__ == "__main__":
    main()

