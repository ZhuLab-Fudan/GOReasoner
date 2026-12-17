#!/usr/bin/env python3
"""Convert candidate protein-GO annotations from TSV format to GOReasoner JSON.

Input TSV format:
    protein_id<TAB>goid[<TAB>pmid1,pmid2[<TAB>literature_text]]

Optionally merges pre-extracted literature descriptions from a JSON file
mapping ``{protein_id: description_text}`` via ``--desc_json``.
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Dict, List, Optional


class TestDataGenerator:
    """Convert TSV protein-GO candidates into GOReasoner JSON format."""

    def parse_tsv_file(self, input_file: str) -> Dict[str, Dict]:
        protein_data = defaultdict(
            lambda: {
                "goids": set(),
                "pmids": set(),
                "desc": "",
            }
        )

        line_count = 0
        with open(input_file, "r", encoding="utf-8") as f:
            for line_num, raw_line in enumerate(f, 1):
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue

                parts = line.split("\t")
                if len(parts) < 2:
                    print(f"Warning: line {line_num} has <2 columns, skipping.", file=sys.stderr)
                    continue

                protein_id = parts[0].strip()
                goid = parts[1].strip()
                if not goid.startswith("GO:"):
                    print(f"Warning: line {line_num} invalid GO ID {goid}, skipping.", file=sys.stderr)
                    continue

                protein_data[protein_id]["goids"].add(goid)

                if len(parts) >= 3 and parts[2].strip():
                    pmids = [
                        p.strip()
                        for p in parts[2].replace(",", " ").split()
                        if p.strip()
                    ]
                    protein_data[protein_id]["pmids"].update(pmids)

                if len(parts) >= 4 and parts[3].strip() and not protein_data[protein_id]["desc"]:
                    protein_data[protein_id]["desc"] = parts[3].strip()

                line_count += 1

        print(f"Parsed {line_count} candidate rows across {len(protein_data)} unique proteins.")
        return protein_data

    def convert_to_json_format(
        self,
        protein_data: Dict[str, Dict],
        default_label: bool = False,
        desc_map: Optional[Dict[str, str]] = None,
    ) -> List[Dict]:
        desc_map = desc_map or {}
        output_data: List[Dict] = []

        for protein_id in sorted(protein_data.keys()):
            data = protein_data[protein_id]
            go_list = [
                {"goid": goid, "label": default_label}
                for goid in sorted(data["goids"])
            ]
            entry: Dict = {
                "proid": protein_id,
                "go": go_list,
                "desc": desc_map.get(protein_id, data["desc"]),
            }
            if data["pmids"]:
                entry["pmids"] = sorted(data["pmids"])
            output_data.append(entry)

        return output_data

    def generate_test_data(
        self,
        input_file: str,
        output_file: str,
        default_label: bool = False,
        desc_json: Optional[str] = None,
        pretty_print: bool = True,
    ) -> None:
        protein_data = self.parse_tsv_file(input_file)
        if not protein_data:
            print("Error: no valid rows found in input TSV.", file=sys.stderr)
            sys.exit(1)

        desc_map: Dict[str, str] = {}
        if desc_json:
            with open(desc_json, "r", encoding="utf-8") as f:
                desc_map = json.load(f)

        output_data = self.convert_to_json_format(
            protein_data=protein_data,
            default_label=default_label,
            desc_map=desc_map,
        )

        out_dir = os.path.dirname(os.path.abspath(output_file))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        with open(output_file, "w", encoding="utf-8") as f:
            if pretty_print:
                json.dump(output_data, f, indent=2, ensure_ascii=False)
            else:
                json.dump(output_data, f, ensure_ascii=False)

        total_go = sum(len(p["go"]) for p in output_data)
        with_desc = sum(1 for p in output_data if len(p.get("desc", "")) >= 10)
        print(
            f"Wrote {len(output_data)} proteins ({total_go} candidate GO pairs, "
            f"{with_desc} with literature text) -> {output_file}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert candidate protein-GO TSV into GOReasoner JSON format",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", "-i", type=str, required=True, help="Input TSV file")
    parser.add_argument("--output", "-o", type=str, required=True, help="Output JSON file")
    parser.add_argument(
        "--desc_json",
        type=str,
        default=None,
        help="Optional JSON mapping protein_id -> literature text",
    )
    parser.add_argument(
        "--label",
        type=lambda x: x.lower() == "true",
        default=False,
        help="Default boolean label for candidate GO terms",
    )
    parser.add_argument("--no-pretty", action="store_true", help="Write compact JSON")

    args = parser.parse_args()
    if not os.path.exists(args.input):
        print(f"Error: input file not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    generator = TestDataGenerator()
    generator.generate_test_data(
        input_file=args.input,
        output_file=args.output,
        default_label=args.label,
        desc_json=args.desc_json,
        pretty_print=not args.no_pretty,
    )


if __name__ == "__main__":
    main()
