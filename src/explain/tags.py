"""Tag evidence facts by origin, and readable names for entities.

curated         the fact (h, r, t) is a kept row of the CropDP-KG source (data/processed/provenance.csv),
                with the source file and line recorded
ontology-based  not stated in the source, but implied by a schema rule: its reversed orientation
                (t, r, h) is a curated fact (inverse-relation rule used by the message-passing graph)
inferred        neither: the fact was produced by a model (e.g. a predicted link), not by the KG
"""
import csv
from pathlib import Path
from typing import Dict, Tuple


class FactTagger:
    def __init__(self, data_dir):
        data_dir = Path(data_dir)
        with open(data_dir / "entities.csv", encoding="utf-8-sig", newline="") as f:
            ents = list(csv.DictReader(f))
        with open(data_dir / "relations.csv", encoding="utf-8-sig", newline="") as f:
            rels = list(csv.DictReader(f))
        self.name = {int(e["id"]): e["name"] for e in ents}
        self.etype = {int(e["id"]): e["types"] for e in ents}
        self.rel = {int(r["id"]): r["name"] for r in rels}
        e2i = {e["name"]: int(e["id"]) for e in ents}
        r2i = {r["name"]: int(r["id"]) for r in rels}
        self.source: Dict[Tuple[int, int, int], str] = {}
        self.english: Dict[int, str] = {}
        with open(data_dir / "provenance.csv", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                h, r, t = row["norm_h"], row["norm_r"], row["norm_t"]
                if r == "EnglishName" and h in e2i and row["norm_t"]:
                    self.english.setdefault(e2i[h], row["norm_t"].split(",")[0].strip())
                if row["status"] != "kept" or h not in e2i or t not in e2i or r not in r2i:
                    continue
                self.source[(e2i[h], r2i[r], e2i[t])] = f"{row['file']}:{row['line']}"

    def tag(self, h: int, r: int, t: int) -> Tuple[str, str]:
        key = (int(h), int(r), int(t))
        if key in self.source:
            return "curated", self.source[key]
        if (key[2], key[1], key[0]) in self.source:
            return "ontology-based", "inverse of " + self.source[(key[2], key[1], key[0])]
        return "inferred", "model"

    def label(self, e: int) -> str:
        n = self.name.get(int(e), str(e))
        en = self.english.get(int(e))
        return f"{n} ({en})" if en else n

    def fact_text(self, h: int, r: int, t: int) -> str:
        return f"{self.label(h)} -> {self.rel.get(int(r), r)} -> {self.label(t)}"
