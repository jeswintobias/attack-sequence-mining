"""Write ATT&CK mitigation and detection reference tables for AttackCast.

Run from the repository root with a downloaded copy of MITRE's STIX bundle:
  python src/core/build_mitigation_reference.py <path/to/enterprise-attack.json>

Provenance
----------
Source: MITRE's official ATT&CK STIX 2.1 bundle,
`https://github.com/mitre-attack/attack-stix-data`, file
`enterprise-attack/enterprise-attack.json` (Enterprise ATT&CK v20.0, read on
2026-11-05). The bundle itself is ~55 MB and is not checked in; the two tables
it produces are, so the application and its tests need no network access.

What is extracted
-----------------
* `attack_mitigations.csv` -- one row per (technique, mitigation) from the
  bundle's `mitigates` relationships. `guidance` is MITRE's text on that
  relationship, which is specific to the technique ("Prevent user installation
  of unrequired command and scripting interpreters"), not the mitigation's
  generic definition.
* `attack_detections.csv` -- one row per (technique, detection strategy) from
  `detects` relationships, with the data components and log sources its
  analytics read.

Techniques are keyed by parent id, matching DEC-01. `relation` says where a
row comes from:
* `own` -- MITRE attaches it to the technique itself;
* `sub-technique` -- MITRE attaches it only to sub-techniques, so it is rolled
  up to the parent and `via` names the sub-technique;
* `replacement` -- the technique was revoked in this ATT&CK version (T1562
  Impair Defenses became T1685 in v20), so it inherits its replacement's rows
  and `via` names the replacement.
Deprecated objects are skipped.

This is reference data from an external authority, not a measurement: it says
what MITRE recommends, not what was shown to work in any incident here.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for p in [str(ROOT), str(ROOT / "src"), str(ROOT / "src" / "core")]:
    if p not in sys.path:
        sys.path.insert(0, p)

import config

REFERENCE_DIR = config.BASE_DIR / "data" / "reference"
MITIGATIONS_PATH = REFERENCE_DIR / "attack_mitigations.csv"
DETECTIONS_PATH = REFERENCE_DIR / "attack_detections.csv"
META_PATH = REFERENCE_DIR / "attack_response_meta.json"

_CITATION = re.compile(r"\s*\(Citation:[^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")


def clean(text: str | None) -> str:
    """Strip ATT&CK citation markers and markdown links, collapse whitespace."""
    text = _CITATION.sub("", text or "")
    text = _LINK.sub(r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def _attack_id(obj: dict) -> str | None:
    for ref in obj.get("external_references", []):
        if ref.get("source_name") == "mitre-attack":
            return ref.get("external_id")
    return None


def _live(obj: dict) -> bool:
    return not obj.get("revoked") and not obj.get("x_mitre_deprecated")


def extract(bundle_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    bundle = json.loads(Path(bundle_path).read_text())
    objects = {o["id"]: o for o in bundle["objects"]}
    version = next((o.get("x_mitre_version") for o in objects.values()
                    if o["type"] == "x-mitre-collection"), "unknown")

    # Live techniques, keyed by STIX id -> (parent id, own id).
    techniques = {}
    for obj in objects.values():
        if obj["type"] == "attack-pattern" and _live(obj):
            own = _attack_id(obj)
            if own and own.startswith("T"):
                techniques[obj["id"]] = (own.split(".")[0], own)

    # Revoked parent techniques -> the live parent that replaced them.
    replaced_by = {}
    for rel in objects.values():
        if rel["type"] == "relationship" and rel["relationship_type"] == "revoked-by":
            old, new = objects.get(rel["source_ref"]), techniques.get(rel["target_ref"])
            old_id = _attack_id(old) if old else None
            if old_id and "." not in old_id and new and old.get("revoked"):
                replaced_by[old_id] = new[0]

    mitigations = defaultdict(dict)   # parent -> mitigation id -> row
    detections = defaultdict(dict)    # parent -> strategy id -> row
    for rel in objects.values():
        if rel["type"] != "relationship" or not _live(rel):
            continue
        target = techniques.get(rel["target_ref"])
        source = objects.get(rel["source_ref"])
        if target is None or source is None or not _live(source):
            continue
        parent, own = target
        via = "" if own == parent else own

        if rel["relationship_type"] == "mitigates" and source["type"] == "course-of-action":
            mitigation_id = _attack_id(source)
            existing = mitigations[parent].get(mitigation_id)
            # Prefer the parent's own guidance over a rolled-up sub-technique's.
            if existing is None or (existing["via"] and not via):
                mitigations[parent][mitigation_id] = {
                    "technique": parent,
                    "mitigation_id": mitigation_id,
                    "mitigation": source["name"],
                    "guidance": clean(rel.get("description")),
                    "relation": "sub-technique" if via else "own",
                    "via": via,
                }

        elif (rel["relationship_type"] == "detects"
              and source["type"] == "x-mitre-detection-strategy"):
            strategy_id = _attack_id(source)
            components, log_sources = set(), set()
            for analytic_ref in source.get("x_mitre_analytic_refs", []):
                analytic = objects.get(analytic_ref)
                if analytic is None or not _live(analytic):
                    continue
                for log in analytic.get("x_mitre_log_source_references", []):
                    component = objects.get(log.get("x_mitre_data_component_ref"))
                    if component is not None:
                        components.add(component["name"])
                    label = " ".join(filter(None, [log.get("name"), log.get("channel")]))
                    if label:
                        log_sources.add(label)
            existing = detections[parent].get(strategy_id)
            if existing is None or (existing["via"] and not via):
                detections[parent][strategy_id] = {
                    "technique": parent,
                    "strategy_id": strategy_id,
                    "strategy": source["name"],
                    "data_components": "; ".join(sorted(components)),
                    "log_sources": "; ".join(sorted(log_sources)),
                    "relation": "sub-technique" if via else "own",
                    "via": via,
                }

    # Keep rolled-up rows only for parents with nothing of their own.
    def rows(table: dict) -> list[dict]:
        out = []
        for parent, entries in table.items():
            own = [row for row in entries.values() if row["relation"] != "sub-technique"]
            out.extend(own or list(entries.values()))
        return out

    # A revoked technique still appears in the sightings data under its old id,
    # so it inherits what MITRE now attaches to its replacement.
    for old_id, new_id in replaced_by.items():
        for table in (mitigations, detections):
            if not table.get(old_id) and table.get(new_id):
                table[old_id] = {
                    key: {**row, "technique": old_id, "relation": "replacement", "via": new_id}
                    for key, row in table[new_id].items()
                }

    mitigation_frame = pd.DataFrame(rows(mitigations)).sort_values(
        ["technique", "via", "mitigation_id"]).reset_index(drop=True)
    detection_frame = pd.DataFrame(rows(detections)).sort_values(
        ["technique", "via", "strategy_id"]).reset_index(drop=True)
    return mitigation_frame, detection_frame, str(version)


def load_meta(path: Path = META_PATH) -> dict:
    return json.loads(path.read_text()) if path.exists() else {"source": "unavailable"}


def load_mitigations(path: Path = MITIGATIONS_PATH) -> dict[str, list[dict]]:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {t: g.drop(columns="technique").to_dict("records")
            for t, g in frame.groupby("technique", sort=True)}


def load_detections(path: Path = DETECTIONS_PATH) -> dict[str, list[dict]]:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {t: g.drop(columns="technique").to_dict("records")
            for t, g in frame.groupby("technique", sort=True)}


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    mitigations, detections, version = extract(Path(sys.argv[1]))
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    mitigations.to_csv(MITIGATIONS_PATH, index=False)
    detections.to_csv(DETECTIONS_PATH, index=False)
    META_PATH.write_text(json.dumps({
        "source": f"MITRE ATT&CK Enterprise v{version}",
        "url": "https://github.com/mitre-attack/attack-stix-data",
        "read_on": "2026-11-05",
    }, indent=1) + "\n")
    print(f"Enterprise ATT&CK v{version}")
    print(f"Mitigations: {len(mitigations):,} rows over "
          f"{mitigations['technique'].nunique()} techniques -> {MITIGATIONS_PATH}")
    print(f"Detections:  {len(detections):,} rows over "
          f"{detections['technique'].nunique()} techniques -> {DETECTIONS_PATH}")

    vocabulary_path = config.BASE_DIR / "artifacts" / "vocabulary.json"
    if vocabulary_path.exists():
        vocabulary = json.loads(vocabulary_path.read_text())
        covered_m = set(mitigations["technique"]) & set(vocabulary)
        covered_d = set(detections["technique"]) & set(vocabulary)
        print(f"\nCoverage of the model's {len(vocabulary)}-technique vocabulary: "
              f"mitigations {len(covered_m)}, detections {len(covered_d)}")
        print(f"  no mitigation: {sorted(set(vocabulary) - covered_m)}")
        print(f"  no detection:  {sorted(set(vocabulary) - covered_d)}")


if __name__ == "__main__":
    main()
