"""PROV-JSON / PROV-N provenance sidecar emitter.

Supports:
- PROV-JSON serialisation (W3C PROV-JSON)
- PROV-N text serialisation
- Input entity tracking (PDF → engine → pred_boxes)
- Chain support (link multiple activities)
"""
from __future__ import annotations

import datetime
import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional


def sha256_file(path: str) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _agent_info() -> dict:
    return {
        "prov:type": "prov:SoftwareAgent",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "bbox_guard_version": _get_version(),
    }


def _get_version() -> str:
    try:
        from bbox_guard import __version__
        return __version__
    except Exception:
        return "unknown"


def emit_prov(
    entity_path: str,
    activity: Dict[str, Any],
    out_path: str,
    *,
    input_entities: Optional[List[str]] = None,
    chain_from: Optional[str] = None,
    fmt: Literal["json", "provn"] = "json",
) -> None:
    """Emit a provenance sidecar file.

    Parameters
    ----------
    entity_path : str
        Path to the output entity (e.g., pred_boxes.json).
    activity : dict
        Activity metadata (name, engine, params, etc.).
    out_path : str
        Where to write the provenance file.
    input_entities : list[str], optional
        Paths to input entities (e.g., source PDF, config files).
    chain_from : str, optional
        Path to a previous provenance file to chain from.
    fmt : str
        Output format: "json" (PROV-JSON) or "provn" (PROV-N text).
    """
    now = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    ent_id = f"entity:{Path(entity_path).name}"
    act_name = activity.get("name", "run")
    act_id = f"activity:{act_name}"
    agent_id = "agent:bbox-guard"

    # Build PROV document
    entities: Dict[str, dict] = {}
    activities: Dict[str, dict] = {}
    agents: Dict[str, dict] = {}
    relations_wgb: Dict[str, dict] = {}
    relations_waw: Dict[str, dict] = {}
    relations_used: Dict[str, dict] = {}
    relations_wdf: Dict[str, dict] = {}

    # Output entity
    entities[ent_id] = {
        "prov:label": str(entity_path),
        "sha256": sha256_file(entity_path) if Path(entity_path).exists() else None,
        "generated_at": now,
    }

    # Input entities
    for inp in (input_entities or []):
        inp_id = f"entity:{Path(inp).name}"
        entities[inp_id] = {
            "prov:label": str(inp),
            "sha256": sha256_file(inp) if Path(inp).exists() else None,
        }
        relations_used[f"used:{act_id}:{inp_id}"] = {
            "prov:activity": act_id,
            "prov:entity": inp_id,
        }
        # Output was derived from input
        relations_wdf[f"wDF:{ent_id}:{inp_id}"] = {
            "prov:generatedEntity": ent_id,
            "prov:usedEntity": inp_id,
        }

    # Activity
    activities[act_id] = {
        "prov:startTime": now,
        "prov:endTime": now,
        **{k: v for k, v in activity.items()},
    }

    # Agent
    agents[agent_id] = _agent_info()

    # Relations
    relations_wgb[f"wGB:{ent_id}:{act_id}"] = {
        "prov:entity": ent_id,
        "prov:activity": act_id,
    }
    relations_waw[f"wAW:{act_id}:{agent_id}"] = {
        "prov:activity": act_id,
        "prov:agent": agent_id,
    }

    # Chain from previous provenance
    if chain_from and Path(chain_from).exists():
        try:
            prev = json.loads(Path(chain_from).read_text(encoding="utf-8"))
            prev_ent_id = f"entity:chain:{Path(chain_from).name}"
            entities[prev_ent_id] = {
                "prov:label": f"Previous provenance: {chain_from}",
                "sha256": sha256_file(chain_from),
            }
            relations_wdf[f"wDF:{ent_id}:{prev_ent_id}"] = {
                "prov:generatedEntity": ent_id,
                "prov:usedEntity": prev_ent_id,
            }
        except Exception:
            pass

    prov_doc = {
        "prefix": {
            "prov": "http://www.w3.org/ns/prov#",
            "bbox_guard": "https://github.com/bbox-guard/ns#",
        },
        "entity": entities,
        "activity": activities,
        "agent": agents,
        "wasGeneratedBy": relations_wgb,
        "wasAssociatedWith": relations_waw,
        "used": relations_used,
        "wasDerivedFrom": relations_wdf,
    }

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    if fmt == "provn":
        Path(out_path).write_text(_to_provn(prov_doc), encoding="utf-8")
    else:
        Path(out_path).write_text(json.dumps(prov_doc, indent=2), encoding="utf-8")


def _to_provn(doc: dict) -> str:
    """Convert PROV-JSON dict to PROV-N text notation."""
    lines: List[str] = ["document"]

    for prefix, uri in doc.get("prefix", {}).items():
        lines.append(f"  prefix {prefix} <{uri}>")
    lines.append("")

    for eid, attrs in doc.get("entity", {}).items():
        attr_str = ", ".join(f'{k}="{v}"' for k, v in attrs.items() if v is not None)
        lines.append(f"  entity({eid}, [{attr_str}])")

    for aid, attrs in doc.get("activity", {}).items():
        start = attrs.get("prov:startTime", "-")
        end = attrs.get("prov:endTime", "-")
        extra = {k: v for k, v in attrs.items() if not k.startswith("prov:")}
        attr_str = ", ".join(f'{k}="{v}"' for k, v in extra.items())
        lines.append(f"  activity({aid}, {start}, {end}, [{attr_str}])")

    for agid, attrs in doc.get("agent", {}).items():
        attr_str = ", ".join(f'{k}="{v}"' for k, v in attrs.items() if v is not None)
        lines.append(f"  agent({agid}, [{attr_str}])")

    lines.append("")

    for rid, rel in doc.get("wasGeneratedBy", {}).items():
        lines.append(f"  wasGeneratedBy({rel['prov:entity']}, {rel['prov:activity']})")

    for rid, rel in doc.get("wasAssociatedWith", {}).items():
        lines.append(f"  wasAssociatedWith({rel['prov:activity']}, {rel['prov:agent']})")

    for rid, rel in doc.get("used", {}).items():
        lines.append(f"  used({rel['prov:activity']}, {rel['prov:entity']})")

    for rid, rel in doc.get("wasDerivedFrom", {}).items():
        lines.append(f"  wasDerivedFrom({rel['prov:generatedEntity']}, {rel['prov:usedEntity']})")

    lines.append("endDocument")
    return "\n".join(lines) + "\n"
