"""opsis-props/2 bible validation and legacy normalization."""

from __future__ import annotations

import pytest

from opsis.schema import SchemaError, load_props_bible_doc, validate_props_bible


def _valid() -> dict:
    return {
        "schema": "opsis-props/2",
        "props": {
            "fixed-blade-knife": {
                "name": "fixed-blade knife",
                "tier": "hero",
                "canonical_refs": [
                    {"path": "props/references/knife-side.png", "angle": "side"},
                    "props/references/knife-worn.png",
                ],
                "states": {
                    "held": {"prompt": "held knife", "grip": "holds the handle", "ref_key": "side"},
                    "worn": {"prompt": "worn knife", "ref_key": "props/references/knife-worn.png"},
                },
                "scale_anchor": {"ref": "adult_hand_width", "ratio": 2.5},
                "detect_labels": ["knife", "fixed-blade knife"],
            }
        },
    }


def test_valid_v2_doc_and_bare_string_refs() -> None:
    doc = validate_props_bible(_valid())
    refs = doc["props"]["fixed-blade-knife"]["canonical_refs"]
    assert refs[0]["angle"] == "side"
    assert refs[1] == {"path": "props/references/knife-worn.png"}


@pytest.mark.parametrize(
    "mutate, needle",
    [
        (lambda d: d["props"]["fixed-blade-knife"].__setitem__("tier", "lead"), "tier"),
        (lambda d: d["props"]["fixed-blade-knife"].__setitem__("canonical_refs", []), "canonical_refs"),
        (lambda d: d["props"].__setitem__("Bad_ID", d["props"].pop("fixed-blade-knife")), "prop id"),
        (lambda d: d["props"]["fixed-blade-knife"]["states"]["held"].__setitem__("ref_key", "missing"), "ref_key"),
        (lambda d: d["props"]["fixed-blade-knife"]["scale_anchor"].__setitem__("ratio", 0), "ratio"),
        (lambda d: d["props"]["fixed-blade-knife"]["scale_anchor"].__setitem__("ref", "hand"), "scale_anchor.ref"),
    ],
)
def test_invalid_v2_fields_raise(mutate, needle: str) -> None:
    doc = _valid()
    mutate(doc)
    with pytest.raises(SchemaError) as exc:
        validate_props_bible(doc)
    assert needle in str(exc.value)


def test_legacy_doc_normalizes_with_warning() -> None:
    doc, warnings = load_props_bible_doc({
        "props": {
            "lantern": {
                "name": "lantern",
                "prompt": "a lantern on the table",
                "grip": "holds the lantern by the handle",
                "negative_prompt": "extra lantern",
                "reference_image": "props/references/lantern.png",
            }
        }
    })
    assert warnings == ["props bible uses the legacy format; convert it to opsis-props/2"]
    prop = doc["props"]["lantern"]
    assert prop["tier"] == "supporting"
    assert prop["canonical_refs"] == [{"path": "props/references/lantern.png"}]
    assert prop["states"]["default"]["prompt"] == "a lantern on the table"
    assert prop["states"]["default"]["grip"] == "holds the lantern by the handle"


def test_non_object_raises() -> None:
    with pytest.raises(SchemaError):
        load_props_bible_doc(["not", "an", "object"])
