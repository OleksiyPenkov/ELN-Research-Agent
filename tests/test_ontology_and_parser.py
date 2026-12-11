from __future__ import annotations

import json
from pathlib import Path

import pytest

from eln_agent_v2.llm import ScriptedLLM, UsageRow
from eln_agent_v2.ontology import (
    STAGE2_REQUIRED_FIELDS,
    ExtractedAttribute,
    OntologyValidationError,
    load_ontology,
    needs_stage2_extraction,
    parse_item_context,
    parse_item_context_with_usage,
    verify_verbatim_span,
)


def test_ontology_loads_both_profiles_and_separates_thickness_domains():
    ont = load_ontology()
    assert set(ont.profiles) == {"xray_multilayer", "hard_coatings_indentation"}
    assert ont.canonical_unit("multilayer_period") == "Å"
    assert ont.canonical_unit("layer_thickness") == "Å"
    assert ont.canonical_unit("interface_roughness") == "Å"
    assert ont.canonical_unit("coating_thickness") == "um"
    assert ont.canonical_unit("hardness") == "GPa"
    assert ont.canonical_unit("elastic_modulus") == "GPa"
    assert ont.canonical_unit("indentation_load") == "N"
    assert ont.canonical_unit("anneal_temperature") == "C"
    assert ont.canonical_unit("residual_stress") == "MPa"
    assert ont.canonical_unit("peak_reflectivity") == "%"

    assert ont.unit_domain("multilayer_period") == "xrr_angstrom"
    assert ont.unit_domain("layer_thickness") == "xrr_angstrom"
    assert ont.unit_domain("interface_roughness") == "xrr_angstrom"
    assert ont.unit_domain("coating_thickness") == "bulk_thickness_um"

    assert ont.profile_for("multilayer_period") == "xray_multilayer"
    assert ont.profile_for("coating_thickness") == "hard_coatings_indentation"
    assert ont.profile_for("hardness") == "hard_coatings_indentation"
    assert set(ont.profiles_for("substrate")) == {"xray_multilayer", "hard_coatings_indentation"}
    assert ont.profile_for("nonexistent_quantity") is None
    assert ont.unit_domain("nonexistent_quantity") is None

    assert ont.resolve_quantity("d-spacing") == "multilayer_period"
    assert ont.resolve_quantity("film thickness") == "coating_thickness"
    assert ont.resolve_quantity("coefficient of friction") == "cof"
    assert ont.resolve_quantity("unknown_metric") is None

    abs_tol, rel_tol = ont.comparability_tolerance("multilayer_period")
    assert abs_tol > 0 and rel_tol > 0


def test_xrr_angstrom_domain_maps_nm_one_to_one_while_coating_thickness_converts_metric():
    ont_legacy = load_ontology(site_profile="csmic_legacy_v1")
    assert ont_legacy.site_profile == "csmic_legacy_v1"
    assert ont_legacy.uses_legacy_xrr_nm_1to1() is True
    assert ont_legacy.default_substrate_for("multilayer_period") == "glass"

    for qty in ("multilayer_period", "layer_thickness", "interface_roughness"):
        val_nm, unit_nm = ont_legacy.normalize_value(qty, 42.5, "nm")
        assert val_nm == pytest.approx(42.5)
        assert unit_nm == "Å"

        val_a, unit_a = ont_legacy.normalize_value(qty, 42.5, "Å")
        assert val_a == pytest.approx(42.5)
        assert unit_a == "Å"

        val_ascii, unit_ascii = ont_legacy.normalize_value(qty, 42.5, "A")
        assert val_ascii == pytest.approx(42.5)
        assert unit_ascii == "Å"

    ont = load_ontology()
    assert ont.site_profile == "strict_si"
    assert ont.uses_legacy_xrr_nm_1to1() is False
    assert ont.default_substrate_for("multilayer_period") is None
    for qty in ("multilayer_period", "layer_thickness", "interface_roughness"):
        assert ont.normalize_value(qty, 6.85, "nm") == (pytest.approx(68.5), "Å")

    for unit_alias in ("um", "µm", "μm"):
        val, unit = ont.normalize_value("coating_thickness", 2.5, unit_alias)
        assert val == pytest.approx(2.5)
        assert unit == "um"

    assert ont.normalize_value("coating_thickness", 2500.0, "nm") == (pytest.approx(2.5), "um")
    assert ont.normalize_value("coating_thickness", 25000.0, "Å") == (pytest.approx(2.5), "um")
    assert ont.normalize_value("coating_thickness", 0.0025, "mm") == (pytest.approx(2.5), "um")


def test_symbol_disambiguation_pt_profilometry_and_invalid_site_profile():
    ont = load_ontology()
    notes = ont.symbol_disambiguation_notes("Optical profilometry step height Pt = 2.4 um, Ra = 12 nm, Sa = 15 nm.")
    assert len(notes) == 1
    assert notes[0]["symbol"] == "Pt"
    assert "ISO 4287" in notes[0]["standard"]
    assert "ISO 25178-2" in notes[0]["related_3d_areal_standard"]
    assert ont.symbol_disambiguation_notes("Deposited a 10 nm Pt/C multilayer mirror.") == []
    with pytest.raises(OntologyValidationError):
        load_ontology(site_profile="nonexistent_profile")


def test_ontology_unit_conversions_and_rejects_incompatible_units():
    ont = load_ontology()

    assert ont.normalize_value("hardness", 15000.0, "MPa") == (pytest.approx(15.0), "GPa")
    assert ont.normalize_value("elastic_modulus", 220000.0, "MPa") == (pytest.approx(220.0), "GPa")
    assert ont.normalize_value("indentation_load", 5.0, "mN") == (pytest.approx(0.005), "N")
    assert ont.normalize_value("indentation_load", 500.0, "µN") == (pytest.approx(0.0005), "N")
    assert ont.normalize_value("indentation_load", 500.0, "uN") == (pytest.approx(0.0005), "N")
    assert ont.normalize_value("indentation_load", 100.0, "gf") == (pytest.approx(0.980665), "N")
    assert ont.normalize_value("anneal_temperature", 600.0, "°C") == (pytest.approx(600.0), "C")
    assert ont.normalize_value("anneal_temperature", 873.15, "K") == (pytest.approx(600.0), "C")
    assert ont.normalize_value("residual_stress", -1.2, "GPa") == (pytest.approx(-1200.0), "MPa")
    assert ont.normalize_value("peak_reflectivity", 0.68, "fraction") == (pytest.approx(68.0), "%")
    assert ont.normalize_value("peak_reflectivity", 68.0, "%") == (pytest.approx(68.0), "%")
    assert ont.normalize_value("hardness", 18.5, None) == (pytest.approx(18.5), "GPa")

    with pytest.raises(ValueError):
        ont.normalize_value("hardness", 10.0, "um")
    with pytest.raises(ValueError):
        ont.normalize_value("multilayer_period", 10.0, "GPa")
    with pytest.raises(KeyError):
        ont.canonical_unit("does_not_exist")
    with pytest.raises(KeyError):
        ont.comparability_tolerance("does_not_exist")


@pytest.mark.parametrize(
    "mutator",
    [
        lambda data: data.pop("profiles"),
        lambda data: data["profiles"]["xray_multilayer"]["quantities"].append("missing_qty"),
        lambda data: data["quantities"]["hardness"]["unit_conversions"].update({"MPa": {"scale": 0.0, "offset": 0.0}}),
        lambda data: data["quantities"]["hardness"]["tolerance"].update({"abs": -1.0}),
        lambda data: data["quantities"]["hardness"]["synonyms"].append("period"),
        lambda data: data["quantities"]["hardness"]["unit_conversions"].pop("GPa"),
    ],
)
def test_ontology_validation_rejects_invalid_definitions(tmp_path: Path, mutator):
    default_json = Path(load_ontology().source_path)
    raw = json.loads(default_json.read_text(encoding="utf-8"))
    mutator(raw)
    bad_path = tmp_path / "bad_ontology.json"
    bad_path.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises((OntologyValidationError, ValueError)):
        load_ontology(bad_path)


def test_stage1_regex_parses_mit_indents_load_underlayer_and_sputter_mode():
    raw = {
        "id": 61,
        "title": "#9B TiNiZr",
        "description": (
            "From TiNiZr_9B#1.mit (26 indents, STD 0.135) on steel, "
            "600 C anneal, DC_B, 100 Å W underlayer, load 0.0005 N"
        ),
    }
    attrs, rejected = parse_item_context(raw, llm=None, ontology=load_ontology())
    fields = {a.field: (a.value, a.unit) for a in attrs}
    assert fields["indent_count"][0] == 26
    assert fields["std_dev"][0] == pytest.approx(0.135)
    assert fields["indentation_load"] == (0.0005, "N")
    assert fields["anneal_temperature"] == (600.0, "C")
    assert fields["sputter_mode"][0] == "DC_B"
    assert fields["substrate"][0] == "steel"
    assert "100 Å W" in str(fields["underlayer"][0])
    assert all(a.stage == "regex" and a.source_item_id == 61 for a in attrs)
    assert all(verify_verbatim_span(a.verbatim_span, raw["description"]) for a in attrs)
    assert rejected == []


def test_stage1_regex_parses_coating_thickness_phase_state_thickness_def_and_nested_fields():
    raw = {
        "id": 108,
        "title": "W/Si mirror test",
        "description": "Coating thickness 2.4 µm on glass, RF sputtering, single-layer thickness convention.",
        "notes": "Post-deposition annealed at 873 K; film remained amorphous.",
        "entries": [{"text": "Measured at load 50 mN, bilayer period 45 nm"}],
        "tags": ["nanocrystalline-check"],
    }
    attrs, rejected = parse_item_context(raw, llm=None, ontology=load_ontology())
    fields = {a.field: (a.value, a.unit) for a in attrs}
    assert fields["coating_thickness"][0] == pytest.approx(2.4)
    assert fields["coating_thickness"][1] in {"um", "µm"}
    assert fields["substrate"][0] == "glass"
    assert fields["sputter_mode"][0] == "RF"
    assert fields["anneal_temperature"] == (873.0, "K")
    assert fields["indentation_load"] == (50.0, "mN")
    assert fields["phase_state"][0] == "amorphous"
    assert fields["thickness_definition"][0] == "single_layer"
    assert rejected == []

    unicode_raw = {
        "id": 109,
        "title": "Unicode edge check",
        "description": "Annealed at 550℃, STD 0.2 um, 50 Å Al2O3 underlayer.",
    }
    u_attrs, u_rejected = parse_item_context(unicode_raw, llm=None, ontology=load_ontology())
    u_fields = {a.field: (a.value, a.unit) for a in u_attrs}
    assert u_fields["anneal_temperature"] == (550.0, "C")
    assert u_fields["std_dev"] == (pytest.approx(0.2), "um")
    assert u_fields["underlayer"][0] == "50 Å Al2O3"
    assert "coating_thickness" not in u_fields
    assert u_rejected == []


def test_verify_verbatim_span_edge_cases():
    text = "2.5 um TiZrNi   on   sapphire\n(Al2O3) with 100 Å W"
    assert verify_verbatim_span("on sapphire (Al2O3)", text) is True
    assert verify_verbatim_span("ON   SAPPHIRE\t(al2o3)", text) is True
    assert verify_verbatim_span("annealed at 750 C", text) is False
    assert verify_verbatim_span("", text) is False
    assert verify_verbatim_span("   \n\t  ", text) is False


def test_llm_extracted_attribute_without_verbatim_span_rejected():
    llm = ScriptedLLM(
        lambda t, p: {
            "attributes": [
                {"field": "substrate", "value": "sapphire", "unit": None, "verbatim_span": "on sapphire (Al2O3)"},
                {"field": "anneal_temperature", "value": 750, "unit": "C", "verbatim_span": "annealed at 750 C"},
            ]
        }
    )
    raw = {"id": 443, "title": "#27", "description": "2.5 um TiZrNi on sapphire (Al2O3) with 100 Å W"}
    attrs, rejected = parse_item_context(raw, llm=llm, ontology=load_ontology())
    assert [a.field for a in attrs if a.stage == "llm"] == ["substrate"]
    assert len(rejected) == 1 and rejected[0]["field"] == "anneal_temperature"
    assert rejected[0]["reason"]


def test_stage2_llm_rejects_empty_span_unknown_field_invalid_value_and_propagates_errors():
    ont = load_ontology()
    raw = {"id": 500, "title": "Spec A", "description": "Bilayer period 42.5 nm on Si wafer, amorphous phase."}

    llm = ScriptedLLM(
        lambda prompt, schema: {
            "attributes": [
                {"field": "d-spacing", "value": 42.5, "unit": "nm", "verbatim_span": "period 42.5 nm"},
                {"field": "substrate", "value": "Si", "unit": None, "verbatim_span": "   "},
                {"field": "invented_field", "value": "foo", "unit": None, "verbatim_span": "amorphous phase"},
                {"field": "hardness", "value": True, "unit": "GPa", "verbatim_span": "amorphous phase"},
                {"field": "hardness", "value": "not-a-number", "unit": "GPa", "verbatim_span": "amorphous phase"},
            ]
        }
    )
    attrs, rejected = parse_item_context(raw, llm=llm, ontology=ont)
    llm_attrs = [a for a in attrs if a.stage == "llm"]
    assert llm_attrs == [
        ExtractedAttribute(
            field="multilayer_period",
            value=42.5,
            unit="nm",
            source_item_id=500,
            verbatim_span="period 42.5 nm",
            stage="llm",
        )
    ]
    assert len(rejected) == 4
    reasons = [r["reason"] for r in rejected]
    assert all(isinstance(r, str) and r for r in reasons)

    def failing_llm(_prompt, _schema):
        raise RuntimeError("upstream LLM timeout")

    with pytest.raises(RuntimeError, match="upstream LLM timeout"):
        parse_item_context(raw, llm=ScriptedLLM(failing_llm), ontology=ont)


def test_underlayer_regex_ignores_stop_words_and_negations():
    ont = load_ontology()
    negative_cases = [
        "No underlayer used on steel substrate.",
        "Without W underlayer, film delaminated.",
        "Deposited without a 100 Å W underlayer.",
        "Run with no 100 Å W underlayer.",
        "Underlayer: None; annealed at 500 C.",
        "In underlayer comparison, on underlayer roughness was measured.",
        "By underlayer design, to underlayer thickness.",
    ]
    for idx, desc in enumerate(negative_cases, start=1):
        attrs, rejected = parse_item_context({"id": idx, "description": desc}, llm=None, ontology=ont)
        assert [a for a in attrs if a.field == "underlayer"] == [], f"Unexpected underlayer in {desc!r}"
        assert rejected == []

    positive_raw = {"id": 99, "description": "An underlayer of 20 nm Ti was deposited before coating."}
    attrs, rejected = parse_item_context(positive_raw, llm=None, ontology=ont)
    underlayers = [a for a in attrs if a.field == "underlayer"]
    assert len(underlayers) == 1
    assert underlayers[0].value == "20 nm Ti"
    assert rejected == []


def test_std_dev_regex_ignores_specimen_ids_and_requires_separator():
    ont = load_ontology()
    raw_ids = {"id": 201, "title": "STD1 reference", "description": "Measured specimen STD1 and SD25 calibration."}
    attrs, rejected = parse_item_context(raw_ids, llm=None, ontology=ont)
    assert [a for a in attrs if a.field == "std_dev"] == []
    assert rejected == []

    for text, expected_val, expected_unit in (
        ("STD:0.135", 0.135, None),
        ("STD = 0.25 GPa", 0.25, "GPa"),
        ("SD 0.04", 0.04, None),
    ):
        attrs, _ = parse_item_context({"id": 202, "description": text}, llm=None, ontology=ont)
        std_attrs = [a for a in attrs if a.field == "std_dev"]
        assert len(std_attrs) == 1
        assert std_attrs[0].value == pytest.approx(expected_val)
        assert std_attrs[0].unit == expected_unit


def test_unit_validation_spaced_temp_units_and_std_dev_normalize_contract():
    ont = load_ontology()

    assert ont.normalize_value("anneal_temperature", 600.0, "deg C") == (pytest.approx(600.0), "C")
    assert ont.normalize_value("anneal_temperature", 600.0, "° C") == (pytest.approx(600.0), "C")
    assert ont.normalize_value("wear_rate", 1e-5, "mm3 / (N * m)") == (pytest.approx(1e-5), "mm3/(N*m)")

    assert ont.normalize_value("std_dev", 0.135, None) == (pytest.approx(0.135), "")
    assert ont.normalize_value("std_dev", 0.2, "um") == (pytest.approx(0.2), "um")
    assert ont.normalize_value("std_dev", 0.2, "µm") == (pytest.approx(0.2), "um")
    assert ont.normalize_value("std_dev", 0.5, "GPa") == (pytest.approx(0.5), "GPa")
    assert ont.normalize_value("std_dev", 1.2, "%") == (pytest.approx(1.2), "%")
    with pytest.raises(ValueError):
        ont.normalize_value("std_dev", 0.5, "invalid_unit")

    stage1_raw = {
        "id": 301,
        "description": "Annealed at 550℃, STD 0.2 um, 26 indents, load 50 mN, coating thickness 2.4 µm, period 45 nm.",
    }
    s1_attrs, s1_rejected = parse_item_context(stage1_raw, llm=None, ontology=ont)
    assert s1_rejected == []
    for attr in s1_attrs:
        spec = ont.get_quantity(attr.field)
        if spec.value_type == "numeric":
            norm_val, norm_unit = ont.normalize_value(attr.field, float(attr.value), attr.unit)
            assert isinstance(norm_val, float)
            assert isinstance(norm_unit, str)

    stage2_raw = {
        "id": 302,
        "description": "Hardness 18 GPa, STD 0.2 um, period 42.5 nm on glass substrate.",
    }
    llm = ScriptedLLM(
        lambda prompt, schema: {
            "attributes": [
                {"field": "hardness", "value": 18.0, "unit": "um", "verbatim_span": "Hardness 18 GPa"},
                {"field": "multilayer_period", "value": 42.5, "unit": "GPa", "verbatim_span": "period 42.5 nm"},
                {"field": "substrate", "value": "glass", "unit": "GPa", "verbatim_span": "on glass substrate"},
                {"field": "std_dev", "value": 0.2, "unit": "um", "verbatim_span": "STD 0.2 um"},
                {"field": "hardness", "value": 18.0, "unit": "GPa", "verbatim_span": "Hardness 18 GPa"},
            ]
        }
    )
    attrs, rejected = parse_item_context(stage2_raw, llm=llm, ontology=ont)
    llm_attrs = [a for a in attrs if a.stage == "llm"]
    assert [(a.field, a.value, a.unit) for a in llm_attrs] == [
        ("std_dev", 0.2, "um"),
        ("hardness", 18.0, "GPa"),
    ]
    assert len(rejected) == 3
    assert all(r["reason"] == "incompatible_unit" for r in rejected)
    assert {r["field"] for r in rejected} == {"hardness", "multilayer_period", "substrate"}


def test_build_item_text_parses_properties_name_comments_without_m110_false_substrate():
    ont = load_ontology()

    m110_raw = {
        "id": 1010,
        "title": "M-110 W/B4C DC_B Design-Header Witness",
        "description": (
            "W/B4C 60-bilayer XRR/XRF optical witness deposited in DC_B mode. "
            "Simulation design header lists Si(100) placeholder; deposition log omits explicit substrate field."
        ),
        "properties": "material: W/B4C; sputter_mode: DC_B; thickness_definition: bilayer period; bilayers: 60; design_file_header: Si(100)",
    }
    m110_attrs, m110_rej = parse_item_context(m110_raw, llm=None, ontology=ont)
    m110_fields = {a.field: a.value for a in m110_attrs}
    assert "substrate" not in m110_fields
    assert m110_fields["sputter_mode"] == "DC_B"
    assert m110_fields["thickness_definition"] == "bilayer"
    assert m110_rej == []

    props_only_raw = {
        "id": 444,
        "name": "TiZrNi #27 sapphire run",
        "properties": "material: TiZrNi; substrate: sapphire; underlayer: 100 Å W; sputter_mode: DC_B",
        "comments": [{"text": "Post-annealed at 600 C; measured at load 50 mN."}],
    }
    p_attrs, p_rej = parse_item_context(props_only_raw, llm=None, ontology=ont)
    p_fields = {a.field: (a.value, a.unit) for a in p_attrs}
    assert p_fields["substrate"][0] == "sapphire"
    assert p_fields["underlayer"][0] == "100 Å W"
    assert p_fields["sputter_mode"][0] == "DC_B"
    assert p_fields["anneal_temperature"] == (600.0, "C")
    assert p_fields["indentation_load"] == (50.0, "mN")
    assert p_rej == []


def test_selective_stage2_triggers_only_on_sparse_or_unknown_items():
    ont = load_ontology()
    assert STAGE2_REQUIRED_FIELDS == frozenset({"substrate", "indentation_load", "anneal_temperature"})

    complete_raw = {
        "id": 601,
        "title": "TiNiZr run",
        "description": "TiNiZr on steel, load 50 mN, 400 C anneal, DC_B",
    }
    test_values = [{"id": 1, "rec_type": "TEST_RESULT", "value_type": "Hardness", "value": 25.3, "units": "GPa"}]
    complete_s1, _ = parse_item_context(complete_raw, llm=None, ontology=ont)
    assert needs_stage2_extraction(complete_raw, complete_s1, item_values=test_values) is False

    llm_never = ScriptedLLM([])
    attrs_complete, rej_complete, usage_complete = parse_item_context_with_usage(
        complete_raw,
        llm=llm_never,
        ontology=ont,
        selective=True,
        item_values=test_values,
        seed=7,
    )
    assert llm_never.calls == []
    assert usage_complete is None
    assert rej_complete == []
    assert {a.field for a in attrs_complete} >= {"substrate", "indentation_load", "anneal_temperature", "sputter_mode"}

    unknown_values = [{"rec_type": "Unknown", "value_type": "Hardness", "value": 25.3}]
    assert needs_stage2_extraction(complete_raw, complete_s1, item_values=unknown_values) is True

    u_unknown = UsageRow("stage2-mock", 40, 15, 0.05, 0.0002, 0)
    llm_unknown = ScriptedLLM(
        [
            (
                {
                    "attributes": [
                        {"field": "substrate", "value": "steel", "unit": None, "verbatim_span": "on steel"},
                        {
                            "field": "coating_thickness",
                            "value": 3.2,
                            "unit": "um",
                            "verbatim_span": "fabricated thickness 3.2 um",
                        },
                    ]
                },
                u_unknown,
            )
        ]
    )
    attrs_unk, rej_unk, usage_unk = parse_item_context_with_usage(
        complete_raw,
        llm=llm_unknown,
        ontology=ont,
        selective=True,
        item_values=unknown_values,
        seed=7,
    )
    assert len(llm_unknown.calls) == 1
    assert llm_unknown.calls[0]["seed"] == 7
    assert usage_unk == u_unknown
    assert [a.field for a in attrs_unk if a.stage == "llm"] == ["substrate"]
    assert len(rej_unk) == 1
    assert rej_unk[0]["field"] == "coating_thickness"
    assert rej_unk[0]["reason"] == "span_not_found_in_source"

    sparse_raw = {
        "id": 602,
        "title": "TiNiZr_9B#1.mit",
        "description": "TiNiZr_9B#1.mit measured on sapphire plate after thermal cycle",
    }
    sparse_s1, _ = parse_item_context(sparse_raw, llm=None, ontology=ont)
    assert needs_stage2_extraction(sparse_raw, sparse_s1, item_values=test_values) is True

    u_sparse = UsageRow("stage2-mock", 35, 12, 0.04, 0.0001, 0)
    llm_sparse = ScriptedLLM(
        [
            (
                {
                    "attributes": [
                        {"field": "substrate", "value": "sapphire", "unit": None, "verbatim_span": "on sapphire plate"}
                    ]
                },
                u_sparse,
            )
        ]
    )
    attrs_sparse, rej_sparse, usage_sparse = parse_item_context_with_usage(
        sparse_raw,
        llm=llm_sparse,
        ontology=ont,
        selective=True,
        item_values=test_values,
        seed=7,
    )
    assert len(llm_sparse.calls) == 1
    assert llm_sparse.calls[0]["seed"] == 7
    assert usage_sparse == u_sparse
    assert rej_sparse == []
    assert any(a.stage == "llm" and a.field == "substrate" and a.value == "sapphire" for a in attrs_sparse)

    empty_raw = {"id": 603, "title": "  ", "description": ""}
    assert needs_stage2_extraction(empty_raw, [], item_values=unknown_values) is False
    llm_empty = ScriptedLLM([])
    attrs_empty, rej_empty, usage_empty = parse_item_context_with_usage(
        empty_raw,
        llm=llm_empty,
        ontology=ont,
        selective=True,
        item_values=unknown_values,
        seed=7,
    )
    assert llm_empty.calls == []
    assert usage_empty is None
    assert attrs_empty == []
    assert rej_empty == []

    as_dep_unannealed_raw = {
        "id": 604,
        "title": "As-deposited indentation run",
        "description": "TiNiZr on steel, load 50 mN, DC_B",
    }
    as_dep_s1, _ = parse_item_context(as_dep_unannealed_raw, llm=None, ontology=ont)
    assert needs_stage2_extraction(as_dep_unannealed_raw, as_dep_s1, item_values=test_values) is False

    anneal_missing_temp_raw = {
        "id": 605,
        "title": "Annealed indentation run missing temp",
        "description": "TiNiZr on steel, load 50 mN, post-deposition annealed in vacuum",
    }
    amt_s1, _ = parse_item_context(anneal_missing_temp_raw, llm=None, ontology=ont)
    assert needs_stage2_extraction(anneal_missing_temp_raw, amt_s1, item_values=test_values) is True

    missing_load_raw = {
        "id": 606,
        "title": "Indentation run missing load",
        "description": "TiNiZr on steel, annealed at 400 C, DC_B",
    }
    ml_s1, _ = parse_item_context(missing_load_raw, llm=None, ontology=ont)
    assert needs_stage2_extraction(missing_load_raw, ml_s1, item_values=test_values) is True

    nested_unknown_raw = {**complete_raw, "values": [{"rec_type": "unknown", "value": 25.0}]}
    assert needs_stage2_extraction(nested_unknown_raw, complete_s1) is True
    assert needs_stage2_extraction(nested_unknown_raw, complete_s1, item_values=test_values) is False

    u_nonselective = UsageRow("stage2-mock", 20, 8, 0.02, 0.0001, 0)
    llm_nonselective = ScriptedLLM([({"attributes": []}, u_nonselective)])
    _, _, usage_nonselective = parse_item_context_with_usage(
        complete_raw,
        llm=llm_nonselective,
        ontology=ont,
        selective=False,
        item_values=test_values,
        seed=9,
    )
    assert len(llm_nonselective.calls) == 1
    assert llm_nonselective.calls[0]["seed"] == 9
    assert usage_nonselective == u_nonselective


def test_selective_stage2_domain_aware_xray_mirrors_and_typed_values():
    ont = load_ontology()

    mirror_item = {
        "id": 1001,
        "title": "M-101 Mo/Si DC_B 120W 0.20Pa",
        "description": "Mo/Si 50-bilayer mirror deposited by DC_B magnetron sputtering on glass substrate at 120 W and 0.20 Pa Ar.",
        "properties": "material: Mo/Si; substrate: glass; sputter_mode: DC_B; thickness_definition: bilayer period; bilayers: 50",
    }
    mirror_values = [
        {"id": 10001, "rec_type": "EXP_CONDITION", "value_type": "Power", "value": 120.0, "units": "W"},
        {"id": 10004, "rec_type": "TEST_RESULT", "value_type": "Period", "value": 68.4, "units": "Å"},
        {"id": 10005, "rec_type": "TEST_RESULT", "value_type": "Roughness", "value": 3.1, "units": "Å"},
    ]
    m_s1, _ = parse_item_context(mirror_item, llm=None, ontology=ont)
    assert needs_stage2_extraction(mirror_item, m_s1, item_values=mirror_values) is False

    llm_never = ScriptedLLM([])
    m_attrs, m_rej, m_usage = parse_item_context_with_usage(
        mirror_item,
        llm=llm_never,
        ontology=ont,
        selective=True,
        item_values=mirror_values,
        seed=1,
    )
    assert llm_never.calls == []
    assert m_usage is None
    assert m_rej == []
    assert {a.field for a in m_attrs} >= {"substrate", "sputter_mode"}

    annealed_mirror = {
        "id": 1013,
        "title": "M-113 Mo/Si + 15A B4C Barrier 250C",
        "description": "Mo/Si 50-bilayer mirror with 15 Å B4C interlayer on glass substrate (DC_B), vacuum annealed at 250 C.",
    }
    am_s1, _ = parse_item_context(annealed_mirror, llm=None, ontology=ont)
    assert needs_stage2_extraction(annealed_mirror, am_s1, item_values=mirror_values) is False

    annealed_mirror_no_temp = {
        "id": 1020,
        "title": "M-120 Mo/Si Annealed",
        "description": "Mo/Si mirror on glass substrate (DC_B), vacuum annealed.",
    }
    amnt_s1, _ = parse_item_context(annealed_mirror_no_temp, llm=None, ontology=ont)
    assert needs_stage2_extraction(annealed_mirror_no_temp, amnt_s1, item_values=mirror_values) is True

    m110_missing_substrate = {
        "id": 1010,
        "title": "M-110 W/B4C DC_B Design-Header Witness",
        "description": "W/B4C 60-bilayer XRR optical witness deposited in DC_B mode.",
        "properties": "material: W/B4C; sputter_mode: DC_B",
    }
    m110_s1, _ = parse_item_context(m110_missing_substrate, llm=None, ontology=ont)
    assert needs_stage2_extraction(m110_missing_substrate, m110_s1, item_values=mirror_values) is True

    mirror_unknown = [{"id": 10004, "rec_type": "Unknown", "value_type": "Period", "value": 68.4, "units": "Å"}]
    assert needs_stage2_extraction(mirror_item, m_s1, item_values=mirror_unknown) is True

    indent_typed_load_item = {
        "id": 2009,
        "title": "TZ-AsDep TiZrNi 25C Steel",
        "description": "As-deposited amorphous TiZrNi 2.5 um coating on steel substrate (no underlayer), 50 mN nanoindentation plateau.",
    }
    indent_typed_values = [
        {"id": 20073, "rec_type": "EXP_CONDITION", "value_type": "Anneal temperature", "value": 25.0, "units": "C"},
        {"id": 20075, "rec_type": "EXP_CONDITION", "value_type": "Indentation load", "value": 0.05, "units": "N"},
        {"id": 20076, "rec_type": "TEST_RESULT", "value_type": "Hardness", "value": 11.8, "units": "GPa"},
    ]
    it_s1, _ = parse_item_context(indent_typed_load_item, llm=None, ontology=ont)
    assert needs_stage2_extraction(indent_typed_load_item, it_s1, item_values=indent_typed_values) is False


def test_r7_ontology_quantities_and_stage2_substrate_validation_and_inheritance():
    ont = load_ontology()
    assert ont.normalize_value("film_density", 12300.0, "kg/m3") == (pytest.approx(12.3), "g/cm3")
    assert ont.normalize_value("deposition_power", 0.16, "kW") == (pytest.approx(160.0), "W")
    assert ont.normalize_value("working_pressure", 1.5, "mTorr") == (pytest.approx(0.199983), "Pa")
    assert ont.normalize_value("bias_voltage", -80.0, "V") == (pytest.approx(-80.0), "V")
    assert ont.normalize_value("gas_flow", 15.0, "sccm") == (pytest.approx(15.0), "sccm")

    child_raw = {
        "id": 2013,
        "title": "TZ-550C Low-Load Child",
        "description": "Low-load nanoindentation repeat on TZ-550C at 0.0005 N load.",
    }
    child_s1, _ = parse_item_context(child_raw, llm=None, ontology=ont)
    assert needs_stage2_extraction(child_raw, child_s1, inherited_fields=frozenset()) is True
    assert needs_stage2_extraction(child_raw, child_s1, inherited_fields=frozenset({"substrate"})) is False

    bad_llm = ScriptedLLM(
        lambda prompt, schema: {
            "attributes": [
                {"field": "substrate", "value": "TZ-550C", "unit": None, "verbatim_span": "TZ-550C"},
            ]
        }
    )
    attrs, rej = parse_item_context(child_raw, llm=bad_llm, ontology=ont)
    assert not any(a.field == "substrate" for a in attrs)
    assert len(rej) == 1 and rej[0]["reason"] == "invalid_substrate_material"

    m110_raw = {
        "id": 1010,
        "title": "M-110 Witness",
        "description": "Simulation design header lists Si(100) placeholder; deposition log omits explicit substrate.",
    }
    ph_llm = ScriptedLLM(
        lambda prompt, schema: {
            "attributes": [
                {"field": "substrate", "value": "Si(100)", "unit": None, "verbatim_span": "Si(100)"},
            ]
        }
    )
    ph_attrs, ph_rej = parse_item_context(m110_raw, llm=ph_llm, ontology=ont)
    assert not any(a.field == "substrate" for a in ph_attrs)
    assert len(ph_rej) == 1 and ph_rej[0]["reason"] == "design_header_placeholder"


def test_r8_verify_verbatim_span_normalizes_unicode_dashes_quotes_and_units():
    pdf_text = (
        "A W/B4C multilayer was reported to have a stress value of \u22121.51 Gpa, "
        "after introduction of reactive sputtering, the stress value is reduced to \u22120.42 Gpa [21]. "
        "The \u2018as\u2010deposited\u2019 period was 68.5\u00a0\u212b with \u03bc-scale width 2.5 \u2013 3.0 \u03bcm."
    )
    assert verify_verbatim_span(
        "A W/B4C multilayer was reported to have a stress value of -1.51 Gpa, "
        "after introduction of reactive sputtering, the stress value is reduced to -0.42 Gpa [21].",
        pdf_text,
    ) is True
    assert verify_verbatim_span("The 'as-deposited' period was 68.5 Å with µ-scale width 2.5 - 3.0 µm.", pdf_text) is True
    assert verify_verbatim_span("stress value is reduced to -0.49 Gpa", pdf_text) is False



