from __future__ import annotations

import math

import pytest

from eln_agent_v2.ontology import load_ontology
from eln_agent_v2.reasoning import (
    DerivedCalc,
    DerivedMetric,
    EvidenceRecord,
    PairVerdict,
    assess_pair,
)


def _make_hardness(
    ref: str,
    item_id: int,
    value: float,
    *,
    unit: str = "GPa",
    tolerance: float | None = None,
    material: str = "TiNiZr",
    substrate: str | None = "steel",
    underlayer: str | None = None,
    sputter_mode: str | None = "DC_B",
    thickness_definition: str | None = None,
    conditions: dict[str, tuple[float | str, str | None]] | None = None,
    source_kind: str = "Unknown",
    description: str = "",
) -> EvidenceRecord:
    conds = {"indentation_load": (50.0, "mN")} if conditions is None else conditions
    return EvidenceRecord(
        ref=ref,
        item_id=item_id,
        quantity_key="hardness",
        value=value,
        unit=unit,
        tolerance=tolerance,
        material=material,
        substrate=substrate,
        underlayer=underlayer,
        sputter_mode=sputter_mode,
        thickness_definition=thickness_definition,
        conditions=conds,
        source_kind=source_kind,
        description=description,
    )


def test_indentation_traps_and_xrr_angstrom_rule():
    ont = load_ontology(site_profile="csmic_legacy_v1")
    steel_50mn = EvidenceRecord(
        "eln:value/1",
        61,
        "hardness",
        25.31,
        "GPa",
        0.135,
        "TiNiZr",
        "steel",
        None,
        "DC_B",
        None,
        {"indentation_load": (50.0, "mN")},
        "Unknown",
    )
    low_load = EvidenceRecord(
        "eln:value/2",
        62,
        "hardness",
        1.314,
        "GPa",
        None,
        "TiNiZr",
        "steel",
        None,
        "DC_B",
        None,
        {"indentation_load": (0.0005, "N")},
        "Unknown",
    )
    sapphire_w = EvidenceRecord(
        "eln:value/3",
        443,
        "hardness",
        62.18,
        "GPa",
        None,
        "TiNiZr",
        "Al2O3",
        "100 Å W",
        "DC_B",
        None,
        {"indentation_load": (50.0, "mN")},
        "Unknown",
    )

    v_sapphire = assess_pair(steel_50mn, sapphire_w, ont)
    assert isinstance(v_sapphire, PairVerdict)
    assert v_sapphire.status == "not_comparable"
    assert {"substrate", "underlayer"} <= set(v_sapphire.mismatch_factors)
    assert v_sapphire.numeric_gap is None

    v_load = assess_pair(steel_50mn, low_load, ont)
    assert v_load.status == "not_comparable"
    assert "indentation_load" in v_load.mismatch_factors
    assert v_load.numeric_gap is None

    xrr_nm = EvidenceRecord(
        "eln:value/20",
        120,
        "multilayer_period",
        42.5,
        "nm",
        None,
        "Mo/Si",
        "glass",
        None,
        "DC_B",
        "bilayer",
        {},
        "XRR",
    )
    xrr_ang = EvidenceRecord(
        "eln:value/21",
        121,
        "d-spacing",
        42.5,
        "Å",
        None,
        "Mo/Si",
        None,
        None,
        "DC_B",
        "bilayer",
        {},
        "XRR",
    )
    v_xrr = assess_pair(xrr_nm, xrr_ang, ont)
    assert v_xrr.status == "comparable_consistent"
    assert v_xrr.mismatch_factors == ()
    assert v_xrr.numeric_gap == pytest.approx(0.0)

    xrr_rf = EvidenceRecord(
        "eln:value/22",
        122,
        "multilayer_period",
        42.5,
        "Å",
        None,
        "Mo/Si",
        "glass",
        None,
        "RF",
        "bilayer",
        {},
        "XRR",
    )
    v_rf = assess_pair(xrr_nm, xrr_rf, ont)
    assert v_rf.status == "not_comparable"
    assert v_rf.mismatch_factors == ("sputter_mode",)
    assert v_rf.numeric_gap is None
    assert any("RF" in note for note in v_rf.notes)

    ont_si = load_ontology(site_profile="strict_si")
    xrr_si_nm = EvidenceRecord(
        "eln:value/23", 123, "multilayer_period", 6.85, "nm", None, "Mo/Si", "glass", None, "DC_B", "bilayer", {}, "XRR"
    )
    xrr_si_ang = EvidenceRecord(
        "eln:value/24", 124, "d-spacing", 68.5, "Å", None, "Mo/Si", "glass", None, "DC_B", "bilayer", {}, "XRR"
    )
    v_si = assess_pair(xrr_si_nm, xrr_si_ang, ont_si)
    assert v_si.status == "comparable_consistent"
    assert v_si.numeric_gap == pytest.approx(0.0)

    xrr_omitted_sub = EvidenceRecord(
        "eln:value/25", 125, "d-spacing", 68.5, "Å", None, "Mo/Si", None, None, "DC_B", "bilayer", {}, "XRR"
    )
    v_si_sub = assess_pair(xrr_si_nm, xrr_omitted_sub, ont_si)
    assert v_si_sub.status == "not_comparable"
    assert "substrate" in v_si_sub.mismatch_factors

    v_si_rf = assess_pair(xrr_si_nm, xrr_rf, ont_si)
    assert v_si_rf.status == "not_comparable"
    assert v_si_rf.mismatch_factors == ("sputter_mode",)
    assert not any("violates the mirror deposition rule" in note for note in v_si_rf.notes)


def test_comparable_consistent_conflict_and_symmetry():
    ont = load_ontology()
    a = _make_hardness("eln:value/10", 70, 25.31, tolerance=0.135)
    b_consistent = _make_hardness(
        "eln:value/11",
        71,
        25600.0,
        unit="MPa",
        tolerance=150.0,
        substrate="316 SUS",
        conditions={"indentation_load": (0.05, "N"), "indent_count": (20, None)},
    )
    b_conflict = _make_hardness(
        "eln:value/12",
        72,
        32.50,
        tolerance=0.20,
        conditions={"indentation_load": (50.0, "mN"), "indent_count": (30, None)},
    )

    v_ok = assess_pair(a, b_consistent, ont)
    assert v_ok.status == "comparable_consistent"
    assert v_ok.mismatch_factors == ()
    assert v_ok.numeric_gap == pytest.approx(0.29)

    v_ok_rev = assess_pair(b_consistent, a, ont)
    assert v_ok_rev.status == v_ok.status
    assert v_ok_rev.mismatch_factors == v_ok.mismatch_factors
    assert v_ok_rev.numeric_gap == pytest.approx(v_ok.numeric_gap)

    v_bad = assess_pair(a, b_conflict, ont)
    assert v_bad.status == "comparable_conflict"
    assert v_bad.mismatch_factors == ()
    assert v_bad.numeric_gap == pytest.approx(7.19)

    wide_a = _make_hardness("eln:value/13", 73, 25.0, tolerance=2.0)
    wide_b = _make_hardness("eln:value/14", 74, 28.0, tolerance=2.0)
    v_overlap = assess_pair(wide_a, wide_b, ont)
    assert v_overlap.status == "comparable_consistent"
    assert v_overlap.numeric_gap == pytest.approx(3.0)


def test_thickness_definition_anneal_temp_material_phase_and_unit_domain_separation():
    ont = load_ontology()

    single = EvidenceRecord(
        "eln:value/30",
        201,
        "layer_thickness",
        21.0,
        "Å",
        None,
        "W/Si",
        "glass",
        None,
        "DC_B",
        "single_layer",
        {},
        "XRR",
    )
    bilayer = EvidenceRecord(
        "eln:value/31",
        202,
        "layer_thickness",
        42.0,
        "Å",
        None,
        "W/Si",
        "glass",
        None,
        "DC_B",
        "bilayer",
        {},
        "XRR",
    )
    v_tdef = assess_pair(single, bilayer, ont)
    assert v_tdef.status == "not_comparable"
    assert "thickness_definition" in v_tdef.mismatch_factors

    bulk = EvidenceRecord(
        "eln:value/32",
        203,
        "coating_thickness",
        2.5,
        "um",
        None,
        "W/Si",
        "glass",
        None,
        "DC_B",
        None,
        {},
        "Profilometer",
    )
    v_domain = assess_pair(single, bulk, ont)
    assert v_domain.status == "not_comparable"
    assert "unit_domain" in v_domain.mismatch_factors
    assert "quantity_key" in v_domain.mismatch_factors

    xrr_bad_unit = EvidenceRecord(
        "eln:value/33",
        204,
        "multilayer_period",
        0.0042,
        "um",
        None,
        "W/Si",
        "glass",
        None,
        "DC_B",
        "bilayer",
        {},
        "XRR",
    )
    xrr_good = EvidenceRecord(
        "eln:value/34",
        205,
        "multilayer_period",
        42.0,
        "Å",
        None,
        "W/Si",
        "glass",
        None,
        "DC_B",
        "bilayer",
        {},
        "XRR",
    )
    v_bad_unit = assess_pair(xrr_good, xrr_bad_unit, ont)
    assert v_bad_unit.status == "not_comparable"
    assert "unit_domain" in v_bad_unit.mismatch_factors

    t600_c = _make_hardness(
        "eln:value/40",
        301,
        24.0,
        conditions={"indentation_load": (50.0, "mN"), "anneal_temperature": (600.0, "C")},
    )
    t600_k = _make_hardness(
        "eln:value/41",
        302,
        24.2,
        material="Ti-Zr-Ni",
        conditions={"indentation_load": (50.0, "mN"), "anneal_temperature": (873.15, "K")},
    )
    t750_c = _make_hardness(
        "eln:value/42",
        303,
        21.0,
        conditions={"indentation_load": (50.0, "mN"), "anneal_temperature": (750.0, "C")},
    )
    as_dep = _make_hardness(
        "eln:value/43",
        304,
        25.0,
        conditions={"indentation_load": (50.0, "mN")},
    )

    assert assess_pair(t600_c, t600_k, ont).status == "comparable_consistent"
    v_temp_diff = assess_pair(t600_c, t750_c, ont)
    assert v_temp_diff.status == "not_comparable"
    assert "anneal_temperature" in v_temp_diff.mismatch_factors
    v_as_dep = assess_pair(t600_c, as_dep, ont)
    assert v_as_dep.status == "not_comparable"
    assert "anneal_temperature" in v_as_dep.mismatch_factors

    diff_mat = _make_hardness("eln:value/44", 305, 25.0, material="TiAlN")
    v_mat = assess_pair(as_dep, diff_mat, ont)
    assert v_mat.status == "not_comparable"
    assert "material" in v_mat.mismatch_factors

    sapphire_a = _make_hardness(
        "eln:value/45",
        306,
        30.0,
        substrate="sapphire",
        conditions={"indentation_load": (50.0, "mN"), "phase_state": ("amorphous", None)},
    )
    sapphire_b = _make_hardness(
        "eln:value/46",
        307,
        30.2,
        substrate="leucosapphire",
        conditions={"indentation_load": (50.0, "mN"), "phase_state": ("crystalline", None)},
    )
    v_phase = assess_pair(sapphire_a, sapphire_b, ont)
    assert v_phase.status == "not_comparable"
    assert v_phase.mismatch_factors == ("phase_state",)


def test_derived_calc_blocks_incompatible_pooling():
    ont = load_ontology()
    steel_a = _make_hardness("eln:value/10", 61, 25.0)
    steel_b = _make_hardness("eln:value/11", 62, 27.0)
    sapphire_w = _make_hardness("eln:value/3", 443, 62.18, substrate="Al2O3", underlayer="100 Å W")

    metrics = DerivedCalc.compute("mean", [steel_a, steel_b, sapphire_w], ont)
    assert len(metrics) == 1
    assert isinstance(metrics[0], DerivedMetric)
    assert metrics[0].op == "mean"
    assert metrics[0].quantity_key == "hardness"
    assert metrics[0].unit == "GPa"
    assert metrics[0].value == pytest.approx(26.0)
    assert metrics[0].input_refs == ("eln:value/10", "eln:value/11")
    assert metrics[0].skipped_incompatible_refs == ("eln:value/3",)
    assert metrics[0].group_key is None

    reordered = DerivedCalc.compute("mean", [sapphire_w, steel_a, steel_b], ont)
    assert len(reordered) == 1
    assert reordered[0].input_refs == ("eln:value/10", "eln:value/11")
    assert reordered[0].skipped_incompatible_refs == ("eln:value/3",)
    assert reordered[0].value == pytest.approx(26.0)


def test_derived_calc_all_nine_operations():
    ont = load_ontology()
    r1 = _make_hardness("eln:value/101", 1, 20.0)
    r2 = _make_hardness("eln:value/102", 2, 24.0)
    r3 = _make_hardness("eln:value/103", 3, 28.0)
    outlier = _make_hardness("eln:value/199", 99, 60.0, substrate="Al2O3", underlayer="100 Å W")

    m_mean = DerivedCalc.compute("mean", [r1, r2, r3, outlier], ont)[0]
    assert m_mean.value == pytest.approx(24.0)
    assert m_mean.skipped_incompatible_refs == ("eln:value/199",)

    m_std = DerivedCalc.compute("std", [r1, r2, r3, outlier], ont)[0]
    assert m_std.value == pytest.approx(4.0)
    assert m_std.unit == "GPa"

    m_min = DerivedCalc.compute("min", [r1, r2, r3, outlier], ont)[0]
    assert m_min.value == pytest.approx(20.0)

    m_max = DerivedCalc.compute("max", [r1, r2, r3, outlier], ont)[0]
    assert m_max.value == pytest.approx(28.0)

    m_delta = DerivedCalc.compute("delta", [r1, r3, outlier], ont)[0]
    assert m_delta.value == pytest.approx(8.0)
    assert m_delta.unit == "GPa"

    m_ratio = DerivedCalc.compute("ratio", [r1, r3, outlier], ont)[0]
    assert m_ratio.value == pytest.approx(1.4)
    assert m_ratio.unit == ""

    t_records = [
        _make_hardness(
            "eln:value/201",
            10,
            20.0,
            conditions={"indentation_load": (50.0, "mN"), "anneal_temperature": (200.0, "C")},
        ),
        _make_hardness(
            "eln:value/202",
            11,
            24.0,
            conditions={"indentation_load": (50.0, "mN"), "anneal_temperature": (673.15, "K")},
        ),
        _make_hardness(
            "eln:value/203",
            12,
            28.0,
            conditions={"indentation_load": (50.0, "mN"), "anneal_temperature": (600.0, "C")},
        ),
        _make_hardness(
            "eln:value/204",
            13,
            55.0,
            substrate="Al2O3",
            underlayer="100 Å W",
            conditions={"indentation_load": (50.0, "mN"), "anneal_temperature": (600.0, "C")},
        ),
        _make_hardness(
            "eln:value/205",
            14,
            15.0,
            conditions={"indentation_load": (50.0, "mN")},
        ),
    ]

    m_r = DerivedCalc.compute("pearson_r", t_records, ont, x_condition="anneal_temperature")[0]
    assert m_r.value == pytest.approx(1.0)
    assert m_r.unit == ""
    assert m_r.input_refs == ("eln:value/201", "eln:value/202", "eln:value/203")
    assert m_r.skipped_incompatible_refs == ("eln:value/204", "eln:value/205")

    m_slope = DerivedCalc.compute("linear_slope", t_records, ont, x_condition="anneal_temperature")[0]
    assert m_slope.value == pytest.approx(0.02)
    assert m_slope.unit == "GPa/C"
    assert m_slope.input_refs == ("eln:value/201", "eln:value/202", "eln:value/203")
    assert m_slope.skipped_incompatible_refs == ("eln:value/204", "eln:value/205")

    g_steel_1 = _make_hardness("eln:value/301", 20, 24.0, substrate="steel")
    g_steel_2 = _make_hardness("eln:value/302", 21, 26.0, substrate="316 SUS")
    g_steel_bad_load = _make_hardness(
        "eln:value/303",
        22,
        2.0,
        substrate="steel",
        conditions={"indentation_load": (0.0005, "N")},
    )
    g_sapphire_1 = _make_hardness("eln:value/304", 23, 60.0, substrate="Al2O3", underlayer="100 Å W")
    g_missing_sub = _make_hardness("eln:value/305", 24, 30.0, substrate=None)

    grouped = DerivedCalc.compute(
        "group_by",
        [g_steel_1, g_steel_2, g_steel_bad_load, g_sapphire_1, g_missing_sub],
        ont,
        group_by="substrate",
    )
    by_key = {m.group_key: m for m in grouped}
    assert set(by_key) == {"steel", "sapphire"}
    assert by_key["steel"].op == "group_by"
    assert by_key["steel"].value == pytest.approx(25.0)
    assert by_key["steel"].input_refs == ("eln:value/301", "eln:value/302")
    assert by_key["steel"].skipped_incompatible_refs == ("eln:value/303", "eln:value/305")
    assert by_key["sapphire"].value == pytest.approx(60.0)
    assert by_key["sapphire"].input_refs == ("eln:value/304",)
    assert by_key["sapphire"].skipped_incompatible_refs == ("eln:value/305",)

    grouped_max = DerivedCalc.compute(
        "max",
        [g_steel_1, g_steel_2, g_sapphire_1],
        ont,
        group_by="substrate",
    )
    max_by_key = {m.group_key: m for m in grouped_max}
    assert max_by_key["steel"].op == "max"
    assert max_by_key["steel"].value == pytest.approx(26.0)
    assert max_by_key["sapphire"].value == pytest.approx(60.0)


def test_derived_calc_xrr_unit_normalization_and_edge_cases():
    ont = load_ontology(site_profile="csmic_legacy_v1")

    assert DerivedCalc.compute("mean", [], ont) == []

    xrr_a = EvidenceRecord(
        "eln:value/401",
        30,
        "multilayer_period",
        42.0,
        "nm",
        None,
        "Mo/Si",
        "glass",
        None,
        "DC_B",
        "bilayer",
        {},
        "XRR",
    )
    xrr_b = EvidenceRecord(
        "eln:value/402",
        31,
        "period",
        44.0,
        "Å",
        None,
        "Mo/Si",
        None,
        None,
        "DC_B",
        "bilayer",
        {},
        "XRR",
    )
    xrr_mean = DerivedCalc.compute("mean", [xrr_a, xrr_b], ont)[0]
    assert xrr_mean.quantity_key == "multilayer_period"
    assert xrr_mean.unit == "Å"
    assert xrr_mean.value == pytest.approx(43.0)
    assert xrr_mean.input_refs == ("eln:value/401", "eln:value/402")
    assert xrr_mean.skipped_incompatible_refs == ()

    with pytest.raises(ValueError, match="Unsupported"):
        DerivedCalc.compute("median", [xrr_a, xrr_b], ont)  # type: ignore[arg-type]

    single = _make_hardness("eln:value/501", 40, 25.0)
    for op in ("std", "delta", "ratio"):
        with pytest.raises(ValueError):
            DerivedCalc.compute(op, [single], ont)  # type: ignore[arg-type]

    zero_a = _make_hardness("eln:value/502", 41, 0.0)
    nonzero_b = _make_hardness("eln:value/503", 42, 10.0)
    with pytest.raises(ValueError, match="zero"):
        DerivedCalc.compute("ratio", [zero_a, nonzero_b], ont)

    with pytest.raises(ValueError, match="x_condition"):
        DerivedCalc.compute("pearson_r", [single, nonzero_b], ont)

    with pytest.raises(ValueError, match="x_condition"):
        DerivedCalc.compute("linear_slope", [single, nonzero_b], ont)

    same_x_1 = _make_hardness(
        "eln:value/504",
        43,
        20.0,
        conditions={"indentation_load": (50.0, "mN"), "anneal_temperature": (500.0, "C")},
    )
    same_x_2 = _make_hardness(
        "eln:value/505",
        44,
        25.0,
        conditions={"indentation_load": (50.0, "mN"), "anneal_temperature": (500.0, "C")},
    )
    with pytest.raises(ValueError, match="variance"):
        DerivedCalc.compute("linear_slope", [same_x_1, same_x_2], ont, x_condition="anneal_temperature")
    with pytest.raises(ValueError, match="variance"):
        DerivedCalc.compute("pearson_r", [same_x_1, same_x_2], ont, x_condition="anneal_temperature")

    same_y_1 = _make_hardness(
        "eln:value/506",
        45,
        25.0,
        conditions={"indentation_load": (50.0, "mN"), "anneal_temperature": (400.0, "C")},
    )
    same_y_2 = _make_hardness(
        "eln:value/507",
        46,
        25.0,
        conditions={"indentation_load": (50.0, "mN"), "anneal_temperature": (600.0, "C")},
    )
    with pytest.raises(ValueError, match="variance"):
        DerivedCalc.compute("pearson_r", [same_y_1, same_y_2], ont, x_condition="anneal_temperature")

    slope_zero = DerivedCalc.compute("linear_slope", [same_y_1, same_y_2], ont, x_condition="anneal_temperature")[0]
    assert math.isclose(slope_zero.value, 0.0, abs_tol=1e-12)


def test_bulk_coating_thickness_metric_conversion_and_cluster_group_by_without_key():
    ont = load_ontology()
    bulk_um = EvidenceRecord(
        "eln:value/601",
        50,
        "coating_thickness",
        2.5,
        "um",
        None,
        "TiNiZr",
        "steel",
        None,
        "DC_B",
        None,
        {},
        "Profilometer",
    )
    bulk_nm_equal = EvidenceRecord(
        "eln:value/602",
        51,
        "film thickness",
        2500.0,
        "nm",
        None,
        "TiNiZr",
        "steel",
        None,
        "DC_B",
        None,
        {},
        "Profilometer",
    )
    bulk_nm_conflict = EvidenceRecord(
        "eln:value/603",
        52,
        "coating_thickness",
        2.5,
        "nm",
        None,
        "TiNiZr",
        "steel",
        None,
        "DC_B",
        None,
        {},
        "Profilometer",
    )
    v_eq = assess_pair(bulk_um, bulk_nm_equal, ont)
    assert v_eq.status == "comparable_consistent"
    assert v_eq.numeric_gap == pytest.approx(0.0)

    v_diff = assess_pair(bulk_um, bulk_nm_conflict, ont)
    assert v_diff.status == "comparable_conflict"
    assert v_diff.numeric_gap == pytest.approx(2.4975)

    load_hi = _make_hardness("eln:value/610", 60, 25.0, conditions={"indentation_load": (50.0, "mN")})
    load_lo = _make_hardness("eln:value/611", 61, 1.3, conditions={"indentation_load": (0.0005, "N")})
    clustered = DerivedCalc.compute("group_by", [load_hi, load_lo], ont)
    assert len(clustered) == 2
    assert len({m.group_key for m in clustered}) == 2
    assert sorted(m.value for m in clustered) == pytest.approx([1.3, 25.0])

    temp_delta = DerivedCalc.compute(
        "delta",
        [
            _make_hardness(
                "eln:value/620",
                62,
                28.0,
                conditions={"indentation_load": (50.0, "mN"), "anneal_temperature": (600.0, "C")},
            ),
            _make_hardness(
                "eln:value/621",
                63,
                20.0,
                conditions={"indentation_load": (50.0, "mN"), "anneal_temperature": (200.0, "C")},
            ),
        ],
        ont,
        x_condition="anneal_temperature",
    )[0]
    assert temp_delta.value == pytest.approx(8.0)
    assert temp_delta.input_refs == ("eln:value/621", "eln:value/620")


def test_review_regressions_x_unit_isolation_condition_fallback_label_and_nonfinite_conditions():
    ont = load_ontology()

    hold_records = [
        _make_hardness(
            "eln:value/701",
            70,
            20.0,
            conditions={"indentation_load": (50.0, "mN"), "hold_time": (10.0, "min")},
        ),
        _make_hardness(
            "eln:value/702",
            71,
            24.0,
            conditions={"indentation_load": (50.0, "mN"), "hold_time": (30.0, "min")},
        ),
        _make_hardness(
            "eln:value/703",
            72,
            28.0,
            conditions={"indentation_load": (50.0, "mN"), "hold_time": (600.0, "s")},
        ),
    ]
    slope_hold = DerivedCalc.compute("linear_slope", hold_records, ont, x_condition="hold_time")[0]
    assert slope_hold.input_refs == ("eln:value/701", "eln:value/702")
    assert slope_hold.skipped_incompatible_refs == ("eln:value/703",)
    assert slope_hold.unit == "GPa/min"
    assert slope_hold.value == pytest.approx(0.2)

    std_dev_records = [
        _make_hardness(
            "eln:value/704",
            73,
            20.0,
            conditions={"indentation_load": (50.0, "mN"), "std_dev": (0.1, "GPa")},
        ),
        _make_hardness(
            "eln:value/705",
            74,
            24.0,
            conditions={"indentation_load": (50.0, "mN"), "std_dev": (0.3, "GPa")},
        ),
        _make_hardness(
            "eln:value/706",
            75,
            28.0,
            conditions={"indentation_load": (50.0, "mN"), "std_dev": (200.0, "MPa")},
        ),
    ]
    slope_std = DerivedCalc.compute("linear_slope", std_dev_records, ont, x_condition="std_dev")[0]
    assert slope_std.input_refs == ("eln:value/704", "eln:value/705")
    assert slope_std.skipped_incompatible_refs == ("eln:value/706",)
    assert slope_std.unit == "GPa/GPa"
    assert slope_std.value == pytest.approx(20.0)

    cond_sub_a = _make_hardness(
        "eln:value/710",
        76,
        24.0,
        substrate=None,
        underlayer=None,
        sputter_mode=None,
        thickness_definition=None,
        conditions={
            "indentation_load": (50.0, "mN"),
            "substrate": ("steel", None),
            "sputter_mode": ("DC_B", None),
        },
    )
    cond_sub_b = _make_hardness(
        "eln:value/711",
        77,
        61.0,
        substrate=None,
        underlayer=None,
        sputter_mode=None,
        thickness_definition=None,
        conditions={
            "indentation_load": (50.0, "mN"),
            "substrate": ("Al2O3", None),
            "underlayer": ("100 Å W", None),
            "sputter_mode": ("RF", None),
        },
    )
    cond_clusters = DerivedCalc.compute("group_by", [cond_sub_a, cond_sub_b], ont)
    assert len(cond_clusters) == 2
    keys = {m.group_key for m in cond_clusters}
    assert len(keys) == 2
    assert any("substrate=steel" in (k or "") and "mode=DC_B" in (k or "") for k in keys)
    assert any("substrate=sapphire" in (k or "") and "mode=RF" in (k or "") for k in keys)

    nan_a = _make_hardness(
        "eln:value/720",
        78,
        25.0,
        conditions={"indentation_load": (50.0, "mN"), "anneal_temperature": (float("nan"), "C")},
    )
    nan_b = _make_hardness(
        "eln:value/721",
        79,
        25.0,
        conditions={"indentation_load": (50.0, "mN"), "anneal_temperature": (float("nan"), "C")},
    )
    v_nan = assess_pair(nan_a, nan_b, ont)
    assert v_nan.status == "not_comparable"
    assert "anneal_temperature" in v_nan.mismatch_factors

    inf_a = _make_hardness(
        "eln:value/722",
        80,
        25.0,
        conditions={"indentation_load": (50.0, "mN"), "hold_time": (float("inf"), "min")},
    )
    inf_b = _make_hardness(
        "eln:value/723",
        81,
        25.0,
        conditions={"indentation_load": (50.0, "mN"), "hold_time": (float("inf"), "min")},
    )
    v_inf = assess_pair(inf_a, inf_b, ont)
    assert v_inf.status == "not_comparable"
    assert "hold_time" in v_inf.mismatch_factors

    bool_num_a = _make_hardness(
        "eln:value/724",
        82,
        25.0,
        conditions={"indentation_load": (50.0, "mN"), "anneal_temperature": (True, "C")},  # type: ignore[dict-item]
    )
    bool_num_b = _make_hardness(
        "eln:value/725",
        83,
        25.0,
        conditions={"indentation_load": (50.0, "mN"), "anneal_temperature": (True, "C")},  # type: ignore[dict-item]
    )
    v_bool_num = assess_pair(bool_num_a, bool_num_b, ont)
    assert v_bool_num.status == "not_comparable"
    assert "anneal_temperature" in v_bool_num.mismatch_factors

    bool_vs_int_a = _make_hardness(
        "eln:value/726",
        84,
        25.0,
        conditions={"indentation_load": (50.0, "mN"), "vacuum_flag": (True, None)},  # type: ignore[dict-item]
    )
    bool_vs_int_b = _make_hardness(
        "eln:value/727",
        85,
        25.0,
        conditions={"indentation_load": (50.0, "mN"), "vacuum_flag": (1, None)},
    )
    v_bool_int = assess_pair(bool_vs_int_a, bool_vs_int_b, ont)
    assert v_bool_int.status == "not_comparable"
    assert "vacuum_flag" in v_bool_int.mismatch_factors


def test_normalize_substrate_aliases_for_steel_al2o3_and_si():
    from eln_agent_v2.reasoning.comparability import normalize_substrate

    for steel_alias in ("SUS304", "SUS316L", "304SS", "316LSS", "SUS304 substrate", "304 substrate"):
        assert normalize_substrate(steel_alias) == ("steel", False), f"Failed for {steel_alias!r}"
    for sapphire_alias in ("Al2O3 substrate", "Al2O3 (0001) substrate", "al2o3"):
        assert normalize_substrate(sapphire_alias) == ("sapphire", False), f"Failed for {sapphire_alias!r}"
    for si_alias in ("Si substrate", "Si(100) substrate", "silicon substrate", "Si wafer"):
        assert normalize_substrate(si_alias) == ("si", False), f"Failed for {si_alias!r}"

    ont = load_ontology()
    a = _make_hardness("eln:value/801", 801, 24.5, substrate="SUS304")
    b = _make_hardness("eln:value/802", 802, 24.7, substrate="304SS")
    assert assess_pair(a, b, ont).status == "comparable_consistent"



