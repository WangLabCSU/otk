import numpy as np
import pandas as pd
import pytest

import otk_preprocess.readers.sample_features as sample_features
from otk_preprocess.readers.sample_features import (
    REFERENCE_DATA_DIR,
    SIGNATURE_COLUMNS,
    _cn48_counts,
    _fit_cn_signatures,
    _normalize_segments,
    calculate_sample_features,
)

SIGMINER_CN48_CHANNELS = [
    "0:homdel:0-100Kb", "0:homdel:100Kb-1Mb", "0:homdel:>1Mb",
    "1:LOH:0-100Kb", "1:LOH:100Kb-1Mb", "1:LOH:1Mb-10Mb",
    "1:LOH:10Mb-40Mb", "1:LOH:>40Mb",
    "2:LOH:0-100Kb", "2:LOH:100Kb-1Mb", "2:LOH:1Mb-10Mb",
    "2:LOH:10Mb-40Mb", "2:LOH:>40Mb",
    "3-4:LOH:0-100Kb", "3-4:LOH:100Kb-1Mb", "3-4:LOH:1Mb-10Mb",
    "3-4:LOH:10Mb-40Mb", "3-4:LOH:>40Mb",
    "5-8:LOH:0-100Kb", "5-8:LOH:100Kb-1Mb", "5-8:LOH:1Mb-10Mb",
    "5-8:LOH:10Mb-40Mb", "5-8:LOH:>40Mb",
    "9+:LOH:0-100Kb", "9+:LOH:100Kb-1Mb", "9+:LOH:1Mb-10Mb",
    "9+:LOH:10Mb-40Mb", "9+:LOH:>40Mb",
    "2:het:0-100Kb", "2:het:100Kb-1Mb", "2:het:1Mb-10Mb",
    "2:het:10Mb-40Mb", "2:het:>40Mb",
    "3-4:het:0-100Kb", "3-4:het:100Kb-1Mb", "3-4:het:1Mb-10Mb",
    "3-4:het:10Mb-40Mb", "3-4:het:>40Mb",
    "5-8:het:0-100Kb", "5-8:het:100Kb-1Mb", "5-8:het:1Mb-10Mb",
    "5-8:het:10Mb-40Mb", "5-8:het:>40Mb",
    "9+:het:0-100Kb", "9+:het:100Kb-1Mb", "9+:het:1Mb-10Mb",
    "9+:het:10Mb-40Mb", "9+:het:>40Mb",
]


def test_cn_signature_fit_matches_shared_input_quadprog_reference():
    signatures = pd.read_csv(REFERENCE_DATA_DIR / "CNS_TCGA.csv").set_index("channel")
    matrix = signatures[SIGNATURE_COLUMNS].to_numpy(dtype=float)
    matrix /= matrix.sum(axis=0)
    counts = np.array([
        0, 0, 4, 0, 0, 3, 0, 0, 0, 0, 6, 2, 2, 0, 2, 0,
        0, 0, 0, 3, 0, 0, 0, 2, 0, 0, 0, 0, 0, 1, 0, 0,
        0, 0, 3, 0, 0, 0, 3, 0, 0, 2, 0, 0, 1, 0, 0, 0,
    ], dtype=float)
    expected = np.array([
        0.209062056873729, 3.1978079029721e-16, 1.09662756323163e-15,
        2.80399920291115e-18, 5.03433406323555, 0, 5.63828439358903e-16,
        2.09484516102303, 3.08346521019297, 3.64634845541561e-15,
        0.0351427060941384, 7.46261240825767, 0.370051922897676,
        0.770483925403598, 0, 4.72217474117909, 10.2178278048425, 0, 0,
    ])
    actual = _fit_cn_signatures(counts, matrix)
    np.testing.assert_allclose(actual, expected, atol=5e-6, rtol=0)


def test_cn_signature_fit_rejects_nonoptimal_solution(monkeypatch):
    signatures = pd.read_csv(REFERENCE_DATA_DIR / "CNS_TCGA.csv").set_index("channel")
    matrix = signatures[SIGNATURE_COLUMNS].to_numpy(dtype=float)
    matrix /= matrix.sum(axis=0)
    counts = np.ones(48)

    class NonoptimalFit:
        x = np.full(len(SIGNATURE_COLUMNS), 1 / len(SIGNATURE_COLUMNS))
        message = "synthetic nonoptimal result"

    monkeypatch.setattr(sample_features, "minimize", lambda *args, **kwargs: NonoptimalFit())
    with pytest.raises(RuntimeError, match="optimality conditions"):
        _fit_cn_signatures(counts, matrix)


def test_cn_signature_single_channel_and_high_count_boundaries():
    signatures = pd.read_csv(REFERENCE_DATA_DIR / "CNS_TCGA.csv").set_index("channel")
    matrix = signatures[SIGNATURE_COLUMNS].to_numpy(dtype=float)
    matrix /= matrix.sum(axis=0)
    cases = []
    for channel in range(48):
        counts = np.zeros(48)
        counts[channel] = 1
        cases.append(counts)
    cases.append(np.full(48, 1_000_000 / 48))
    for counts in cases:
        result = _fit_cn_signatures(counts, matrix)
        assert result.sum() == pytest.approx(counts.sum(), abs=2e-6)
        assert np.all(result >= 0)
        assert np.isfinite(result).all()
SIGMINER_MISSING_HOMDEL_CHANNELS = [
    "0:homdel:0-100Kb",
    "0:homdel:100Kb-1Mb",
    "0:homdel:>1Mb",
]


def reference_segments():
    return pd.DataFrame({
        "sample": ["S1"] * 7,
        "chromosome": ["chr1", "chr1", "chr2", "chr2", "chr3", "chr4", "chrX"],
        "start": [1, 125184587, 1, 1001, 1, 1, 1],
        "end": [122026460, 248956422, 1000, 2001, 100000, 1000001, 5000],
        "segVal": [3, 1, 2, 2, 0, 4, 1],
        "minor_cn": [1, 0, 0, 0, 0, 1, 0],
    })


def test_sigminer_method_s_reference_and_cn48_homdel_fix():
    segments = reference_segments()
    samples = pd.DataFrame({"sample": ["S1"], "purity": [0.8], "ploidy": [2.2]})
    result = calculate_sample_features(segments, samples).iloc[0]
    assert result["AScore"] == 5
    assert result["pLOH"] == pytest.approx(0.04305175, abs=1e-8)
    assert result["cna_burden"] == 1
    expected = [0.193014, 1.721575, 1.488838, 0, 0, 0.543959, 0, 0,
                0.565715, 0, 0, 0, 0.592226, 0, 0, 0, 0, 0.894674, 0]
    np.testing.assert_allclose(
        result[SIGNATURE_COLUMNS].to_numpy(dtype=float),
        expected,
        atol=5e-6,
        rtol=0,
    )

    signatures = pd.read_csv(REFERENCE_DATA_DIR / "CNS_TCGA.csv").set_index("channel")
    channel_map = pd.read_csv(REFERENCE_DATA_DIR / "CN48_map.csv").set_index("label1")["label2"]
    normalized = _normalize_segments(segments, "hg38")
    counts = pd.Series(
        _cn48_counts(normalized, signatures, channel_map),
        index=signatures.index,
    )
    assert counts[counts > 0].to_dict() == {
        "0:homdel:0-100Kb": 1,
        "1:LOH:>40Mb": 1,
        "2:het:0-100Kb": 2,
        "3-4:het:1Mb-10Mb": 1,
        "3-4:het:>40Mb": 1,
    }


def test_all_cn48_channels_match_sigminer_method_s_except_homdel_bug():
    channel_map = pd.read_csv(REFERENCE_DATA_DIR / "CN48_map.csv")
    chromosome_sizes = pd.read_csv(REFERENCE_DATA_DIR / "chromsize.hg38.csv")
    remaining = dict(zip(chromosome_sizes["chrom"], chromosome_sizes["size"]))
    next_start = dict.fromkeys(remaining, 1)
    length_by_bin = {
        "(-0.01,0.1]": 50_000,
        "(0.1,1]": 500_000,
        "(1,10]": 5_000_000,
        "(10,40]": 20_000_000,
        "(40,Inf]": 50_000_000,
        "(1,Inf]": 2_000_000,
    }
    copy_number_by_bin = {"del": 1, "neut": 2, "dup": 3, "quad": 5, "amp": 9}
    segments = []

    for label in channel_map["label1"]:
        copy_bin, status, length_bin = label.split(":")
        length = length_by_bin[length_bin]
        chromosome = max(
            (chrom for chrom, available in remaining.items() if available >= length),
            key=remaining.get,
        )
        start = next_start[chromosome]
        end = start + length - 1
        total_cn = 0 if status == "homdel" else copy_number_by_bin[copy_bin]
        minor_cn = 0 if status in {"homdel", "LOH"} else max(1, total_cn // 2)
        segments.append(
            {
                "sample": "all_channels",
                "chromosome": chromosome,
                "start": start,
                "end": end,
                "segVal": total_cn,
                "minor_cn": minor_cn,
            }
        )
        next_start[chromosome] = end + 2
        remaining[chromosome] -= length + 1

    normalized = _normalize_segments(pd.DataFrame(segments), "hg38")
    signatures = pd.read_csv(REFERENCE_DATA_DIR / "CNS_TCGA.csv").set_index("channel")
    channel_map = channel_map.set_index("label1")["label2"]
    counts = pd.Series(
        _cn48_counts(normalized, signatures, channel_map),
        index=signatures.index,
    )
    assert signatures.index.tolist() == SIGMINER_CN48_CHANNELS
    sigminer_expected = pd.Series(1, index=SIGMINER_CN48_CHANNELS, dtype=float)
    sigminer_expected.loc[SIGMINER_MISSING_HOMDEL_CHANNELS] = 0
    expected = sigminer_expected.copy()
    expected.loc[SIGMINER_MISSING_HOMDEL_CHANNELS] = 1

    assert len(counts) == 48
    pd.testing.assert_series_equal(counts, expected, check_names=False)
    pd.testing.assert_series_equal(
        counts.drop(index=SIGMINER_MISSING_HOMDEL_CHANNELS),
        sigminer_expected.drop(index=SIGMINER_MISSING_HOMDEL_CHANNELS),
        check_names=False,
    )
    assert (
        counts.loc[SIGMINER_MISSING_HOMDEL_CHANNELS]
        - sigminer_expected.loc[SIGMINER_MISSING_HOMDEL_CHANNELS]
    ).eq(1).all()
    feature_row = calculate_sample_features(
        pd.DataFrame(segments),
        pd.DataFrame({"sample": ["all_channels"], "ploidy": [2.0]}),
        "hg38",
    ).iloc[0]
    sigminer_exposure = [
        2.271969, 0, 4.191227, 0, 0, 0, 0, 7.120690, 9.548575, 9.267523,
        0.657568, 3.060313, 3.357139, 3.721323, 0, 4.803672, 0, 0, 0,
    ]
    np.testing.assert_allclose(
        feature_row[SIGNATURE_COLUMNS].to_numpy(dtype=float),
        sigminer_exposure,
        atol=5e-6,
        rtol=0,
    )


@pytest.mark.parametrize("build,autosome_count", [("hg19", 22), ("hg38", 22)])
def test_missing_values_and_reference_genomes(build, autosome_count):
    segments = pd.DataFrame({
        "sample": ["known", "known", "missing", "missing"],
        "chromosome": ["1", "chr1", "1", "1"],
        "start": [1, 101, 1, 101],
        "end": [100, 200, 100, 200],
        "segVal": [2, 4, 2, 4],
        "minor_cn": [0, 1, np.nan, 1],
    })
    samples = pd.DataFrame({"sample": ["known", "missing"], "purity": [0.8, 0.9], "ploidy": [np.nan, 2.5]})
    result = calculate_sample_features(segments, samples, build).set_index("sample")
    sizes = pd.read_csv(REFERENCE_DATA_DIR / f"chromsize.{build}.csv")
    genome_size = sizes.loc[sizes["chrom"].isin([f"chr{number}" for number in range(1, autosome_count + 1)]), "size"].sum()
    assert result.loc["known", "ploidy"] == 3
    assert result.loc["missing", "ploidy"] == 2.5
    assert result.loc["known", "cna_burden"] == result.loc["missing", "cna_burden"] == 0.5
    assert result.loc["known", "pLOH"] == pytest.approx(100 / genome_size)
    assert result.loc["missing", "pLOH"] == 0
    assert result.loc["missing", SIGNATURE_COLUMNS].sum() == pytest.approx(1, abs=2e-5)
    assert result.loc["known", SIGNATURE_COLUMNS].sum() == pytest.approx(2, abs=2e-5)
    assert samples["ploidy"].isna().iloc[0]


def test_missing_minor_cn_only_excludes_unclassifiable_segments():
    segments = pd.DataFrame({
        "sample": ["S1"] * 3,
        "chromosome": ["chr1", "chr1", "chr2"],
        "start": [1, 20001, 1],
        "end": [20000, 40000, 100000],
        "segVal": [2, 2, 3],
        "minor_cn": [np.nan, 0, 1],
    })
    result = calculate_sample_features(
        segments,
        pd.DataFrame({"sample": ["S1"], "ploidy": [2]}),
        "hg38",
    ).iloc[0]
    sizes = pd.read_csv(REFERENCE_DATA_DIR / "chromsize.hg38.csv")
    genome_size = sizes.loc[sizes["chrom"].isin([f"chr{number}" for number in range(1, 23)]), "size"].sum()
    assert result["pLOH"] == pytest.approx(20000 / genome_size)
    assert result[SIGNATURE_COLUMNS].sum() == pytest.approx(2, abs=2e-5)


def test_all_missing_autosomal_minor_cn_remains_unknown():
    segments = pd.DataFrame({
        "sample": ["S1", "S1"],
        "chromosome": ["chr1", "chr2"],
        "start": [1, 1],
        "end": [20000, 30000],
        "segVal": [2, 3],
        "minor_cn": [np.nan, np.nan],
    })
    result = calculate_sample_features(
        segments, pd.DataFrame({"sample": ["S1"], "ploidy": [2]}), "hg38"
    ).iloc[0]
    assert pd.isna(result["pLOH"])
    assert result[SIGNATURE_COLUMNS].isna().all()
    assert result["cna_burden"] == 0.6


def test_missing_autosomal_minor_cn_is_not_replaced_by_sex_chromosome_signatures():
    segments = pd.DataFrame({
        "sample": ["S1", "S1", "S1"],
        "chromosome": ["chr1", "chr2", "chrX"],
        "start": [1, 1, 1],
        "end": [20000, 30000, 40000],
        "segVal": [2, 3, 2],
        "minor_cn": [np.nan, np.nan, 1],
    })
    result = calculate_sample_features(
        segments, pd.DataFrame({"sample": ["S1"], "ploidy": [2]}), "hg38"
    ).iloc[0]
    assert pd.isna(result["pLOH"])
    assert result[SIGNATURE_COLUMNS].isna().all()


@pytest.mark.parametrize("purity,ploidy", [
    (1.1, 2), (-0.1, 2), (np.inf, 2), (np.nan, 2), (0.8, 0), (0.8, -2), (0.8, np.inf),
])
def test_invalid_sample_parameters_are_rejected(purity, ploidy):
    segments = pd.DataFrame({
        "sample": ["S1"], "chromosome": ["chr1"], "start": [1],
        "end": [100], "segVal": [2], "minor_cn": [1],
    })
    with pytest.raises(ValueError, match="Purity|Ploidy"):
        calculate_sample_features(
            segments, pd.DataFrame({"sample": ["S1"], "purity": [purity], "ploidy": [ploidy]}), "hg38"
        )


@pytest.mark.parametrize("build", ["hg19", "hg38"])
def test_chromosome_arm_crossing_matches_sigminer_default(build):
    sizes = pd.read_csv(REFERENCE_DATA_DIR / f"chromsize.{build}.csv").set_index("chrom")
    centromeres = pd.read_csv(REFERENCE_DATA_DIR / f"centromeres.{build}.csv").set_index("chrom")
    segments = pd.DataFrame({
        "sample": ["S1", "S1"], "chromosome": ["chr1", "chr13"],
        "start": [1, 1],
        "end": [sizes.loc["chr1", "size"], centromeres.loc["chr13", "left.base"]],
        "segVal": [3, 3], "minor_cn": [1, 1],
    })
    result = calculate_sample_features(
        segments,
        pd.DataFrame({"sample": ["S1"], "ploidy": [2]}),
        build,
    )
    assert result.loc[0, "AScore"] == 3


def test_aneuploidy_score_matches_sigminer_across_all_autosome_arm_shapes():
    sizes = pd.read_csv(REFERENCE_DATA_DIR / "chromsize.hg38.csv").set_index("chrom")
    centromeres = pd.read_csv(REFERENCE_DATA_DIR / "centromeres.hg38.csv").set_index("chrom")
    segments = []
    for chromosome_number in range(1, 23):
        chromosome = f"chr{chromosome_number}"
        size = int(sizes.loc[chromosome, "size"])
        p_end = int(centromeres.loc[chromosome, "left.base"])
        q_start = int(centromeres.loc[chromosome, "right.base"])
        pattern = (chromosome_number - 1) % 5
        if pattern == 0:
            start, end = 1, max(1, p_end // 2)
        elif pattern == 1:
            start, end = 1, p_end
        elif pattern == 2:
            start, end = 1, size
        elif pattern == 3:
            start, end = q_start, size
        else:
            start, end = max(1, p_end - 5_000_000), min(size, q_start + 5_000_000)
        total_cn = [0, 1, 2, 3, 4][pattern]
        segments.append(
            {
                "sample": "arms",
                "chromosome": chromosome,
                "start": start,
                "end": end,
                "segVal": total_cn,
                "minor_cn": 0 if total_cn < 2 else 1,
            }
        )

    result = calculate_sample_features(
        pd.DataFrame(segments),
        pd.DataFrame({"sample": ["arms"], "ploidy": [2.2]}),
        "hg38",
    )
    assert result.loc[0, "AScore"] == 14


def test_aneuploidy_score_matches_sigminer_for_each_autosome_arm():
    sizes = pd.read_csv(REFERENCE_DATA_DIR / "chromsize.hg38.csv").set_index("chrom")
    centromeres = pd.read_csv(REFERENCE_DATA_DIR / "centromeres.hg38.csv").set_index("chrom")
    segments = []
    samples = []
    for chromosome_number in range(1, 23):
        chromosome = f"chr{chromosome_number}"
        sample = f"{chromosome}_p"
        segments.append({
            "sample": sample,
            "chromosome": chromosome,
            "start": 1,
            "end": int(centromeres.loc[chromosome, "left.base"]),
            "segVal": 3,
            "minor_cn": 1,
        })
        samples.append({"sample": sample, "ploidy": 2.2})
        sample = f"{chromosome}_q"
        segments.append({
            "sample": sample,
            "chromosome": chromosome,
            "start": int(centromeres.loc[chromosome, "right.base"]),
            "end": int(sizes.loc[chromosome, "size"]),
            "segVal": 3,
            "minor_cn": 1,
        })
        samples.append({"sample": sample, "ploidy": 2.2})

    result = calculate_sample_features(
        pd.DataFrame(segments),
        pd.DataFrame(samples),
        "hg38",
    ).set_index("sample")
    assert len(result) == 44
    assert result["AScore"].eq(1).all()


def test_cn48_loh_threshold_matches_sigminer():
    segments = pd.DataFrame({
        "sample": ["S1"] * 3,
        "chromosome": ["chr1"] * 3,
        "start": [1, 3001, 15001],
        "end": [2000, 13000, 25001],
        "segVal": [2, 2, 2],
        "minor_cn": [0, 0, 0],
    })
    normalized = _normalize_segments(segments, "hg38")
    signatures = pd.read_csv(REFERENCE_DATA_DIR / "CNS_TCGA.csv").set_index("channel")
    channel_map = pd.read_csv(REFERENCE_DATA_DIR / "CN48_map.csv").set_index("label1")["label2"]
    counts = pd.Series(
        _cn48_counts(normalized, signatures, channel_map),
        index=signatures.index,
    )
    assert counts["2:het:0-100Kb"] == 2
    assert counts["2:LOH:0-100Kb"] == 1


def test_copy_number_is_capped_at_sigminer_default():
    segments = pd.DataFrame({
        "sample": ["S1"],
        "chromosome": ["chr1"],
        "start": [1],
        "end": [100],
        "segVal": [25],
        "minor_cn": [1],
    })
    normalized = _normalize_segments(segments, "hg38")
    assert normalized.loc[0, "segVal"] == 20


def test_ploh_uses_raw_allele_segments_not_sigminer_averaged_minor_cn():
    segments = pd.DataFrame({
        "sample": ["S1", "S1"],
        "chromosome": ["chr1", "chr1"],
        "start": [1, 20001],
        "end": [20000, 40000],
        "segVal": [2, 2],
        "minor_cn": [0, 1],
    })
    samples = pd.DataFrame({"sample": ["S1"], "ploidy": [2]})
    result = calculate_sample_features(segments, samples, "hg38").iloc[0]
    sizes = pd.read_csv(REFERENCE_DATA_DIR / "chromsize.hg38.csv")
    genome_size = sizes.loc[sizes["chrom"].isin([f"chr{number}" for number in range(1, 23)]), "size"].sum()
    assert result["pLOH"] == pytest.approx(20000 / genome_size)
    normalized = _normalize_segments(segments, "hg38")
    signatures = pd.read_csv(REFERENCE_DATA_DIR / "CNS_TCGA.csv").set_index("channel")
    channel_map = pd.read_csv(REFERENCE_DATA_DIR / "CN48_map.csv").set_index("label1")["label2"]
    counts = pd.Series(_cn48_counts(normalized, signatures, channel_map), index=signatures.index)
    assert counts["2:LOH:0-100Kb"] == 1
    assert counts["2:het:0-100Kb"] == 1


def test_duplicate_samples_and_existing_features_rejected():
    segments = reference_segments()
    with pytest.raises(ValueError, match="one row per sample"):
        calculate_sample_features(segments, pd.DataFrame({"sample": ["S1", "S1"], "ploidy": [2, 2]}))
    with pytest.raises(ValueError, match="already contain"):
        calculate_sample_features(segments, pd.DataFrame({"sample": ["S1"], "ploidy": [2], "AScore": [1]}))


def test_sex_chromosomes_and_missing_segments():
    segments = pd.DataFrame({"sample": ["sex"], "chromosome": ["X"], "start": [1], "end": [2000], "segVal": [2], "minor_cn": [1]})
    samples = pd.DataFrame({"sample": ["sex", "empty"], "ploidy": [2, np.nan]})
    result = calculate_sample_features(segments, samples).set_index("sample")
    assert result.loc["sex", SIGNATURE_COLUMNS].sum() == pytest.approx(1, abs=1e-5)
    assert pd.isna(result.loc["sex", "pLOH"])
    assert pd.isna(result.loc["sex", "AScore"])
    assert result.loc["empty", ["ploidy", "AScore", "pLOH", "cna_burden", *SIGNATURE_COLUMNS]].isna().all()
