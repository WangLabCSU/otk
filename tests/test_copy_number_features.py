import numpy as np
import pandas as pd
import pytest

from otk_preprocess.readers.sample_features import (
    REFERENCE_DATA_DIR,
    SIGNATURE_COLUMNS,
    _cn48_counts,
    _normalize_segments,
    calculate_sample_features,
)


def reference_segments():
    return pd.DataFrame({
        "sample": ["S1"] * 7,
        "chromosome": ["chr1", "chr1", "chr2", "chr2", "chr3", "chr4", "chrX"],
        "start": [1, 125184587, 1, 1001, 1, 1, 1],
        "end": [122026460, 248956422, 1000, 2001, 100000, 1000001, 5000],
        "segVal": [3, 1, 2, 2, 0, 4, 1],
        "minor_cn": [1, 0, 0, 0, 0, 1, 0],
    })


def test_sigminer_reference_and_cn48_boundaries():
    segments = reference_segments()
    samples = pd.DataFrame({"sample": ["S1"], "purity": [0.8], "ploidy": [2.2]})
    result = calculate_sample_features(segments, samples).iloc[0]
    assert result["AScore"] == 5
    assert result["pLOH"] == pytest.approx(0.04305175, abs=1e-8)
    assert result["cna_burden"] == 1
    expected = [0.215791, 1.859234, 1.150758, 0, 0, 0.736590, 0, 0.083815,
                0.630413, 0, 0, 0, 0.481716, 0, 0, 0, 0, 0.841682, 0]
    np.testing.assert_allclose(result[SIGNATURE_COLUMNS].to_numpy(dtype=float), expected, atol=2e-5)

    signatures = pd.read_csv(REFERENCE_DATA_DIR / "CNS_TCGA.csv").set_index("channel")
    channel_map = pd.read_csv(REFERENCE_DATA_DIR / "CN48_map.csv").set_index("label1")["label2"]
    counts = pd.Series(_cn48_counts(_normalize_segments(segments, "hg38"), signatures, channel_map), index=signatures.index)
    assert counts[counts > 0].to_dict() == {
        "0:homdel:0-100Kb": 1,
        "1:LOH:>40Mb": 1,
        "2:LOH:0-100Kb": 1,
        "2:het:0-100Kb": 1,
        "3-4:het:1Mb-10Mb": 1,
        "3-4:het:>40Mb": 1,
    }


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
    assert np.isnan(result.loc["missing", "pLOH"])
    assert result.loc["missing", SIGNATURE_COLUMNS].isna().all()
    assert result.loc["known", SIGNATURE_COLUMNS].sum() == pytest.approx(2, abs=2e-5)
    assert samples["ploidy"].isna().iloc[0]


def test_chromosome_arm_crossing_and_blacklist():
    sizes = pd.read_csv(REFERENCE_DATA_DIR / "chromsize.hg38.csv").set_index("chrom")
    centromeres = pd.read_csv(REFERENCE_DATA_DIR / "centromeres.hg38.csv").set_index("chrom")
    segments = pd.DataFrame({
        "sample": ["S1", "S1"], "chromosome": ["chr1", "chr13"],
        "start": [1, 1],
        "end": [sizes.loc["chr1", "size"], centromeres.loc["chr13", "left.base"]],
        "segVal": [3, 3], "minor_cn": [1, 1],
    })
    result = calculate_sample_features(segments, pd.DataFrame({"sample": ["S1"], "ploidy": [2]}))
    assert result.loc[0, "AScore"] == 2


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