import numpy as np
import pandas as pd
import pytest

from otk_preprocess.annotation.gene_annotation import (
    _collapse_regions_to_genes,
    _load_reference_tables,
)


def test_overlapping_segments_choose_one_complete_original_record():
    genes = pd.DataFrame({
        "chrom": ["chr1", "chr1"], "start": [100, 300],
        "end": [199, 399], "gene_id": ["G1", "G2"],
    })
    segments = pd.DataFrame([
        ("S1", "1", 100, 149, 10, 4),  # Less coverage, despite higher copy number.
        ("S1", "1", 100, 199, 3, 1),
        ("S1", "1", 100, 199, 5, 2),
        ("S1", "1", 100, 199, 5, 3),  # Same priority: first match is kept.
        ("S1", "1", 300, 399, 4, 1),
        ("S1", "1", 300, 399, 4, 1),  # Identical record.
        ("S2", "1", 100, 199, 2, 0),
        ("S3", "1", 100, 199, np.nan, np.nan),
        ("S3", "1", 100, 199, 2, 1),
    ], columns=["sample", "chromosome", "start", "end", "segVal", "minor_cn"])

    with pytest.warns(UserWarning, match=r"3 sample/gene pairs"):
        result = _collapse_regions_to_genes(segments, genes, 0.5)

    assert not result.duplicated(["sample", "gene_id"]).any()
    result = result.set_index(["sample", "gene_id"])
    assert result.loc[("S1", "G1"), ["segVal", "minor_cn", "intersect_ratio"]].tolist() == [5, 2, 1]
    assert result.loc[("S1", "G2"), ["segVal", "minor_cn"]].tolist() == [4, 1]
    assert result.loc[("S2", "G1"), "segVal"] == 2
    assert result.loc[("S3", "G1"), "segVal"] == 2


def test_mouse_reference_is_rejected():
    with pytest.raises(ValueError, match="Unsupported gene_build"):
        _load_reference_tables("mm10")
