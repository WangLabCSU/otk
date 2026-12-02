"""Calculate sample-level copy-number features used by GCAP and OTK."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize


REFERENCE_DATA_DIR = Path(__file__).resolve().parent / "reference_data"
GENOME_BUILDS = ("hg19", "hg38")
SIGNATURE_COLUMNS = [f"CN{index}" for index in range(1, 20)]


def _normalize_segments(region_features: pd.DataFrame, gene_build: str) -> pd.DataFrame:
	"""Prepare segments using sigminer's chromosome and copy-number conventions."""
	if gene_build not in GENOME_BUILDS:
		raise ValueError(f"Unsupported gene_build: {gene_build}")
	required = {"sample", "chromosome", "start", "end", "segVal", "minor_cn"}
	missing = required.difference(region_features.columns)
	if missing:
		raise ValueError("Missing region feature columns: " + ", ".join(sorted(missing)))
	segments = region_features.loc[:, ["sample", "chromosome", "start", "end", "segVal", "minor_cn"]].copy()
	if segments["sample"].isna().any() or segments["chromosome"].isna().any():
		raise ValueError("Segments must have nonmissing sample and chromosome identifiers")
	segments["sample"] = segments["sample"].astype(str)
	chromosomes = segments["chromosome"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
	chromosomes = chromosomes.str.replace(r"^chr", "", case=False, regex=True).str.upper()
	chromosomes = chromosomes.replace({"23": "X", "24": "Y"})
	segments["chromosome"] = "chr" + chromosomes
	for column in ("start", "end", "segVal", "minor_cn"):
		segments[column] = pd.to_numeric(segments[column], errors="raise")
	valid_chromosomes = [f"chr{number}" for number in range(1, 23)] + ["chrX", "chrY"]
	segments = segments.loc[segments["chromosome"].isin(valid_chromosomes) & segments["segVal"].notna()].copy()
	if segments[["start", "end"]].isna().any().any() or (segments["start"] > segments["end"]).any():
		raise ValueError("Segments must have valid start and end coordinates")
	segments["segVal"] = segments["segVal"].clip(upper=10000).round()
	segments["length"] = segments["end"] - segments["start"] + 1
	return segments


def _ploidy_and_burden(segments: pd.DataFrame, samples: pd.DataFrame, gene_build: str) -> pd.DataFrame:
	"""Fill missing ploidy and calculate GCAP's called-genome CNA burden."""
	result = samples.copy()
	if "sample" not in result.columns or "ploidy" not in result.columns:
		raise ValueError("Sample features must contain sample and ploidy columns")
	if result["sample"].isna().any():
		raise ValueError("Sample features contain missing sample identifiers")
	result["sample"] = result["sample"].astype(str)
	if result["sample"].duplicated().any():
		raise ValueError("Sample features must contain one row per sample")
	result["ploidy"] = pd.to_numeric(result["ploidy"], errors="raise")

	weighted = segments.assign(weighted_cn=segments["segVal"] * segments["length"])
	grouped = weighted.groupby("sample", sort=False)[["weighted_cn", "length"]].sum()
	estimated = (grouped["weighted_cn"] / grouped["length"]).round(2)
	result["ploidy"] = result["ploidy"].fillna(result["sample"].map(estimated))

	autosomes = [f"chr{number}" for number in range(1, 23)]
	autosomal = segments.loc[segments["chromosome"].isin(autosomes)].copy()
	autosomal["altered_length"] = autosomal["length"].where(autosomal["segVal"] != 2, 0)
	burden = autosomal.groupby("sample", sort=False)[["length", "altered_length"]].sum()
	burden = (burden["altered_length"] / burden["length"]).round(3)
	result["cna_burden"] = result["sample"].map(burden)
	return result


def _aneuploidy_score(segments: pd.DataFrame, samples: pd.DataFrame, gene_build: str) -> pd.Series:
	centromeres = pd.read_csv(REFERENCE_DATA_DIR / f"centromeres.{gene_build}.csv")
	sizes = pd.read_csv(REFERENCE_DATA_DIR / f"chromsize.{gene_build}.csv")
	arms = centromeres.merge(sizes, on="chrom", validate="one_to_one")
	segments = segments.loc[segments["chromosome"].str.fullmatch(r"chr(?:[1-9]|1[0-9]|2[0-2])")]
	annotated = segments.merge(arms, left_on="chromosome", right_on="chrom", validate="many_to_one")
	annotated = annotated.merge(samples[["sample", "ploidy"]], on="sample", how="left", validate="many_to_one")
	start, end = annotated["start"], annotated["end"]
	p_end, q_start, size = annotated["left.base"], annotated["right.base"], annotated["size"]
	flags = np.select(
		[(end <= p_end) & (start >= 1), (end <= size) & (start >= q_start),
		 (start >= 1) & (start <= p_end) & (end >= q_start) & (end <= size),
		 (start < p_end) & (end < q_start), (start > p_end) & (start < q_start) & (end > q_start)],
		[1, 2, 3, 4, 5], default=6,
	)
	annotated["fraction"] = np.select(
		[flags == 1, flags == 2, flags == 3, flags == 4, flags == 5],
		[annotated["length"] / p_end, annotated["length"] / (size - q_start + 1),
		 2 * annotated["length"] / size, (annotated["length"] - (end - p_end)) / p_end,
		 (annotated["length"] - (start - q_start)) / (size - q_start + 1)],
		default=2 * annotated["length"] / size,
	)
	annotated["arm"] = np.select([np.isin(flags, [1, 4]), np.isin(flags, [2, 5])], ["p", "q"], default="pq")
	annotated = annotated.loc[~((annotated["arm"] == "pq") & (annotated["fraction"].round(2) < 1))].copy()
	spanning = annotated.loc[annotated["arm"] == "pq"].copy()
	spanning["fraction"] /= 2
	short = spanning.assign(arm="p")
	long = spanning.assign(arm="q")
	annotated = pd.concat([annotated.loc[annotated["arm"] != "pq"], short, long], ignore_index=True)
	annotated = annotated.loc[~(annotated["chromosome"].isin(["chr13", "chr14", "chr15", "chr21", "chr22"]) & (annotated["arm"] == "p"))].copy()
	annotated["weighted_cn"] = annotated["segVal"] * annotated["fraction"]
	grouped = annotated.groupby(["sample", "chromosome", "arm"], sort=False).agg(weighted_cn=("weighted_cn", "sum"), ploidy=("ploidy", "first"))
	grouped["flag"] = (grouped["weighted_cn"] - grouped["ploidy"]).round().clip(-1, 1).abs()
	return grouped.groupby(level="sample")["flag"].sum(min_count=1)


def _cn48_counts(sample_segments: pd.DataFrame, signatures: pd.DataFrame, channel_map: pd.Series) -> np.ndarray:
	minor = np.minimum(sample_segments["minor_cn"], sample_segments["segVal"] - sample_segments["minor_cn"])
	loh = (sample_segments["segVal"] >= 1) & (minor == 0) & (sample_segments["length"] > 1000)
	loh &= ~sample_segments["chromosome"].isin(["chrX", "chrY"])
	status = np.where(sample_segments["segVal"] == 0, "homdel", np.where(loh, "LOH", "het"))
	cn_bins = pd.cut(sample_segments["segVal"], [-0.5, 1.5, 2.5, 4.5, 8.5, np.inf], labels=["del", "neut", "dup", "quad", "amp"])
	lengths = sample_segments["length"] / 1e6
	length_bin = np.select([lengths <= 0.1, lengths <= 1, lengths <= 10, lengths <= 40], ["(-0.01,0.1]", "(0.1,1]", "(1,10]", "(10,40]"], default="(40,Inf]")
	length_bin = np.where((status == "homdel") & (lengths > 1), "(1,Inf]", length_bin)
	labels = cn_bins.astype(object).astype(str) + ":" + status + ":" + length_bin
	channels = pd.Series(labels).map(channel_map)
	return channels.value_counts().reindex(signatures.index, fill_value=0).to_numpy(dtype=float)


def _loh_and_signatures(segments: pd.DataFrame, gene_build: str) -> pd.DataFrame:
	sizes = pd.read_csv(REFERENCE_DATA_DIR / f"chromsize.{gene_build}.csv")
	autosomes = [f"chr{number}" for number in range(1, 23)]
	genome_size = sizes.loc[sizes["chrom"].isin(autosomes), "size"].sum()
	channel_map = pd.read_csv(REFERENCE_DATA_DIR / "CN48_map.csv").set_index("label1")["label2"]
	signatures = pd.read_csv(REFERENCE_DATA_DIR / "CNS_TCGA.csv").set_index("channel").loc[:, SIGNATURE_COLUMNS]
	signatures = signatures.div(signatures.sum(axis=0), axis=1)
	matrix = signatures.to_numpy(dtype=float)
	results = []
	for sample, sample_segments in segments.groupby("sample", sort=False):
		autosomal = sample_segments.loc[~sample_segments["chromosome"].isin(["chrX", "chrY"])].copy()
		row = {"sample": sample, "pLOH": np.nan, **{column: np.nan for column in SIGNATURE_COLUMNS}}
		if sample_segments["minor_cn"].isna().all() or autosomal["minor_cn"].isna().any():
			results.append(row)
			continue
		if not autosomal.empty:
			minor = np.minimum(autosomal["minor_cn"], autosomal["segVal"] - autosomal["minor_cn"])
			row["pLOH"] = autosomal.loc[(autosomal["segVal"] >= 1) & (minor == 0), "length"].sum() / genome_size

		counts = _cn48_counts(sample_segments, signatures, channel_map)
		total = counts.sum()
		if total:
			target = counts / total
			def objective(exposure):
				residual = matrix @ exposure - target
				return 0.5 * residual @ residual
			def gradient(exposure):
				return matrix.T @ (matrix @ exposure - target)
			fit = minimize(objective, np.full(len(SIGNATURE_COLUMNS), 1 / len(SIGNATURE_COLUMNS)), jac=gradient,
				method="SLSQP", bounds=[(0, None)] * len(SIGNATURE_COLUMNS),
				constraints={"type": "eq", "fun": lambda exposure: exposure.sum() - 1, "jac": lambda exposure: np.ones_like(exposure)},
				options={"ftol": 1e-12, "maxiter": 1000})
			if not fit.success:
				raise RuntimeError(f"CN signature fitting failed for sample {sample}: {fit.message}")
			exposure = np.clip(fit.x, 0, None)
			exposure = np.round(exposure / exposure.sum() * total, 6)
			row.update(dict(zip(SIGNATURE_COLUMNS, exposure)))
		else:
			row.update(dict.fromkeys(SIGNATURE_COLUMNS, 0.0))
		results.append(row)
	return pd.DataFrame(results, columns=["sample", "pLOH", *SIGNATURE_COLUMNS])


def calculate_sample_features(region_features: pd.DataFrame, sample_features: pd.DataFrame, gene_build: str = "hg38") -> pd.DataFrame:
	"""Add GCAP-style sample features without modifying the input tables.

	Samples with missing autosomal minor copy number have unknown pLOH and
	CN signature activities; other sample-level features are still calculated.
	"""
	new_columns = {"AScore", "pLOH", "cna_burden", *SIGNATURE_COLUMNS}
	conflicts = new_columns.intersection(sample_features.columns)
	if conflicts:
		raise ValueError("Sample features already contain calculated columns: " + ", ".join(sorted(conflicts)))
	segments = _normalize_segments(region_features, gene_build)
	result = _ploidy_and_burden(segments, sample_features, gene_build)
	result["AScore"] = result["sample"].map(_aneuploidy_score(segments, result, gene_build))
	return result.merge(_loh_and_signatures(segments, gene_build), on="sample", how="left", validate="one_to_one", sort=False)