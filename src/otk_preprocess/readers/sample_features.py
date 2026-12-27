"""Calculate sample-level copy-number features used by GCAP and OTK."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

REFERENCE_DATA_DIR = Path(__file__).resolve().parent / "reference_data"
GENOME_BUILDS = ("hg19", "hg38")
SIGNATURE_COLUMNS = [f"CN{index}" for index in range(1, 20)]
CN48_LOH_MIN_LENGTH = 10_000
CN_SIGNATURE_KKT_TOLERANCE = 1e-7


def normalize_chromosomes(chromosomes: pd.Series, source: str) -> pd.Series:
	"""Normalize supported chromosome spellings to the chr1/chrX convention."""
	if chromosomes.isna().any():
		raise ValueError(f"{source} contains missing chromosome values")
	values = chromosomes.astype(str).str.strip()
	if values.eq("").any():
		raise ValueError(f"{source} contains empty chromosome values")
	values = values.str.replace(r"\.0$", "", regex=True)
	values = values.str.replace(r"^chr", "", case=False, regex=True).str.upper()
	return "chr" + values.replace({"23": "X", "24": "Y"})


def _fit_cn_signatures(counts: np.ndarray, matrix: np.ndarray) -> np.ndarray:
	"""Fit nonnegative sum-to-one exposures and verify the convex optimum."""
	total = counts.sum()
	if total <= 0:
		return np.zeros(matrix.shape[1], dtype=float)
	target = counts / total
	gram = matrix.T @ matrix
	linear = matrix.T @ target

	def objective(exposure):
		residual = matrix @ exposure - target
		return 0.5 * residual @ residual

	def gradient(exposure):
		return gram @ exposure - linear

	fit = minimize(
		objective,
		np.full(matrix.shape[1], 1 / matrix.shape[1]),
		jac=gradient,
		method="SLSQP",
		bounds=[(0, None)] * matrix.shape[1],
		constraints={
			"type": "eq",
			"fun": lambda exposure: exposure.sum() - 1,
			"jac": lambda exposure: np.ones_like(exposure),
		},
		options={"ftol": 1e-16, "maxiter": 1000},
	)
	if not np.isfinite(fit.x).all():
		raise RuntimeError(f"CN signature fitting failed: {fit.message}")
	exposure = np.clip(fit.x, 0, None)
	if exposure.sum() <= 0:
		raise RuntimeError("CN signature fitting returned no positive exposure")
	exposure /= exposure.sum()
	reduced_gradient = gradient(exposure)
	optimality_gap = float(reduced_gradient @ exposure - reduced_gradient.min())
	if optimality_gap > CN_SIGNATURE_KKT_TOLERANCE:
		raise RuntimeError(
			f"CN signature fitting did not satisfy the optimality conditions: gap={optimality_gap:.3g}"
		)
	return exposure * total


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
	segments["chromosome"] = normalize_chromosomes(segments["chromosome"], "Segments")
	for column in ("start", "end", "segVal", "minor_cn"):
		segments[column] = pd.to_numeric(segments[column], errors="raise")
	valid_chromosomes = [f"chr{number}" for number in range(1, 23)] + ["chrX", "chrY"]
	segments = segments.loc[segments["chromosome"].isin(valid_chromosomes) & segments["segVal"].notna()].copy()
	numeric_values = segments[["start", "end", "segVal"]].to_numpy(dtype=float)
	if not np.isfinite(numeric_values).all():
		raise ValueError("Segments must have finite coordinates and total copy-number values")
	minor_values = segments["minor_cn"].dropna().to_numpy(dtype=float)
	if not np.isfinite(minor_values).all():
		raise ValueError("Minor copy-number values must be finite or missing")
	if (
		(segments["start"] < 1).any()
		or (segments["end"] < segments["start"]).any()
		or (segments["start"] % 1 != 0).any()
		or (segments["end"] % 1 != 0).any()
		or (segments["segVal"] < 0).any()
	):
		raise ValueError("Segments must have 1-based integer coordinates and nonnegative copy numbers")
	sizes = pd.read_csv(REFERENCE_DATA_DIR / f"chromsize.{gene_build}.csv").set_index("chrom")["size"]
	chromosome_size = segments["chromosome"].map(sizes)
	if (segments["end"] > chromosome_size).any():
		raise ValueError(f"Segment coordinates exceed chromosome sizes for {gene_build}")
	segments["segVal"] = segments["segVal"].clip(upper=20).round()
	if ((segments["minor_cn"] < 0) | (segments["minor_cn"] > segments["segVal"])).any():
		raise ValueError("Minor copy-number values must be between zero and total copy number")
	segments = segments.sort_values(
		["sample", "chromosome", "start", "end"], kind="mergesort"
	).reset_index(drop=True)
	previous_end = segments.groupby(["sample", "chromosome"], sort=False)["end"].cummax()
	previous_end = previous_end.groupby(
		[segments["sample"], segments["chromosome"]], sort=False
	).shift()
	overlaps = segments["start"] <= previous_end
	if overlaps.any():
		examples = segments.loc[overlaps, ["sample", "chromosome", "start", "end"]].head(5)
		raise ValueError(
			"Overlapping copy-number segments are not valid for sample-level features: "
			+ repr(examples.to_dict("records"))
		)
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
	if "purity" in result:
		result["purity"] = pd.to_numeric(result["purity"], errors="raise")
		if result["purity"].isna().any() or not np.isfinite(result["purity"].to_numpy(dtype=float)).all():
			raise ValueError("Purity values must be finite and nonmissing")
		if not result["purity"].between(0, 1).all():
			raise ValueError("Purity values must be between zero and one")
	nonmissing_ploidy = result["ploidy"].dropna().to_numpy(dtype=float)
	if not np.isfinite(nonmissing_ploidy).all() or (nonmissing_ploidy <= 0).any():
		raise ValueError("Ploidy values must be finite and greater than zero when supplied")

	weighted = segments.assign(weighted_cn=segments["segVal"] * segments["length"])
	grouped = weighted.groupby("sample", sort=False)[["weighted_cn", "length"]].sum()
	estimated = (grouped["weighted_cn"] / grouped["length"]).round(2)
	result["ploidy"] = result["ploidy"].fillna(result["sample"].map(estimated))
	if not np.isfinite(estimated.dropna().to_numpy(dtype=float)).all():
		raise ValueError("Estimated ploidy values must be finite")
	if (estimated.dropna() <= 0).any():
		raise ValueError("Estimated ploidy values must be greater than zero")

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
	annotated["weighted_cn"] = annotated["segVal"] * annotated["fraction"]
	grouped = annotated.groupby(["sample", "chromosome", "arm"], sort=False).agg(weighted_cn=("weighted_cn", "sum"), ploidy=("ploidy", "first"))
	grouped["flag"] = (grouped["weighted_cn"] - grouped["ploidy"]).round().clip(-1, 1).abs()
	return grouped.groupby(level="sample")["flag"].sum(min_count=1)


def _cn48_counts(sample_segments: pd.DataFrame, signatures: pd.DataFrame, channel_map: pd.Series) -> np.ndarray:
	if "loh" in sample_segments:
		loh = sample_segments["loh"]
	else:
		minor = np.minimum(sample_segments["minor_cn"], sample_segments["segVal"] - sample_segments["minor_cn"])
		loh = (sample_segments["segVal"] >= 1) & (minor == 0) & (sample_segments["length"] > CN48_LOH_MIN_LENGTH)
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
		classifiable_autosomal = autosomal["minor_cn"].notna() | autosomal["segVal"].eq(0)
		if not autosomal.empty and classifiable_autosomal.any():
			minor = np.minimum(autosomal["minor_cn"], autosomal["segVal"] - autosomal["minor_cn"])
			row["pLOH"] = autosomal.loc[(autosomal["segVal"] >= 1) & (minor == 0), "length"].sum() / genome_size

		classifiable = (
			sample_segments["minor_cn"].notna()
			| sample_segments["segVal"].eq(0)
			| sample_segments["chromosome"].isin(["chrX", "chrY"])
		)
		if not autosomal.empty and not classifiable_autosomal.any():
			pass
		else:
			counts = _cn48_counts(sample_segments.loc[classifiable], signatures, channel_map)
			total = counts.sum()
			if total:
				exposure = _fit_cn_signatures(counts, matrix)
				row.update(dict(zip(SIGNATURE_COLUMNS, exposure)))
			else:
				row.update(dict.fromkeys(SIGNATURE_COLUMNS, 0.0))
		results.append(row)
	return pd.DataFrame(results, columns=["sample", "pLOH", *SIGNATURE_COLUMNS])


def calculate_sample_features(region_features: pd.DataFrame, sample_features: pd.DataFrame, gene_build: str = "hg38") -> pd.DataFrame:
	"""Add GCAP-style sample features without modifying the input tables.

	Segments with missing autosomal minor copy number are excluded from LOH
	classification. If every autosomal segment is unclassifiable, pLOH and CN
	signature activities remain missing instead of being reported as measured zeros.
	"""
	new_columns = {"AScore", "pLOH", "cna_burden", *SIGNATURE_COLUMNS}
	conflicts = new_columns.intersection(sample_features.columns)
	if conflicts:
		raise ValueError("Sample features already contain calculated columns: " + ", ".join(sorted(conflicts)))
	segments = _normalize_segments(region_features, gene_build)
	result = _ploidy_and_burden(segments, sample_features, gene_build)
	result["AScore"] = result["sample"].map(_aneuploidy_score(segments, result, gene_build))
	return result.merge(_loh_and_signatures(segments, gene_build), on="sample", how="left", validate="one_to_one", sort=False)
