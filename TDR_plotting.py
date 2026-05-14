"""Compute and plot the differential S11 magnitude from two Excel sheets.

Usage:
	python TDR_plotting.py --file-a path/to/a.xlsx --file-b path/to/b.xlsx

Optional:
	--column S11_Magnitude
	--output-prefix s11_diff
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_FREQ_START_HZ = 1_000.0
DEFAULT_FREQ_STOP_HZ = 5_000_000.0
DEFAULT_INPUT_DIR = BASE_DIR / "input"
DEFAULT_OUTPUT_DIR = BASE_DIR / "output"


def parse_datetime_from_stem(stem: str) -> datetime | None:
	"""Parse datetime tokens like 25APR26 and 15.10 from a filename stem."""
	date_match = re.search(r"\b(\d{1,2}[A-Za-z]{3}\d{2})\b", stem)
	time_match = re.search(r"\b(\d{1,2}[.:_-]\d{2})\b", stem)
	if not date_match:
		return None

	date_token = date_match.group(1).upper()
	time_token = time_match.group(1) if time_match else "00:00"
	time_token = re.sub(r"[._-]", ":", time_token)

	try:
		return datetime.strptime(f"{date_token} {time_token}", "%d%b%y %H:%M")
	except ValueError:
		return None


def discover_latest_input_pair(
	input_dir: Path,
	with_keyword: str,
	without_keyword: str,
) -> tuple[Path, Path]:
	"""Auto-find latest gel and coin balloon data files from an input directory."""
	if not input_dir.exists() or not input_dir.is_dir():
		raise FileNotFoundError(
			f"Input folder not found: {input_dir.resolve()}. "
			"Create it and add your Excel files, or pass --file-a and --file-b directly."
		)

	data_files: list[Path] = []
	for pattern in ("*.xlsx", "*.xls", "*.xlsm", "*.csv"):
		data_files.extend(input_dir.rglob(pattern))

	if not data_files:
		raise FileNotFoundError(
			f"No data files (.xlsx/.xls/.xlsm/.csv) found in {input_dir.resolve()}. "
			"Add files there, or pass --file-a and --file-b directly."
		)

	def _matches_keyword(files: list[Path], keyword: str) -> list[Path]:
		keyword = keyword.lower()
		return [f for f in files if keyword in f.stem.lower()]

	with_matches = _matches_keyword(data_files, with_keyword)
	without_matches = _matches_keyword(data_files, without_keyword)

	if not with_matches and with_keyword.lower() == "gel_balloon":
		with_matches = _matches_keyword(data_files, "large_balloon")
		if not with_matches:
			with_matches = _matches_keyword(data_files, "without_balloon")
		if not with_matches:
			with_matches = _matches_keyword(data_files, "no_balloon")

	if not without_matches and without_keyword.lower() == "coin_balloon":
		without_matches = _matches_keyword(data_files, "small_balloon")
		if not without_matches:
			without_matches = _matches_keyword(data_files, "with_balloon")

	if not with_matches or not without_matches:
		raise ValueError(
			"Could not auto-find both file groups. "
			f"Found {len(with_matches)} with keyword '{with_keyword}' and "
			f"{len(without_matches)} with keyword '{without_keyword}' in {input_dir.resolve()}."
		)

	def _sort_key(path: Path) -> tuple[datetime, float]:
		parsed_dt = parse_datetime_from_stem(path.stem)
		fallback_dt = datetime.fromtimestamp(path.stat().st_mtime)
		return (parsed_dt or fallback_dt, path.stat().st_mtime)

	file_with = max(with_matches, key=_sort_key)
	file_without = max(without_matches, key=_sort_key)
	return file_with, file_without


def _sanitize_for_filename(text: str) -> str:
	"""Keep only filename-safe characters and normalize separators."""
	clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", text.strip())
	clean = re.sub(r"_+", "_", clean).strip("_.")
	return clean or "s11_difference"


def _extract_date_time_tokens(stem: str) -> tuple[str | None, str | None]:
	"""Extract date/time-like tokens from a filename stem when present."""
	date_match = re.search(r"\b\d{1,2}[A-Za-z]{3}\d{2}\b", stem)
	time_match = re.search(r"\b\d{1,2}[.:_-]\d{2}\b", stem)

	date_token = date_match.group(0) if date_match else None
	time_token = time_match.group(0) if time_match else None
	return date_token, time_token


def _derive_condition_label(stem: str, date_token: str | None, time_token: str | None) -> str:
	"""Extract the descriptive condition from a stem by removing date/time and generic tags."""
	label = stem
	if date_token:
		label = label.replace(date_token, "")
	if time_token:
		label = label.replace(time_token, "")

	label = label.replace("TDR", "")
	label = re.sub(r"[_\-\.]+", "_", label)
	label = label.strip("_")
	return _sanitize_for_filename(label) or "Signal"


def _derive_display_label(path: Path) -> str:
	"""Build a human-readable label from a file name stem."""
	date_token, time_token = _extract_date_time_tokens(path.stem)
	return _derive_condition_label(path.stem, date_token, time_token).replace("_", " ")


def derive_output_prefix(file_a: Path, file_b: Path) -> str:
	"""Create an output prefix from input names so plots inherit key naming context."""
	stem_a = file_a.stem
	stem_b = file_b.stem

	date_a, time_a = _extract_date_time_tokens(stem_a)
	date_b, time_b = _extract_date_time_tokens(stem_b)

	label_a = _derive_condition_label(stem_a, date_a, time_a)
	label_b = _derive_condition_label(stem_b, date_b, time_b)

	date_token = date_a or date_b
	if date_a and date_b and date_a != date_b:
		date_token = f"{date_a}_to_{date_b}"

	time_token = None
	if time_a and time_b:
		time_token = f"{time_a}_vs_{time_b}"
	elif time_a or time_b:
		time_token = time_a or time_b

	parts = ["TDR_Diff", f"{label_a}_vs_{label_b}"]
	if date_token:
		parts.append(date_token)
	if time_token:
		parts.append(time_token)

	return _sanitize_for_filename("_".join(parts))


def read_s11_vector(
	excel_path: Path, column_name: str
) -> tuple[pd.Series, pd.Series | None]:
	"""Read signal column and optional Freq_MHz column from an Excel/CSV file."""
	if not excel_path.exists():
		raise FileNotFoundError(f"File not found: {excel_path}")

	suffix = excel_path.suffix.lower()
	if suffix in {".xlsx", ".xls", ".xlsm"}:
		df = pd.read_excel(excel_path)
	elif suffix == ".csv":
		df = pd.read_csv(excel_path)
	else:
		raise ValueError(
			f"Unsupported file type '{excel_path.suffix}' for {excel_path}. "
			"Supported: .xlsx, .xls, .xlsm, .csv"
		)

	if column_name not in df.columns:
		available = ", ".join(map(str, df.columns))
		raise KeyError(
			f"Column '{column_name}' not found in {excel_path}. "
			f"Available columns: {available}"
		)

	series = pd.to_numeric(df[column_name], errors="coerce").dropna().reset_index(drop=True)
	if series.empty:
		raise ValueError(f"Column '{column_name}' in {excel_path} has no numeric values.")

	freq_series: pd.Series | None = None
	if "Freq_MHz" in df.columns:
		freq_series = pd.to_numeric(df["Freq_MHz"], errors="coerce").dropna().reset_index(drop=True)

	return series, freq_series


def compute_difference(series_a: pd.Series, series_b: pd.Series) -> pd.Series:
	"""Compute element-wise difference vector (A - B) using shared length."""
	min_len = min(len(series_a), len(series_b))
	if min_len == 0:
		raise ValueError("One or both vectors are empty after preprocessing.")

	if len(series_a) != len(series_b):
		print(
			"Warning: vectors have different lengths "
			f"({len(series_a)} vs {len(series_b)}). Using first {min_len} rows."
		)

	return series_a.iloc[:min_len] - series_b.iloc[:min_len]


def build_frequency_vector(
	n_points: int,
	start_hz: float = DEFAULT_FREQ_START_HZ,
	stop_hz: float = DEFAULT_FREQ_STOP_HZ,
) -> np.ndarray:
	"""Build a linear frequency vector to align with the differential points."""
	if n_points <= 0:
		raise ValueError("n_points must be greater than zero.")
	if start_hz >= stop_hz:
		raise ValueError("Frequency start must be less than frequency stop.")

	return np.linspace(start_hz, stop_hz, n_points)


def save_static_plot(diff_vector: pd.Series, frequency_hz: np.ndarray, output_png: Path, title: str) -> None:
	"""Save a static PNG line plot of the differential vector."""
	x_vals_mhz = frequency_hz / 1_000_000.0

	plt.figure(figsize=(10, 5))
	plt.plot(x_vals_mhz, diff_vector.values, linewidth=0.6)
	plt.title(title)
	plt.xlabel("Frequency (MHz)")
	plt.ylabel("Difference in S11_Magnitude")
	plt.grid(True, alpha=0.3)
	plt.tight_layout()
	plt.savefig(output_png, dpi=300)
	plt.close()


def save_interactive_plot(diff_vector: pd.Series, frequency_hz: np.ndarray, output_html: Path, title: str) -> None:
	"""Save an interactive HTML plot where hover displays point values."""
	x_vals_mhz = frequency_hz / 1_000_000.0

	fig = go.Figure(
		data=[
			go.Scatter(
				x=x_vals_mhz,
				y=diff_vector.values,
				mode="lines+markers",
				name="S11 Difference",
				marker=dict(size=3),
				line=dict(width=0.6),
				hovertemplate="Frequency (MHz): %{x:.6f}<br>Difference: %{y:.6f}<extra></extra>",
			)
		]
	)
	fig.update_layout(
		title=title,
		xaxis_title="Frequency (MHz)",
		yaxis_title="Difference in S11_Magnitude",
		template="plotly_white",
	)
	fig.write_html(str(output_html), include_plotlyjs="cdn")


def save_combined_static_plot(
	vector_first: pd.Series,
	vector_second: pd.Series,
	frequency_hz: np.ndarray,
	output_png: Path,
	label_first: str,
	label_second: str,
	title: str,
) -> None:
	"""Save a static PNG showing both balloon conditions on the same axes."""
	x_vals_mhz = frequency_hz / 1_000_000.0
	min_len = min(len(vector_first), len(vector_second))

	fig, ax = plt.subplots(figsize=(10, 5))

	ax.plot(x_vals_mhz, vector_second.values[:min_len], linewidth=0.6, label=label_second, color="steelblue")
	ax.plot(x_vals_mhz, vector_first.values[:min_len], linewidth=0.6, label=label_first, color="tomato")
	ax.set_ylabel("S11_Magnitude")
	ax.set_xlabel("Frequency (MHz)")
	ax.set_title(title)
	ax.legend()
	ax.grid(True, alpha=0.3)

	fig.tight_layout()
	fig.savefig(output_png, dpi=300)
	plt.close(fig)


def save_combined_interactive_plot(
	vector_first: pd.Series,
	vector_second: pd.Series,
	frequency_hz: np.ndarray,
	output_html: Path,
	label_first: str,
	label_second: str,
	title: str,
) -> None:
	"""Save an interactive HTML plot with both balloon conditions as traces."""
	x_vals_mhz = (frequency_hz / 1_000_000.0).tolist()
	min_len = min(len(vector_first), len(vector_second))

	fig = go.Figure()

	fig.add_trace(go.Scatter(
		x=x_vals_mhz,
		y=vector_second.values[:min_len].tolist(),
		mode="lines+markers",
		name=label_second,
		marker=dict(size=3),
		line=dict(width=0.6, color="steelblue"),
		hovertemplate=f"Frequency (MHz): %{{x:.6f}}<br>{label_second}: %{{y:.6f}}<extra></extra>",
	))

	fig.add_trace(go.Scatter(
		x=x_vals_mhz,
		y=vector_first.values[:min_len].tolist(),
		mode="lines+markers",
		name=label_first,
		marker=dict(size=3),
		line=dict(width=0.6, color="tomato"),
		hovertemplate=f"Frequency (MHz): %{{x:.6f}}<br>{label_first}: %{{y:.6f}}<extra></extra>",
	))

	fig.update_layout(
		title=title,
		xaxis_title="Frequency (MHz)",
		yaxis_title="S11_Magnitude",
		template="plotly_white",
		legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
	)
	fig.write_html(str(output_html), include_plotlyjs="cdn")


def build_arg_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(
		description=(
			"Read S11_Magnitude from two Excel files, compute vector difference, "
			"and save static/interactive plots."
		)
	)
	parser.add_argument(
		"--file-a",
		type=Path,
		default=None,
		help=(
			"Path to first Excel file. If omitted with --file-b, files are auto-discovered "
			"from --input-dir."
		),
	)
	parser.add_argument(
		"--file-b",
		type=Path,
		default=None,
		help=(
			"Path to second Excel file. If omitted with --file-a, files are auto-discovered "
			"from --input-dir."
		),
	)
	parser.add_argument(
		"--input-dir",
		type=Path,
		default=DEFAULT_INPUT_DIR,
		help="Folder to auto-scan for Excel files when file paths are omitted (default: ./input)",
	)
	parser.add_argument(
		"--with-keyword",
		default="gel_balloon",
		help="Keyword used to identify the gel balloon file in auto-discovery mode",
	)
	parser.add_argument(
		"--without-keyword",
		default="coin_balloon",
		help="Keyword used to identify the coin balloon file in auto-discovery mode",
	)
	parser.add_argument(
		"--column",
		default="S11_Magnitude",
		help="Column name to read from each Excel file (default: S11_Magnitude)",
	)
	parser.add_argument(
		"--output-prefix",
		default=None,
		help=(
			"Base filename for output plots. If omitted, a prefix is auto-generated "
			"from the two input filenames."
		),
	)
	parser.add_argument(
		"--output-dir",
		type=Path,
		default=DEFAULT_OUTPUT_DIR,
		help="Directory where PNG/HTML outputs are saved (default: ./output)",
	)
	parser.add_argument(
		"--freq-start-hz",
		type=float,
		default=DEFAULT_FREQ_START_HZ,
		help="Start frequency in Hz (default: 1000)",
	)
	parser.add_argument(
		"--freq-stop-hz",
		type=float,
		default=DEFAULT_FREQ_STOP_HZ,
		help="Stop frequency in Hz (default: 5000000)",
	)
	return parser


def main() -> None:
	args = build_arg_parser().parse_args()
	file_a = args.file_a
	file_b = args.file_b

	if bool(file_a) ^ bool(file_b):
		raise ValueError("Provide both --file-a and --file-b, or neither to use auto-discovery mode.")

	if file_a is None and file_b is None:
		file_a, file_b = discover_latest_input_pair(
			input_dir=args.input_dir,
			with_keyword=args.with_keyword,
			without_keyword=args.without_keyword,
		)
		print(f"Auto-selected file A: {file_a.resolve()}")
		print(f"Auto-selected file B: {file_b.resolve()}")

	label_a = _derive_display_label(file_a)
	label_b = _derive_display_label(file_b)
	differential_title = f"Differential S11 Magnitude ({label_b} − {label_a})"
	combined_title = f"S11 Magnitude: {label_a} vs {label_b}"

	vector_a, freq_a = read_s11_vector(file_a, args.column)
	vector_b, freq_b = read_s11_vector(file_b, args.column)
	diff_vector = compute_difference(vector_b, vector_a)

	if freq_a is not None:
		min_len = len(diff_vector)
		frequency_hz = (freq_a.iloc[:min_len] * 1_000_000.0).to_numpy()
		print("Using Freq_MHz column from input file as x-axis.")
	else:
		frequency_hz = build_frequency_vector(
			n_points=len(diff_vector),
			start_hz=args.freq_start_hz,
			stop_hz=args.freq_stop_hz,
		)
		print("No Freq_MHz column found; using synthetic frequency vector.")
	output_prefix = args.output_prefix or derive_output_prefix(file_a, file_b)
	args.output_dir.mkdir(parents=True, exist_ok=True)

	output_png = args.output_dir / f"{output_prefix}.png"
	output_html = args.output_dir / f"{output_prefix}.html"
	combined_output_prefix = _sanitize_for_filename(output_prefix.replace("TDR_Diff", "TDR_Comp", 1))

	save_static_plot(diff_vector, frequency_hz, output_png, differential_title)
	save_interactive_plot(diff_vector, frequency_hz, output_html, differential_title)

	combined_png = args.output_dir / f"{combined_output_prefix}.png"
	combined_html = args.output_dir / f"{combined_output_prefix}.html"
	save_combined_static_plot(vector_a, vector_b, frequency_hz, combined_png, label_a, label_b, combined_title)
	save_combined_interactive_plot(vector_a, vector_b, frequency_hz, combined_html, label_a, label_b, combined_title)

	print(f"Output prefix: {output_prefix}")
	print(f"Saved static plot: {output_png.resolve()}")
	print(f"Saved interactive plot: {output_html.resolve()}")
	print(f"Saved combined static plot: {combined_png.resolve()}")
	print(f"Saved combined interactive plot: {combined_html.resolve()}")


if __name__ == "__main__":
	main()