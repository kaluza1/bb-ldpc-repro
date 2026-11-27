# Gross and Two-Gross with nearest-neighbour routing

This project studies how nearest-neighbour routing affects Gross and Two-Gross. It has two independent entry points:

| Path | Start from | Run |
| --- | --- | --- |
| A. Recompute the draft's tables | Recorded outcome counts, route inventories and IBM inputs | `python -m bb_repro --check` |
| B. Generate circuits and decode | BB code specifications, circuit and routing implementations, and a sampling plan | `python -m bb_repro.circuit --help` |

Path A requires no decoder, GPU or raw shot data. Path B creates the physical Clifford circuits and decodes all requested shots. Neither path is a single noisy simulation of all operations in the TFIM application.

## Run locally

Use Python 3.11. From the repository root:

```sh
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m bb_repro --check
python -m unittest discover -s tests -v
```

On Windows, if script activation is unavailable, use `.\.venv\Scripts\python.exe` in place of `python` after creating the environment. No security settings need to be changed.

The default run uses the archived Two-Gross M/C fit coefficients and calculates the table from scratch. To fit those coefficients from the supplied weight/shot/failure counts instead:

```sh
python -m bb_repro --refit --out-dir results/refitted
```

Optimization can give slightly different coefficients on another platform, especially for the four-family sensitivity envelope. The archived-coefficient route with `--check` is the numerical regression test of the draft values; it does not use the expected CSV to produce them.

## Outputs

| File in `results/` | What is reproduced |
| --- | --- |
| `one_percent.csv` | The four Gross/Two-Gross I/M 1%-failure brackets. Re-evaluates chronological lower-arm decisions and upper-arm tests. |
| `tfim99.csv` | The five conditional TFIM 99% cases: long-range and nearest-neighbour with 0%, 1%, 10%, and 100% extra idle noise. |
| `ibm_999.csv` | The IBM Gross/Two-Gross 99.9% interpolation, both from printed Table 10 budgets and independently from public rounded parameters. |
| `report.json` | The above results, contributions by instruction, input fingerprints, and BB-check ranks/commutation. |

The published IBM surface-code entries used for comparison are transcribed in [ibm_reference_table.csv](data/ibm_reference_table.csv) and are not independent surface-code simulations. The IBM interpolation and this study's TFIM 99% calculation are separate methods; IBM's bracketed Two-Gross M/C assumptions are used **only** in the IBM reproduction.

The probability model is an additive error budget with `P_T=P_C`. Extra idle noise scales only the wait opportunities added by routing. The analogue of a routed U location count is taken from I. Two-Gross's spread across four fitted families reflects extrapolation sensitivity, not a confidence interval. The direct I/M brackets each use 95% coverage conditional on their circuits and decoder configurations, with monotonicity around the operating point.

## Recreate figures

```sh
python -m pip install -r requirements-figures.txt
python -m bb_repro.render_layout results/bb_layout.png
python -m bb_repro.render_tfim results/tfim99.csv results/tfim99.png
```

The BB figure is drawn from periodic check supports in [Yoder et al., *Tour de gross*, §2.1 and Appendix A.1](https://arxiv.org/html/2506.03094v1#S2.SS1). It uses the node layout of Fig. 3(a) but does not embed IBM artwork. R/L circles are data qubits; X/Z squares are checks. The code verifies the commutation and number of encoded qubits. The listed code distances are cited, not computed. To label the BB figure in Japanese, pass `--japanese-font` and, optionally, `--japanese-bold` with paths to installed Japanese font files; these fonts are not distributed here.

## Generate circuits and decode

Install the optional dependencies and run a one-round smoke test on the CPU:

```sh
python -m pip install -r requirements-circuit.txt
python -m bb_repro.circuit build --code gross --instruction I --architecture nearest-neighbour --rounds 1 --output results/near_model
python -m bb_repro.circuit decode --model results/near_model --p 0.00003 --shots 4 --output results/near_shots
```

Omit `--rounds` to use the 10-round Gross or 18-round Two-Gross design. Both codes support `I` (memory), `M` (in-block Y1 measurement), and `C` (inter-block X1⊗X1 measurement), with long-range or nearest-neighbour gates. The [circuit guide](docs/CIRCUIT_RUN.md) covers real-size circuits, fixed-weight sampling, resuming a run, and re-decoding every saved shot on the same or a different backend.

## Reproducibility boundary

[Provenance](docs/PROVENANCE.md) describes the distinct data sources and conventions. The repository keeps compact historical analysis inputs and generation/decoding code. It excludes generated Stim files, large H/A arrays, original raw shot collections, GPU executables and cloud credentials. Path B can regenerate the models and sample entire new campaigns from scratch. Its own complete shot files can be re-decoded exactly on the input side. Bit-for-bit replay of the *historical* campaign additionally needs the historical ordered fault inputs, original decoder builds and settings, and the exact routing variant.

## 日本語

**Aは保存データから表と図を再計算する方法、Bは物理回路を生成し、指定した全ショットを復号する方法です。** Bは試行ごとの故障入力を保存するので、同じ入力の再復号にも使えます。過去の実験の行ごとの入力は同梱していないため、そのビット単位の完全再演とは区別します。詳しい使い方は[回路版の手順](docs/CIRCUIT_RUN.md)を参照してください。
