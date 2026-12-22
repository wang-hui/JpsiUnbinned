# Standalone unbinned J/ψ yield extraction

This package fits the joint dimuon mass and pseudo-proper decay length distribution in CMS 2022 data. **The only analysis inputs are the skimmed ROOT files.** Each job starts from its own TTree. It estimates yields, runs Minuit2, checks the likelihood and writes ROOT plots. No previous fit, lookup table, Git submodule or input from another rapidity interval is required.

## Quick start on the NNU cluster

Place this directory in your own CMSSW release, for example `CMSSW_14_0_0/src/JpsiUnbinned`. Work from inside the directory. Pick a checkout path without spaces. The submit host and workers need shared access to the checkout and the input files. The tested setup uses EL9, CVMFS, CMSSW_14_0_0, system Python 3, g++ with OpenMP and HTCondor. The worker sets up PyROOT, NumPy, SciPy and uproot with `environment.sh`. No pip install is needed in that release.

### 1. Check input files

Set `DATA` once to the absolute path of the directory named `Fit_1dot2_to_2dot1_Root` supplied by the analysis group. Substitute the real directory in the first command.

```bash
DATA=/absolute/path/to/Fit_1dot2_to_2dot1_Root
./run.sh list --data "$DATA"
```

Expect 33 files each for `1.2_1.5`, `1.5_1.8` and `1.8_2.1` in this sample. The directory can contain multiple rapidities. Files must already be split by rapidity and pT. The worker reads both intervals from the name and does not recut rapidity or pT. For example,

```text
Merged_Jpsi_Skimmed_2022_rapidity1.5_1.8_pT12.0_13.0.root
```

Each file must have `ReducedTree` with scalar `mass` in GeV and `ctau` in cm. All candidates have unit weight. Files with different naming patterns are ignored. Duplicate bins, unreadable files and requested bins that cannot be found stop submission. Check the printed bin list as well as the count.

### 2. Try one small bin first

```bash
./run.sh local smoke_test --data "$DATA" --rapidity 1.5_1.8 --pt 95_120 --expect 1
```

This runs one small fit on the current machine and writes `runs/smoke_test/review.html`. Use an allocated compute node for large local fits. For batch operation use the next step. **Run names are arbitrary, must be new and may contain letters, digits, underscores and hyphens.** A name such as `repeat` has no special effect.

### 3. Submit the remaining rapidity intervals

```bash
./run.sh submit y15_18 --data "$DATA" --rapidity 1.5_1.8 --expect 33
./run.sh submit y18_21 --data "$DATA" --rapidity 1.8_2.1 --expect 33
```

Each command creates one HTCondor cluster with one job per pT file. The scripts compile the C++ likelihood once per run and save a snapshot under `runs/NAME/code/`. The two rapidity runs are independent. Leave the run directories and the input files in place until the jobs finish. The number of CPUs per job is estimated from the file size, up to 12. Use `--cpus 4` to request four CPUs per job if needed. Each job requests 1400 MB of memory.

To fit a subset, give one or more intervals separated by spaces. For instance,

```bash
./run.sh submit subset --data "$DATA" --rapidity 1.5_1.8 --pt 10_10.5 12_13 95_120 --expect 3
```

### 4. Check progress and collect results

```bash
condor_q
./run.sh status y15_18
./run.sh status y18_21
```

When all bins show `complete`, run

```bash
./run.sh collect y15_18
./run.sh collect y18_21
```

Open the corresponding `review.html` in a browser. The plots are embedded so you can copy just that file to a laptop. Use the pT selector or arrow keys, switch to zoom or 2D pulls, and click an image to enlarge it. The run directory contains

| File | Contents |
|---|---|
| `review.html` | Offline ROOT plot gallery and fit summary |
| `yields.csv` | Raw yields, statistical errors, nonprompt fraction, flags and convergence checks |
| `fits.json` | Selected fit, covariance, parameter order, fixed values and source metadata for each pT bin |
| `manifest.json` | Requested bins, file paths, sizes, timestamps and CPU requests |
| `bins/KEY/` | Per-start JSON, selected fit, metrics, job state and five PNGs |
| `logs/` | Per-bin stdout and stderr, plus scheduler logs |

### 5. Diagnose an incomplete run

* `pending` means the worker has not written a state file. `running` is the last state written before completion. Check `condor_q` for held, evicted or queued jobs.
* `failed` means the worker recorded an exception. Read `runs/NAME/bins/KEY/state.json`, then the matching `.err`, `.out` and start JSON files. HTCondor returning zero alone is insufficient.
* Normal collection stops if a bin is missing or failed. `./run.sh collect y15_18 --partial` creates a clearly marked preview under `runs/y15_18/partial/` if any bins have completed. It lists omitted intervals.
* Once the submitted jobs leave the queue, `./run.sh retry y15_18` archives incomplete attempts and resubmits only unfinished bins with the same input and code snapshot. Use this for transient failures. Deterministic failures require investigation. If the input, model or code changes, submit a new run with a new name. Rerun `collect` after completion.

## Fitting and quality checks

1. Keep entries in 2.5–3.5 GeV and −0.03 to 0.12 cm. The likelihood evaluates every retained mass and cτ pair. Only the diagnostic plots and residual checks use histograms.
2. Estimate the continuum from the mass sidebands below 2.9 and above 3.3 GeV. Estimate the prompt fraction as twice the fraction with negative cτ in 3.04–3.15 GeV. These estimates initialize the yields. The fit determines the final yields. `initialize.py` lists shape guesses and fixed parameters explicitly.
3. Run two deterministic shape starts. Each start first locates a minimum and then refits using its own unbinned solution as the reference for event log ratios and Minuit step sizes. This improves curvature precision. The reference adds no constraint to the fit. Each pass permits up to three MIGRAD/HESSE cycles. A third shape start runs if a start fails, the best result is near a limit or the accepted NLLs differ by more than 0.1.
4. Keep the lowest NLL among valid results. Require successful MIGRAD and HESSE, status 0, covariance quality 3, a positive-definite floating covariance, finite positive floating errors and 0 ≤ EDM < 10⁻⁴. Independently recompute the full event sum in SciPy and check the component normalizations in both projections. A bin without a passing fit is reported as failed.
5. Review flagged bins before using the yields. All reported uncertainties are conditional statistical errors. No acceptance, efficiency, luminosity, branching-fraction or bin-width corrections have been applied.

| Flag | Meaning |
|---|---|
| `shape` | Grouped mean squared Pearson pull above 1.5 or maximum absolute pull above 5. Screening only, especially in sparse cells. |
| `single` | Only one starting point passed. |
| `starts` | Accepted negative log likelihoods span more than 0.1. |
| `lower_failed` | A failed attempt reached a lower NLL by more than 0.1. |
| `limit` | A floating parameter is near a bound. Check the `limits` column. |
| `covariance` | The estimated variance of the total yield differs from the observed count by more than 1%. |
| `errors` | An estimated yield error differs by more than 1% between accepted starts. |

The model uses prompt, nonprompt and background yields. The mass peak has two Gaussian widths and a low-mass tail. The prompt resolution depends on mass. The nonprompt lifetime uses convolved exponential decays. Background mass and lifetime shapes are allowed to differ between prompt-like, positive and negative tail components. The pT-dependent fixed parameters were developed for the forward 1.2–1.5 study. Applying those assumptions to another rapidity interval requires physics review. A successful fit alone cannot establish model adequacy.

## Maintaining the package

`workflow.py` handles file discovery, submission, status and retry. `worker.py` runs one bin. `fit.py` interfaces with Minuit2 and `density.cpp` evaluates the event densities. Keep the C++ index order synchronized with `PARAMETER_NAMES` in Python. Update the independent equations in `projections.py` when the physics model changes. `validate.py`, `plots.py` and `publish.py` implement the output checks and presentation.

Run `python3 -B test_workflow.py` for the small input-selection and reporting tests, then run the one-bin test above to exercise ROOT. The repository needs only the source files, README, HTML template and .gitignore. Generated runs, compiled libraries, caches, logs, images and ROOT inputs are ignored by Git.
