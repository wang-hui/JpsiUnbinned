# CMS 2022 J/ψ yields and fit systematics

Run the nominal **S1c** and all five groups of systematic variations directly from the skimmed TTrees. Every fit uses an extended unbinned likelihood in dimuon mass and pseudo-proper decay length cτ. Each job estimates its own starting values from data. No previous run, binned fit or pilot output is required.

## 1. Check the release and inputs

Work from your own checkout in `CMSSW_14_0_0/src/JpsiUnbinned` on the NNU cluster. Use a path without spaces on a filesystem shared with the workers. Start in a fresh EL9 shell with access to CVMFS, system Python 3, g++ with OpenMP and HTCondor. The scripts compile the likelihood and load PyROOT, NumPy, SciPy and uproot through the enclosing CMSSW release.

```bash
cd CMSSW_14_0_0/src/JpsiUnbinned
./check.sh
./run.sh list --full-grid --models all
```

The check runs workflow tests and compares the C++ likelihood with independent Python densities and integrals. The listing submits nothing. Expect **238 bins, 2142 fits, 238 nominal aliases**. Check the last two lines for the model and rapidity counts.

The default directory is `/nnucms/home/huiwang/storage2/Merged_Jpsi_Skimmed_2022`. Specify `--data /absolute/path` on list, local or submit to override it. The files already select rapidity and pT. The workflow reads these intervals from names such as `Merged_Jpsi_Skimmed_2022_rapidity1.5_1.8_pT12.0_13.0.root`. It reads scalar branches `mass` (GeV) and `ctau` (cm) from `ReducedTree` with unit candidate weights. The fit windows are 2.50–3.50 GeV and −0.03–0.12 cm, including the endpoints.

There are **seven absolute rapidity ranges with 34 pT bins each**. Adjacent edges form the bins.

```text
abs(y)   0.0  0.3  0.6  0.9  1.2  1.5  1.8  2.1
pT GeV   10  10.5  11  11.5  12  13  14  15  16  17  18  19  20
         21  22  23  24  25  26  27  28  29  30  32  34  36  38
         42  46  50  60  75  95  120  200
```

Use `--full-grid` for production. It verifies the exact pairs of intervals, including the last 120–200 GeV bin. For a subset, omit that flag and use filters. `--expect` counts input bins before expanding models.

```bash
./run.sh list --rapidity 1.2_1.5 --expect 34 --models nominal
./run.sh local demo --rapidity 1.8_2.1 --pt 95_120 --expect 1 --models all
```

The optional local example fits one small sample sequentially and writes `runs/demo/review.html`. Use a new run name for each launch. All job output stays under `runs/` and is ignored by Git.

## 2. Launch the full campaign

From the checkout, submit once and monitor the printed cluster ID with `condor_q`.

```bash
./run.sh submit cms22 --full-grid --models all
./run.sh status cms22
```

This schedules 238 nominal fits and 1,904 distinct alternative fits. Each job saves two starts and tries a third if either start fails, the best fit reaches a limit or the passing NLLs differ by more than 0.1. Local jobs default to one CPU. Batch jobs request one to four based on input size. Use `--cpus N` to override. Each run saves its code, input metadata, model list, aliases and source hashes in `code/` and `manifest.json`. Keep these and the bin folders intact.

To review progress before all jobs finish, use the following command. It writes to a separate `partial/` directory. Missing variations leave blank sensitivities.

```bash
./run.sh collect cms22 --partial
```

After the queue clears, check the status and logs. For held jobs, inspect `condor_q -hold` and resolve the cause first. If jobs failed or were interrupted, run `./run.sh retry cms22` and wait for the new jobs to finish. Retry archives incomplete folders under `attempts/`, perturbs initial values reproducibly and resubmits only incomplete jobs using the saved code. Completed fits with warnings require review and are left intact. If the PDF or code changes, use a new run name.

```bash
./run.sh collect cms22
```

Final collection requires every requested result. Inspect `incomplete.json`, `logs/` and each failed bin's `state.json` and `start_*.json` if it stops. Keep a partial report for diagnosing alternatives that fail persistently.

<details>
<summary><strong>3. Run or replace a single source</strong></summary>

After changing the S2 model, keep the S1c definition, sample selection, binning and output schema unchanged. Submit **only S2**. Once those jobs finish, combine with the original run.

```bash
./run.sh submit s2_v2 --full-grid --models S2
./run.sh status s2_v2
# After completion
./run.sh combine updated cms22 --replace S2=s2_v2
```

Open `runs/updated/review.html`. The report takes S2 from the new run and preserves S1c, S1, S3, S4 and S5 from `cms22`. Even a missing old S2 result can be replaced. Combining reads the job folders directly, checks the campaign schema, model coverage and selected event counts and hashes, then recomputes the shifts. Check the code snapshots for unintended model changes. Always combine from source runs, using a fresh output name. A combined report has no jobs of its own. Keep the originals to retain the linked CSVs.

Alternatively, split the campaign at submission. Use these commands **instead of** the all-model submission if you want to collect the other sources while studying S2.

```bash
./run.sh submit base --full-grid --models nominal S1 S3 S4 S5
./run.sh submit cheb --full-grid --models S2
# After completion
./run.sh combine joined base cheb
```

The default is `--models nominal`. Other choices include `all`, `systematics` (variations only), source groups and individual model IDs. For example, use `--models nominal S3a S3b`. Runs without S1c have absolute yields and no relative shifts until combined. Request nominal with S4 to skip duplicate fits. Do not merge old R6-based pilot outputs with this campaign.

</details>

<details>
<summary><strong>4. What changes in each fit</strong></summary>

**S1c nominal.** The signal mass model uses two Gaussians and a low-side Crystal Ball. The nonprompt widths are scaled relative to prompt by `nonpromptScale × exp(scaleSlope × tanh(cτ / 0.04 cm))`. The conditional mass density is normalized at each cτ. R6 is the special case of zero slope. The background uses a positive cubic Bernstein base with exponential mass factors for different lifetime components. See [initialize.py](initialize.py) for pT-dependent fixed parameters and [models.py](models.py) for grouping.

- **S1, signal mass.** S1a adds a second low-side Crystal Ball. S1b replaces the Crystal Ball with a Gaussian-smeared low-side exponential. R6 fixes the width slope to zero. The latter takes the former S1c variation slot.
- **S2, background mass.** Use a single cubic Chebyshev common to the background cτ components, enforcing positivity across the mass window. This removes the component-dependent mass factors as well. A bad S2 fit tests that whole prescription and cannot isolate the polynomial basis.
- **S3, prompt resolution and sharing.** S3a gives the nonprompt resolution its own inner Gaussian fraction. S3b replaces the broadest prompt Gaussian with a Student t distribution with five degrees of freedom.
- **S4, nonprompt lifetime.** S4a uses one exponential. S4b uses two with lifetimes τ and 2τ. At arithmetic pT midpoint ≤35 GeV the nominal equals S4b, including 34–36 GeV. Above 35 GeV it equals S4a. The matching alternative references the nominal output with exactly zero shift.
- **S5, background lifetime.** Float the short positive lifetime fixed at 0.009 cm in S1c, keeping it below the long lifetime. Inspect fits where the two approach each other.

All alternatives except R6 retain the floating S1c slope. Every distinct fit reoptimizes all free parameters and yields. Vertex systematics are outside this workflow.

</details>

<details>
<summary><strong>5. Read the results</strong></summary>

Open `runs/cms22/review.html`, choose rapidity and quantity, then click a pT row and a model ID. The linked pages contain full log-scale projections, zooms and 2D pulls. Copy all HTML files together for offline review. Include the summary CSVs and `incomplete.json` to keep the download links working.

- `yields.csv` has one row per bin and model, including aliases. It records provenance, raw yields, statistical errors, nonprompt fraction, fit quality, repeat counts and review flags. The signed yield shifts in `prompt_pct`, `nonprompt_pct` and `inclusive_pct` are 100 × (variation / S1c − 1). `fraction_pp` is the change in percentage points. `gain` is NLL(S1c) − NLL(variation).
- `sensitivity.csv` has one row per bin and quantity. Each source uses its largest absolute percent shift. Signal takes the maximum of S1, S3 and S4. Background takes the maximum of S2 and S5. `raw_total_pct` adds these two in quadrature assuming independent categories. The file records the winning models. Missing inputs leave the affected quantities blank.
- **These are raw sensitivities pending physics review.** A numerically passing but poorly fitting model, especially S2, can dominate the total. Review its pulls and stability before assigning any uncertainty. The workflow does not silently remove flagged results.
- `fits.json` contains the selected fit for each distinct job, including parameter values, fixed parameters and covariance in the order of `PARAMETER_NAMES` in the run's `code/fit.py`. The individual bin folders retain all starts and diagnostic files.

Numerical acceptance includes successful MIGRAD and HESSE, status zero, covariance quality 3, positive-definite free covariance and EDM below 0.0001. The selected passing start has minimum NLL. An independent implementation recomputes the likelihood and projection normalizations.

Review `shape` for mean squared 2D pull above 1.5 or maximum absolute pull above 5, and `limit` for proximity to a bound. `single` means only one passing start. `unrepeated` means fewer than two passing starts within 0.001 NLL of the best. `starts` indicates a passing spread above 0.1 NLL and `lower_failed` a failed start lower by more than 0.1. `errors` flags a yield error spread above 1%. `covariance` flags a total-yield variance differing from the selected count by more than 1%.

</details>

<details>
<summary><strong>6. Make linear-scale AN plots without refitting</strong></summary>

Use the `folder` column of `yields.csv`, resolved relative to the report directory. This also works for aliases and replacement runs. For the optional local example, run the following from the checkout.

```bash
(
  source environment.sh
  python3 linear.py runs/demo/bins/S1c_1.8_2.1_95.0_120.0 --output runs/demo/figures
)
```

This creates linear-scale mass and cτ plots with pulls in PDF and PNG. [linear.py](linear.py) uses only the exported CSVs as data and can be adapted for the AN. No TTree, saved canvas or fit rerun is needed.

- `JpsiMass.bins.csv` and `JpsiCtau.bins.csv` contain bin edges, centers, observed counts, lower and upper Poisson error lengths, integrated component counts, signal sum, total and Pearson pull. The pull uses (data − total) / √total.
- The corresponding `.curves.csv` files contain 1,001 smooth points with prompt, nonprompt, background, signal and total in events per displayed bin width. Use these for lines and the integrated counts for pulls. The numbers are saved before log-axis clipping.
- `JpsiMassDetail` and `JpsiCtauZoom` have the same CSV pairs. `pulls.csv` records the 224 two-dimensional cells, boundaries, data, components, total and pull. Display binning never enters the unbinned likelihood.

</details>
