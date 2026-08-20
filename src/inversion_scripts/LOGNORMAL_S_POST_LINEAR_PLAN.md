# Plan: delta-method `Var(x)` conversion for lognormal `S_post`

Status: **not implemented yet** — drafted while investigating whether the lognormal-error
inversion's reported posterior error covariance (`S_post`) is directly comparable to the
Gaussian-error inversion's `S_post`. It is not, for a real mathematical reason (not a bug in the
retrieval), but nothing downstream flags the difference. This file records the fix so it can be
picked up later without re-deriving the investigation.

## Background: why `S_post` isn't directly comparable between the two modes

Both inversion modes solve for `x`, the multiplicative emissions scale factor at each state
vector element (`posterior_emissions = prior_emissions * x`).

`invert.py` (Gaussian/normal errors) solves the retrieval directly in `x`-space, so its
`S_post`:
```python
S_post = np.linalg.inv(gamma * KTinvSoK + inv_Sa)   # invert.py:506
```
is entirely a posterior covariance of `x` itself, for every element.

`lognormal_invert.py` (lognormal errors) instead solves the region-of-interest (ROI) elements in
`ln(x)`-space via an iterative Levenberg-Marquardt scheme (following Chen et al. 2022, eqn 2),
using a Jacobian `K_prime` that's the raw finite-difference K re-expressed via the chain rule
(`∂y/∂ln(x) = x·∂y/∂x`) and evaluated at the converged posterior estimate:
```python
K_primeT_so = gamma * np.transpose(K_prime) @ Soinv
lns = np.linalg.inv(K_primeT_so @ K_prime + invlnsa)   # lognormal_invert.py:287-289, this is S_post
```
`invlnsa` is built from **log-space** variances `(ln σ)²` for the ROI elements, concatenated with
ordinary **linear-space** variances for the buffer/BC/OH ("normal") elements (which were never
log-transformed — only ROI elements get the lognormal treatment). So the resulting `lns`/`S_post`
matrix is a **mixed-space matrix**:
- ROI element rows/columns: `Var(ln x)` — the spread of the *log* of the scale factor
- buffer/BC/OH element rows/columns: `Var(x)` — the spread of the scale factor itself

This is mathematically correct and matches the Gauss-Newton retrieval formalism — it's exactly
analogous to how `xnmean` (the reported posterior mean scale factor) is already bias-corrected
from the log-space solution via `exp(dlns * 0.5) * prior_scale` (lognormal_invert.py:294-302):
the code already knows it must convert `ln(x)`-space quantities back to `x`-space for the mean,
it just doesn't do the equivalent conversion for the covariance. The issue is that `S_post` is
written out and consumed downstream as if it were uniformly linear-space, identically to the
Gaussian mode's `S_post` — nothing distinguishes the two kinds of entries once the matrix is
saved to disk.

**Concretely, what a raw `lns[i,i]` value means for an ROI cell, and why it's not directly
usable:** say a cell's fitted `Var(ln x)` comes out to 0.01, i.e. a standard deviation of 0.1 in
`ln(x)`. That 0.1 is a step size in *log* units — it is not "the scale factor is uncertain by
0.1." A step of size `Δ` in `ln(x)` corresponds to a step of about `x · Δ` in `x` itself (the
derivative of `exp` at that point), so the actual scale-factor uncertainty depends on the current
value of `x` too, not on `Δ` alone. This is the conversion the fix below performs.

### Where this bites

`make_gridded_posterior.py` grids `np.diagonal(inv_results[var].values)` for any variable
matching `var.startswith("S_post")`, with `attrs["units"] = "1"`, and is called identically for
both `inversion_result.nc` (Gaussian) and `inversion_result_ln.nc` (lognormal) — no branch on
`LognormalErrors`, no space-aware transform. Same for `postproc_site_utils.py`'s per-site `s_post`
extraction and `visualization_notebook.ipynb`'s `S_post_grid`. So pulling "posterior error
variance" for a site's ROI grid cell from a lognormal run's `gridded_posterior_ln.nc` currently
gives you `Var(ln(scale factor))`, not `Var(scale factor)` — a real, easy-to-make comparison
mistake against Gaussian-mode output or against any formula that assumes linear-space variance,
since nothing in the variable name, units string, or file structure distinguishes it.

## The fix

### 1. `src/inversion_scripts/lognormal_invert.py` — compute the linear-space covariance

**Where:** inside the per-hyperparameter-combination loop, right after `lns` (the `S_post`
matrix) and `xnmean` (the bias-corrected posterior mean) are both available — right before the
`# Calculate Ja diagnostic` block, around line 304.

**What:** convert the mixed-space `lns` into a fully linear (`x`-space) covariance, using the
relationship `x = exp(ln x)` that this file already relies on elsewhere (it's the same relation
`xnmean`'s own bias correction uses). The conversion factor for each ROI element `i` is just the
derivative of that relationship, evaluated at the element's own posterior estimate:
`dx_i / d(ln x_i) = x_i`, i.e. `xnmean_i` itself — a value the retrieval has already computed, not
something newly fit. For a buffer/BC/OH element, no transform was ever applied (its state
variable already is `x`), so its conversion factor is `dx_i/dx_i = 1`.

Collect these per-element conversion factors into one vector, `d_vec` (length = number of state
vector elements, `xnmean_i` for each ROI element, `1` for each buffer/BC/OH element). Converting
the *variance* of a transformed quantity from the variance of the original quantity is standard:
if `y = g(u)`, then `Var(y) ≈ (dy/du)² · Var(u)` near the point of evaluation — a direct
consequence of the fact that any smooth function looks locally like a straight line, and a
straight line of slope `s` scales spread by `s²`. Applied per-pair of elements `(i, j)` (to also
correctly convert the off-diagonal covariance entries between elements, not just each element's
own variance), this becomes an elementwise scaling of the whole matrix by `d_vec` along both axes:

```python
# d_vec: per-element conversion factor dx/d(ln x). For ROI elements this
# equals x itself, evaluated at the posterior mean xnmean (since
# x = exp(ln x) implies dx/d(ln x) = x); for buffer/BC/OH elements, which
# were never log-transformed, it's 1 (dx/dx = 1, no conversion needed).
d_vec = np.concatenate((xnmean[:-num_normal_elems, 0], np.ones(num_normal_elems)))
S_post_linear = d_vec[:, None] * lns * d_vec[None, :]
```

`S_post_linear[i, j] = d_vec[i] * lns[i, j] * d_vec[j]` for every pair `(i, j)` — this produces a
**full matrix** (not just a diagonal): off-diagonal covariance entries between two ROI elements
get scaled by *both* elements' own conversion factors, entries between an ROI element and a
buffer/BC/OH element get scaled by just the ROI element's factor (since the other is 1), and
entries between two buffer/BC/OH elements are unchanged (both factors are 1). It costs almost
nothing extra to compute — a single elementwise scaling of an already-computed matrix, no new
matrix inversion or optimization involved.

**Why evaluate at `xnmean` and not `xn`:** `xnmean` is the actual bias-corrected posterior mean
that gets reported as `xhat` — using it as the point of evaluation centers the conversion on the
number users will actually look at. `xn` (pre-bias-correction) differs from `xnmean` by a factor
of `exp(dlns/2)`, which is small for well-constrained cells but not zero; this is a deliberate
choice, not an arbitrary default, and worth calling out explicitly in a comment when implemented.

**What `S_post_linear` is once this is done, concretely:** the *entire* matrix, covering every
state vector element (ROI and buffer/BC/OH alike) — not a matrix restricted to just the elements
that were originally in log-space. Buffer/BC/OH entries pass through numerically unchanged (their
conversion factor is 1); ROI entries are rescaled by that element's own `xnmean²` (on the
diagonal) or by both elements' `xnmean` values (off-diagonal). After conversion, every entry in
`S_post_linear` means the same thing everywhere: the (co)variance of the scale factor `x` itself
— directly comparable cell-to-cell within a lognormal run, and directly comparable to Gaussian
mode's `S_post`, which was already entirely in this form.

**Bookkeeping:**
- Add `"S_post_linear": []` to `results_dict`'s initial dict (alongside `"S_post"`).
- Append `S_post_linear` inside the loop, next to `results_dict["S_post"].append(lns)`.
- Add `dataset.S_post_linear.attrs` / `dataset_mean.S_post_linear.attrs` (`long_name`, `units`)
  next to the existing `S_post` attrs blocks — both the ensemble dataset and the mean dataset
  sections (2 places each, ~lines 377 and ~404 for the pattern to follow).

### 2. `src/inversion_scripts/make_gridded_posterior.py` — no changes needed

Variable selection is `var.startswith("S_post")`, so `"S_post_linear"` will be picked up
automatically once it exists as a same-shaped variable in `inversion_result_ln.nc` — it'll be
gridded and written into `gridded_posterior_ln.nc` (and `_ensemble.nc`) as `S_post_linear`
alongside the existing `S_post` and `A` fields, with no code changes required there.

**Verification once implemented:** spot check that `S_post_linear[i,i] ≈ xnmean[i]² · S_post[i,i]`
for ROI cells, and `S_post_linear[i,i] == S_post[i,i]` exactly for buffer/BC/OH cells (since their
`J` entry is 1).

### 3. `postproc_site_utils.py` / `visualization_notebook.ipynb` — leave alone for now

Don't change what these currently pull (`"S_post"`). Let `S_post` (log-space, as today) and the
new `S_post_linear` (linear-space) coexist so existing analysis notebooks don't silently change
meaning mid-flight. A later, separate follow-up could point `site_footprint_review.ipynb` /
`site_timeseries_review.ipynb` at `S_post_linear` as the field that's actually comparable to
Gaussian-mode `S_post`, once this has been validated on a real lognormal run.

### 4. CLAUDE.md note

Add a new dated section (matching the existing style in `/projects/befa4441/integrated_methane_inversion_v2.3/CLAUDE.md`
— e.g. near the `CleanUpJacobianRuns` / KalmanMode-bugs sections) titled something like:

> ## Lognormal-inversion `S_post` is in log-space for ROI elements — added `S_post_linear`

covering: the mixed-space nature of `lns`/`S_post` in `lognormal_invert.py` (log-space for ROI,
linear for buffer/BC/OH), why it happens (K_prime/Sa are both in ln(x)-space for the nonlinear
Gauss-Newton solve — mathematically correct, not a retrieval bug), that `make_gridded_posterior.py`,
`postproc_site_utils.py`, and `visualization_notebook.ipynb` all treat `S_post` identically
regardless of `LognormalErrors` with no space-aware conversion, and the fix: `S_post_linear`, a
delta-method-converted (`Var(x_i) ≈ xnmean_i² · Var(ln x_i)` on the diagonal, generalized to
off-diagonal covariance entries via an elementwise scaling by each pair of elements' own
conversion factors, evaluated at the posterior mean `xnmean`) linear-scale-factor-space
covariance, added as a sibling field in `inversion_result_ln.nc` / `gridded_posterior_ln.nc`,
directly comparable to Gaussian-mode `S_post`.

## Suggested order of operations when picking this up

1. Implement the `lognormal_invert.py` change only.
2. Validate against a synthetic/toy case (no lognormal run currently saved in scratch as of
   2026-08-06) — confirm the spot-check identities above hold.
3. Run a real lognormal Kalman period end-to-end and confirm `S_post_linear` appears correctly in
   `gridded_posterior_ln.nc` with sane values (e.g. compare a ROI cell's `sqrt(S_post_linear)` as
   a fractional scale-factor uncertainty against the equivalent Gaussian-mode run for a sanity
   check, not an exact-match expectation since the two modes solve genuinely different models).
4. Add the CLAUDE.md note.
5. Only then consider whether to raise this upstream (see below) or update the analysis notebooks.

## Upstream reporting

Not drafted yet — hold off until the fix above has been implemented and validated on a real run.
This is a good candidate for an upstream GitHub issue against `geoschem/integrated_methane_inversion`
once confirmed, similar in spirit to the other pre-existing v2.3 bugs already reported/documented
in CLAUDE.md (e.g. `kf_notebook.ipynb`'s invalid JSON, `visualization_notebook.ipynb`'s
`super_observations_GC.nc` path) — but this one is more of a "missing feature / potential
misinterpretation trap" than an outright crash, so it's worth being more careful about how it's
framed (see conversation notes on drafting this once ready).
