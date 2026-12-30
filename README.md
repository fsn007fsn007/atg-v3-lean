# Lean 4 formalisation — Arithmetic Tensor Geometry, Version 3

Lean 4 (`v4.38.0-rc1`) + Mathlib (`v4.38.0-rc1`) formalisation of the
combinatorial results of *Arithmetic Tensor Geometry, Version 3*
(F. Alasmari), doi:[10.5281/zenodo.25802873](https://doi.org/10.5281/zenodo.25802873). The local–global threshold of Version 2 is formalised
separately in
[integral-diagonal-tensors-lean](https://github.com/fsn007fsn007/integral-diagonal-tensors-lean).

All theorems below are proved with **no `sorry`** and depend only on the
standard axioms `propext`, `Classical.choice`, `Quot.sound`
(see `Axioms.lean`).

## Theorems

| Paper | Lean name | File |
|---|---|---|
| Theorem gns: the two-level core `G_{N,S}` is 3-completely mixable (`N ≥ 2`, `N ≤ S ≤ 3N/2`) | `ATG.Mix.gns` | `ATG/GnsLarge.lean` |
| Theorem gen_pww (3-CM conclusion): every concave ℚ-valued pmf on `{0,…,N}` with `3·mean = S ∈ ℤ` is 3-completely mixable | `ATG.Mix.gen_pww` | `ATG/Pww.lean` |
| Log-concavity of `x ↦ S(n,k−x)/x!` for `n ≥ 1` (the occupancy pmf up to a positive constant) | `ATG.EmptyBins.logConcave` | `ATG/EmptyBins.lean` |
| Robbins–Stirling bound `n! ≤ √(2πn) (n/e)^n e^{1/(12n)}`, `n ≥ 1` | `ATG.Robbins.factorial_le_robbins` | `ATG/Robbins.lean` |
| Green identity generating the interval-concave cone (simpliciality not formalised) | `ATG.Cone.green_identity` | `ATG/Cone.lean` |

### Definition of complete mixability used

`ATG.Mix.CM3 S p` is a sum-`S` analogue of the combinatorial notion of
Wang–Wang (2011, Definition 2.3; they use sum 0): there are finitely many
integer triples `t` with `t₁ + t₂ + t₃ = S` and
weights `w_t ≥ 0` such that `3·p(x) = Σ_t w_t · #{i : tᵢ = x}` for every
`x ∈ ℤ`. Not formalised here: the equivalence with the probabilistic
definition (Wang–Wang, Lemma 2.5), and the extension from ℚ-valued to
real-valued pmfs (it follows by convexity, since the feasible polytope has
rational vertices).

`gen_pww` needs no range hypothesis on `S`: on the true support
`[a, a+M]` the bound `S − 3a ∈ [M, 2M]` is proved (`ATG.Mix.mean_range`).
The general form `ATG.Mix.pww_main` asks for concavity on the support
interval only. The paper's bound of at most `max(1, N)` atoms is not
formalised; only the 3-CM conclusion is.

### Not formalised

* the analytic interval bounds (Theorems E, F, G), proved in the paper with
  40-digit `mpmath.iv` interval arithmetic outside Lean;
* the Zero-LP certificates (exact-integer for `4 ≤ k ≤ 150`; floating-point,
  computationally verified, for `151 ≤ k ≤ 146,000`);
* the cited Lovitz–Petrov theorem.

## File overview

* `ATG/Robbins.lean`, `ATG/EmptyBins.lean`, `ATG/Cone.lean` — Robbins bound, log-concavity, Green identity.
* `ATG/Mix.lean` — definition `CM3`; closure under nonnegative combination, shift, reflection.
* `ATG/Gns.lean` — `G_{N,S}`, reduction to a flat marginal, cases `S ∈ {N, N+1}`.
* `ATG/GnsSeq.lean`, `ATG/GnsLarge.lean` — explicit construction for `S − N ≥ 2`, Theorem gns.
* `ATG/PwwMean.lean` — strict mean range via the Green identity.
* `ATG/Pww.lean` — peeling induction, Theorem gen_pww.
* `PaperLib/`, `TauCeti/` — vendored dependencies (see `NOTICE`).
* `verification/` — the computational verification scripts cited in the paper, with their results (see `verification/README.md`). Not part of the Lean build.

## Build

```
lake exe cache get
lake build
lake env lean Axioms.lean
```

## Licence

Apache-2.0 (`LICENSE`). Vendored third-party code: see `NOTICE` and
`third_party_licenses/`.

## AI disclosure

The Lean code in this repository was written with the assistance of
Claude Code (Anthropic). The mathematics of the paper was developed with
Gemini Neon (Google). The author reviewed the results and is responsible
for them.
