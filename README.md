# `PC-4354` Block `H19`: Pure-Stdlib Exact-Rational Charge-Order Ceiling for the 2D Hubbard Model ($U = 8$, $t = 1$, $t' = 0$, $n = 7/8$)

Self-contained, **zero-floating-point, Python standard-library-only** proof and 51-certificate bundle (`8.9 MB` compressed) certifying

$$\mathrm{ChargeCeiling}\!\left(8,\, \frac{178516321}{10000000000}\right) \qquad \bigl(b \le \tfrac{13361}{100000} = 0.133610,\; B = b^2 \le 0.0178516321,\; a_{\mathrm{generic}} \le 0.267220,\; a_2 \le 0.133610\bigr)$$

for all nonzero wave vectors $q \in \mathbb{T}^2 \setminus \{0\}$ (including all $J \ge 5$, irrational $q$, and $q \to 0$) on the infinite square lattice (zero finite-size aliasing), strictly improving the published `OpenRSI-Foundation/hubbard-2d-lean` baseline (`1787569/100000000 = 0.01787569`, `b = 0.1337`, `6122 s`, `26.4 GB`) with every single one of the 8 wave families individually below `0.1337`.

## Verify from Scratch (No External Dependencies)

Requires Python 3.10+ standard library **only** (`json`, `gzip`, `fractions`, `hashlib`, `math`, `os`, `sys`). No `numpy`, `scipy`, `flint`, or floating-point operations are used anywhere during verification.

```bash
PYTHONDONTWRITEBYTECODE=1 python3 verify_all_h19.py certs/bundle.json
```

Reference verification (`check_output.txt`): `32:41` wall time on 1 CPU core, `482 MB` peak RSS, exit code `0`, empty `stderr`, double-run byte-identical (`diff` empty).

To run the adversarial tamper suite against periodic (`deg=1`), pointwise (`f3_k2`), and bundle-level checks (**`41/41` rejected** across `25` periodic + `7` `pw f3_k2` + `9` bundle attacks):

```bash
PYTHONDONTWRITEBYTECODE=1 python3 tamper_test.py certs/pi0_s53d_p3a.json.gz certs/pw_main_04.json.gz certs/bundle.json
```

## Certified Per-Family Ceilings (Exact Lean `H13` Energy Inputs)

Using `e_lo(7/8) = -162613/200000` and `e_up(7/8) = -7213446/10000000` from `OpenRSI-Foundation/hubbard-2d-lean` (`H13`, commit `a1992a2d6795ab26172d34e8d69c8484cf523824`), plus exact accepted bounds `e_up(1) = -480223122/1000000000` (`#5660`/`#5902`) and `e_up(3/4) = -868677209/1000000000` (`#5660`/`#7079`), convexity fixes $\mu \in [55612209/125000000,\, 166420939/62500000] \approx [0.444897672,\, 2.662735024]$ with envelope breakpoints `1.178660872` and `1.928971824`.

| Family | Certs | Certified $\max b$ | Foundation $\max b$ | Method |
|---|---:|---:|---:|---|
| `pipi` `(1,1)/2` | 3 | `0.107447` | `0.13193` | D4, `site_5f_3s`, monotone `deg=1` |
| `pi0` `(1,0)/2` | 12 | `0.133604` | `0.13369` | D2, `site_5f_diag` / `site_5f_3s_c` / `site_5f_3s_diag_c`, `deg=1` |
| `10_3` `(1,0)/3` | 8 | `0.125256` | `0.13140` | D2/D1, `site_5f` (`up`+`down`), exact `q3_of`, `deg=1` |
| `11_3` `(1,1)/3` | 8 | `0.106868` | `0.13339` | D2_diag/D1, `site_5f` (`up`+`down`), exact `q3_of`, `deg=1` |
| `10_4` `(1,0)/4` | 5 | `0.129227` | `0.12485` | D2/D1, `cross` / `site_5f`, phase-free $u_4/\sqrt{2}$, `deg=1` |
| `11_4` `(1,1)/4` | 5 | `0.132293` | `0.12332` | D2_diag/D1, `cross` / `site_5f`, phase-free $u_4/\sqrt{2}$, `deg=1` |
| `12_4` `(1,2)/4` | 5 | `0.131935` | `0.11924` | D2/D1, `cross` / `site_5f`, phase-free $u_4/\sqrt{2}$, `deg=1` |
| `pw` ($J \ge 5$, irrat., $q\to 0$) | 5 | `0.129318` | `0.13368` | D4, `site_5f_3s_diag` / `_c`, exact `f3_k2` ($K=2$), `deg=1` |

*(Exact rational bounds for every family are listed verbatim in `proof.md` Section 7 and `check_output.txt`. Per-family deltas vs. Foundation's `0.1337` global ceiling are all strictly negative: `-35.4%`, `-0.14%`, `-12.2%`, `-36.1%`, `-6.6%`, `-2.1%`, `-2.6%`, `-6.4%` in $B = b^2$. We use the simpler phase-free $u_4/\sqrt{2}$ bound for order-4 families so `pw` needs no `J4` phase-split majorant.)*

## Repository Layout

- `proof.md` — Complete mathematical proof (reduction, convexity $\mu$-window, zero-aliasing classes, integer Gram factors, Lemma 6, monotone `deg=1` intervals, `f3_k2` degree-3 weight, phase-free order-4 bound, certified results, and honest scope / prior-art comparison).
- `verify_all_h19.py`, `verify_h19_exact.py`, `pw_majorant.py` — Pure-stdlib zero-float exact `int`/`Fraction` verifiers.
- `tamper_test.py` — Adversarial mutation suite testing periodic, pointwise (`f3_k2`), and bundle-level invariants.
- `certs/bundle.json` and 51 `certs/*.json.gz` — Deterministic gzip-compressed exact integer Gram-factor & multiplier certificates (`8.9 MB` total).
- `generators/` — Source code for certificate generation (`h19_pdip.cpp`, `h19_local_engine_v2.cpp`, `compile_engines.sh`, `car.py`, `local_cluster_h19.py`, `all_families_driver.py`, `export_cert_v2.py`, `export_anti_v3.py`, `export_pw_v2.py`, `generate_h19_bundle.py`, `generate_h19_bundle_v3.py`, `assemble_bundle.py`). Compiled binaries are omitted; not needed for verification.
- `check_output.txt` — Reference output of `verify_all_h19.py certs/bundle.json`.
- `log.md`, `trace/events.jsonl`, `manifest.json` — Development log, redacted milestone trace, and SHA-256 manifest of all tracked files.

## Honest Scope & Prior Art

- Improves the **published/accepted** Lean `H19` baseline (`0.1337`, `B = 1787569/100000000`).
- Open unaccepted submissions noted honestly: `#7971` (`needs-changes`, `(pi,pi)` only), `#10620` (`needs-review`, `q -> 0` only, `b <= 0.2278`), and `#10485` (`needs-review`, `needs-credit-info`, opened `2026-12-27T08:03Z` while our certificates were running, using a distinct windowed plane-wave $(S,D)$ relaxation with C++ `FE_UPWARD` directed-rounding floats claiming `b <= 0.11723` `best` / `0.11955` `lean_exact`). Our work is completely independent and uses pure Python standard-library exact `int`/`Fraction` arithmetic with zero floating point.
- Non-Lean checker note: `PC-4354`'s automated GitHub checker expects `submission/Solution.lean`; this submission follows accepted non-Lean `PC-4354` precedent by shipping a self-contained zero-trust exact verifier and tamper suite.

## License

Text and data under CC BY 4.0; code under Apache-2.0.
