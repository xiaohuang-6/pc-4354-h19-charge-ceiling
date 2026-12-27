# Research & Engineering Log — `PC-4354` Block `H19`

All bounds below use 100% exact Lean `H13` energy inputs (`e_lo(7/8) = -162613/200000`, `e_up(7/8) = -7213446/10000000`, `e_up(1) = -480223122/1000000000`, `e_up(3/4) = -868677209/1000000000`), yielding exact convexity window `mu_min = 55612209/125000000` (`0.444898`), `mu_34 = 147332609/125000000` (`1.178661`), `mu_1 = 120560739/62500000` (`1.928972`), `mu_max = 166420939/62500000` (`2.662735`).

## Key Mathematical & Algorithmic Advances

1. **Nonnegative degree-3 pointwise weight (`f3_k2`, $K = 2$, zero majorant):**
   Replaced the piecewise-linear Chebyshev-Bernstein majorant on $s \in [-1, 1]$ with
   $f_3(\cos\theta) = |5 + 8e^{i\theta} + 8e^{2i\theta} + 5e^{3i\theta}|^2 / 288 \in [0, 169/72]$,
   yielding the exact closed-form rational bound $b \le \frac{249}{144} C_0' + \frac{89}{144} C_1'$ for all $J \ge 5$, all irrational $q$, and $q \to 0$ (weight ratio $89/144 \approx 0.6181$).
2. **Phase-free order-4 bound (`objective = "up"`):**
   Since $\max_j (2b\cos(\frac{\pi}{2}j + \alpha)) \ge \sqrt{2}\,b$ for every $\alpha \in \mathbb{R}$, certifying $n_0 - 7/8 \le u_4$ gives $b^2 \le u_4^2 / 2$ for all phases simultaneously, eliminating the `J4` phase-split majorant from the pointwise family.
3. **Exact order-3 `q3_of` tightening:**
   Using zero-sum $\delta_0 + \delta_1 + \delta_2 = 0$, tightened $(u, d)$ to $u_{\mathrm{eff}} = \min(u, 2d)$ and $d_{\mathrm{eff}} = \min(d, 2u)$ so $b^2 \le (u_{\mathrm{eff}}^2 - u_{\mathrm{eff}} d_{\mathrm{eff}} + d_{\mathrm{eff}}^2)/3$ is exact across all feasible ranges.
4. **Monotone continuum-$\mu$ certificates (`degree = 1`):**
   Using $K_p(\mu_1) = K_p(\mu) + (\mu_1 - \mu) G_p \succeq 0$ and $K_h(\mu_0) = K_h(\mu) + (\mu - \mu_0) G_h \succeq 0$ for all $\mu \in [\mu_0, \mu_1]$, replaced `degree = 2/3` mixed-term SDPs with a single block-diagonal PSD certificate per interval (`3x` smaller and faster, zero interval blowup).
5. **Antisymmetric stationarity $Z$ & NN-bond 5-fermion / 3-site backflow operators:**
   Added exact $\mu$-independent constraints $[H, O_a^\dagger O_b] = 0$ and $[H, O_a O_b^\dagger] = 0$ alongside D4/D2-symmetric site-centered operator levels (`site_5f`, `site_5f_diag`, `site_5f_3s_c`, `site_5f_3s_diag_c`).
6. **Solver upgrade (`h19_pdip.cpp` v4):**
   Pure dynamic BLAS/LAPACK linking (eliminating static OpenBLAS/LibSci contention), `dsyrk_` lower-triangle Schur assembly, finer regularization ladder `{1e-15..1e-7}` with adaptive `last_ri` reset at small $\mu$, and up to 4 `dsymv_` iterative refinement steps.

## Caught & Fixed Issues

- **`ir_by_sub` on site-centered order-3/4 families (`10_3s..12_4s`):** Sublattice 1 carries reflection-only `D1` rather than `D2` (`10_3`, `11_3`, `10_4`, `11_4`, `12_4`); fixed in `export_cert_v2.py` and `export_anti_v3.py`. Early pre-fix probes were discarded.
- **Wide non-joint `degree = 2` intervals (`pipi` `0.533`, `1.132`):** Replaced with monotone `degree = 1` certificates, dropping `pipi` across the full window to `0.107447`, `0.098736`, `0.085739`.
- **Pointwise TI shift sign (`shift_ti = max(0, -q_lo)` → `-q_lo`):** When $q_{\mathrm{lo}} > 0$ (e.g. $+0.0442$ on `pw_main_04`), clamping threw away $+0.104$ of valid margin. Fixed in all four branches of `verify_h19_exact.py` and updated `proof.md` to match.
- **Stale elevated Cholesky regularization (`rp = 7.6e-6` on `pw_main_04`):** `last_ri` only decremented by 1 per iteration and refinement ran once. Fixing both in `h19_pdip.cpp` dropped `rp` from `7.60e-6` to `5.55e-8` and `l1` from `1.49e-2` to `1.01e-3`.
- **Six exact sign-duplicate pairs (`o_1 = -o_2`) in `site_5f_3s` / `site_5f_3s_diag`:** The loop over `c_dag(0,0,0) c_ann(x,y,0) c_ann(u,v,0)` included both `(x,y),(u,v)` and `(u,v),(x,y)`, creating `null = 6` exact rank deficiency that blew Gram-factor entries up to `max|U|/S = 714.5` (`pi0`) and `145.2` (`pw`), causing `NT failed` and `l1 = 4.45e-3`. Canonicalizing `(x, y) < (u, v)` in `site_5f_3s_c` (136/136 full rank) and `site_5f_3s_diag_c` (152/152 full rank) preserved 100% of the operator span, dropped `max|U|/S` to `1.05..1.26`, cut `l1` by `71x` (`4.45e-3 -> 6.28e-5`), dropped `pw_main_04` to `0.129318` (`st=0, gap=1.2e-10, l1=4.69e-5`), and dropped `pi0_s53_01a` from `0.137557` to `0.133181`.

## Final Certified Bundle (`certs/bundle.json`, 51 Certificates, `8.9 MB`)

- `pipi`: `0.107447` (`[0.4449, 1.1787]`), `0.098736` (`[1.1787, 1.9290]`), `0.085739` (`[1.9290, 2.6627]`) — max `0.107447` (`-35.4%` in $B$ vs. Foundation `0.1337`).
- `pi0`: `0.124388`, `0.131462`, `0.133180`, `0.133074`, `0.133281`, `0.133498`, `0.133604`, `0.133584`, `0.133588`, `0.132866`, `0.126284`, `0.121127` — max `0.133604` (`-0.14%` in $B$ vs. `0.1337`).
- `10_3` (`site_5f`, exact `q3_of`): `0.123308`, `0.125255`, `0.125099`, `0.120605` — max `0.125256` (`-12.2%` in $B$ vs. `0.1337`).
- `11_3` (`site_5f`, exact `q3_of`): `0.106868`, `0.102772`, `0.100168`, `0.097085` — max `0.106868` (`-36.1%` in $B$ vs. `0.1337`).
- `10_4` (`cross` + `site_5f`, phase-free $u_4/\sqrt{2}$): `0.115638`, `0.129226`, `0.118364`, `0.125426`, `0.128034` — max `0.129227` (`-6.6%` in $B$ vs. `0.1337`).
- `11_4` (`cross` + `site_5f`, phase-free $u_4/\sqrt{2}$): `0.119704`, `0.132292`, `0.121029`, `0.127561`, `0.123537` — max `0.132293` (`-2.1%` in $B$ vs. `0.1337`).
- `12_4` (`cross` + `site_5f`, phase-free $u_4/\sqrt{2}$): `0.119429`, `0.131934`, `0.120190`, `0.125136`, `0.118793` — max `0.131935` (`-2.6%` in $B$ vs. `0.1337`).
- `pw` (`f3_k2`): `0.090847`, `0.109792`, `0.120353`, `0.126135`, `0.129318` — max `0.129318` (`-6.4%` in $B$ vs. `0.1337`).
- Standalone zero-float pure-stdlib verification (`verify_all_h19.py certs/bundle.json`): `PROVED!`, `b_target = 13361/100000` (`0.133610`), `B_target = 178516321/10000000000` (`0.0178516321`), `32:41` single-core wall time, `482 MB` peak RSS, empty `stderr`.
- Double-run reproducibility (`check_output.txt` vs. independent second Slurm run): byte-identical (`diff` empty).
- Adversarial tamper suite (`tamper_test.py` across `pi0_s53d_p3a.json.gz`, `pw_main_04.json.gz`, and `certs/bundle.json`): **`41/41` rejected** (`25/25` periodic `deg=1` + antisymmetric `Z`, `7/7` `pw f3_k2`, `9/9` bundle SHA-256 / family / coverage gap / `b_target` / energy-envelope / `mu_window`).
- Note on open unaccepted prior art: `#7971` (`needs-changes`, `(pi,pi)` only), `#10620` (`needs-review`, `q -> 0` only, `b <= 0.2278`), and `#10485` (`needs-review`, `needs-credit-info`, opened `2026-12-27T08:03Z` while final certificates were running; distinct windowed plane-wave `(S,D)` + C++ `FE_UPWARD` float method claiming `0.11723` / `lean_exact 0.11955`). Our submission independently improves the published/accepted Lean `H19` baseline (`0.1337`) using zero floating point and pure Python stdlib.
