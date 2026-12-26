# Thermal state

## What this page checks

This page checks the temperature profile of a planet. Validation means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. The page has 3 parts:

- **Adiabat integration (7 tested cases).** Zalmoxis integrates the adiabat, the temperature profile along which the entropy is constant. Every adiabatic structure of Zalmoxis takes its temperature from this integration, and so does the first structure solve of a PROTEUS start-up with Zalmoxis in an adiabatic temperature mode. A test runs each case, and each case has a plot pair. [How the adiabat is integrated](../Explanations/adiabat_integration.md) explains the method.
- **Heat of accretion (3 tested cases).** The energies that a growing planet releases, the heat that rock and iron take up, and the start temperature, from `zalmoxis.energetics`. [The temperature of a planet after accretion](../Explanations/accretion_start.md) explains the method. PROTEUS takes the start temperature of its accretion mode from these calculations.
- **Initial thermal state (3 script cases).** The temperature at the core-mantle boundary (CMB) and at the surface right after accretion, as a function of the planet mass and the material properties. These figures come from scripts: no test asserts them and CI does not run the scripts.

Each tested case says why the check exists, what it tests, how we know the right answer and why it matters, and ends with a box "Test details". Each script case has the same parts for a comparison and ends with a box "Script details". The [overview](index.md) lists every case of the tab.

## Adiabat integration on smooth gradients

**Why this check exists.** A wrong step formula or a sign error in the outward integration gives an error that does not fall as the square of the step size. The test fails for a first-order step, which gives an order near 1.

**What it tests.** `compute_adiabatic_temperature` runs on a stub planet: 31 nodes from 360 GPa to 2 bar, with no structure solve, and with the adiabatic gradient $\nabla_\mathrm{ad}$ given as a function. $T_a$ and $P_a$ are the temperature and the pressure at the anchor node. There are 3 cases, with $a = 0.1$ and $b = 0.05$: a constant $\nabla_\mathrm{ad} = 0.1$; $\nabla_\mathrm{ad} = a \sqrt{T_a / T}$, which depends on the temperature; and $\nabla_\mathrm{ad} = a + b \cos(\ln P)$, which depends on the pressure. Each case runs with the surface anchor and with the CMB anchor, at the substep limits $h$ = 0.04, 0.02, 0.01, 0.005 and 0.0025 in $\ln P$.

**How we know the right answer.** Each case has an exact solution: $T = T_a (P/P_a)^{0.1}$; $T = T_a \left(1 + a \ln(P/P_a)/2\right)^2$; and $\ln T = \ln T_a + a \ln(P/P_a) + b (\sin \ln P - \sin \ln P_a)$.

**Why it matters.** This integration sets the temperature of every adiabatic structure of Zalmoxis, and of the first structure solve of a PROTEUS start-up with Zalmoxis in an adiabatic temperature mode.

![Largest relative temperature error against the substep size for 2 smooth gradients and 2 anchors, with a slope-2 guide](../assets/validation/adiabat_midpoint_order.svg#only-light){ width="80%" }
![Largest relative temperature error against the substep size for 2 smooth gradients and 2 anchors, with a slope-2 guide](../assets/validation/adiabat_midpoint_order_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x axis is the substep size in $\ln P$ and the y axis the largest relative error in $T$ over the nodes; both are logarithmic. Each line is one case with one anchor, and the dotted line has slope 2. The test asserts that each line has a slope from 1.9 to 2.1 between neighbour points. The constant case is exact to round-off and is not drawn. A pass means that every line runs parallel to the dotted line.

??? info "Test details"
    - Reference: the closed-form solutions above (analytical).
    - Tolerance: order 1.9 to 2.1 between successive $h$; relative $10^{-12}$ for the constant gradient at every node.
    - Test id: `tests/test_adiabatic.py::TestMidpointAdiabat::test_midpoint_is_second_order`, `::test_constant_nabla_is_exact`.
    - Command: `pytest -o "addopts=" tests/test_adiabatic.py -k "second_order or constant_nabla"`.

## Adiabat integration on real profiles

**Why this check exists.** On the PALEOS tables $\nabla_\mathrm{ad}$ has kinks, so the order of the smooth cases does not carry over. A substep limit that is too large, or a wrong mixture for a segment, puts the temperature off by more than 1 K, and the test fails. A second test fails when a default call takes another number of substeps.

**What it tests.** It uses 6 stored structures of real solves: 4 starts of `input/default.toml` at 2515 K, with the surface anchor and a padded top, and the PROTEUS initial structure setups `all_options` and `dummy`, with the CMB anchor. On each, the temperature of a default call is compared with an independent integration at every node that the integration sets: all nodes with the surface anchor, and the CMB node outward with the CMB anchor. The second test counts the reads of $\nabla_\mathrm{ad}$ in a default call: 2 per substep, with $\lceil |\Delta \ln P| / 0.0025 \rceil$ substeps per segment.

**How we know the right answer.** The reference integrates the same equation with `scipy.integrate.solve_ivp` (the adaptive DOP853 method) at a relative tolerance of $10^{-13}$, on the same nodes and with the same rules: the mixture of each segment, the cut of a segment at the CMB (the stored profiles hold no inner core; the unit tests of the cut check the ICB), the 1 bar floor, the padded top and the caps. It shares no step code with Zalmoxis, and the test checks it against a second integration, RK45 at the same tolerance, to 0.01 K.

**Why it matters.** These are the temperature profiles of the default configuration and of the PROTEUS start-up.

![Temperature against pressure for default start 0: forward Euler step, midpoint, DOP853 reference and the iron melting curve in the core](../assets/validation/adiabat_real_profile.svg#only-light){ width="80%" }
![Temperature against pressure for default start 0: forward Euler step, midpoint, DOP853 reference and the iron melting curve in the core](../assets/validation/adiabat_real_profile_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The plot shows $T$ in K against $P$ for default start 0. The test asserts that the midpoint line lies within 1 K of the dotted DOP853 reference at every node; at this scale the 2 lines lie on each other. The dashed line is a forward Euler step: one first-order step in $P$ per node, from `forward_euler` in `tools/validation/adiabat_profiles.py`, with the padded top shell held isothermal. The test asserts only that it lies at least 5 times, and more than 2 K, farther from the reference than the midpoint line; its largest error is about 300 K with PALEOS v2. The grey line is context: the iron melting curve of Anzellini et al. (2013)[^cite-anzellini2013] at core pressures (`zalmoxis.melting_curves.iron_melting_anzellini13`). A pass means that the midpoint line lies on the dotted reference.

The largest difference from the reference on each PALEOS v2 profile, against the test bound of 1 K:

| Profile | macOS 26, arm64, Python 3.12 |
|---|---|
| default starts 0 to 3 | 0.1580, 0.1670, 0.1486, 0.1981 K |
| PROTEUS `all_options` | below 0.0001 K |
| PROTEUS `dummy` | below 0.0001 K |

The values depend on the platform at the level of round-off, so a plot of them cannot match on every platform; the test asserts the 1 K bound and prints the values.

**Known limits.**

- **What the test covers.** The test integrates on 6 stored structures and runs no structure solve. Their structure solves used a forward Euler adiabat, so they differ a little from the structures that a solve with the midpoint adiabat returns. The Test details box names the source commit.
- **The Euler line.** It differs from the reference by its first-order step error and by its isothermal top shell, and is a visual comparison only. Where the core meets the iron melting curve, the integration itself departs from a core at constant entropy ([known limits](../Explanations/adiabat_integration.md#known-limits-of-the-integration)).

??? info "Test details"
    - Reference: `scipy.integrate.solve_ivp` (DOP853), relative tolerance $10^{-13}$, absolute $10^{-15}$, checked against RK45 at the same tolerances to 0.01 K.
    - Profiles: `tests/data/adiabat_profiles.npz`, written by `python -m tools.validation.adiabat_profiles write` at the commit in its `meta['_source']['commit']` (a JSON string in the `meta` array). The write checks that the stored call gives the temperature of each solve bit for bit, and stores the result of `forward_euler` (same module) as `T_euler`.
    - Euler line: the test compares `forward_euler` with `T_euler`.
    - Tolerance: 1 K at every node that the integration sets; no read of a missing or non-positive gradient; the exact read count of a default call.
    - Test id: `tests/test_adiabat_real_profiles.py::test_midpoint_adiabat_meets_the_reference_on_real_profiles`, `tests/test_adiabatic.py::TestMidpointAdiabat::test_default_call_uses_the_0p0025_substeps`.
    - Command: `pytest -o "addopts=" tests/test_adiabat_real_profiles.py -k reference_on_real_profiles`.

## Temperature across 1 bar

**Why this check exists.** If the integration skipped every segment with an end below $10^5$ Pa, the top temperature would jump when the surface pressure crosses 1 bar between passes, and with the surface anchor the whole profile would move. The test fails for any step larger than 0.01 K.

**What it tests.** The stored `dummy` structure, whose top lies near 1 atm, gets 41 top pressures from 0.9 to 1.1 bar; the test runs both anchors on each. Unit tests on a stub planet check the same rule against the exact solution for a constant gradient, for top pressures from 0.5 to 2 bar, and check that a padded top ($P = 0$) gives the profile of a top at 1 Pa and at $10^5$ Pa.

**How we know the right answer.** For a solid or a liquid, $\nabla_\mathrm{ad}$ is close to zero below 1 bar, so the true adiabat changes the temperature there by about 0.002 K ([How the adiabat is integrated](../Explanations/adiabat_integration.md#low-pressure-padded-tops-missing-gradients-and-caps)). A correct profile therefore changes smoothly with the top pressure.

**Why it matters.** The PROTEUS `dummy` setup has a surface pressure of 1 atm. A jump at 1 bar would move its top node by about 46 K between passes and between starts that differ only by round-off.

![Top node temperature against the top pressure from 0.9 to 1.1 bar, step skipped below 1 bar and midpoint with the 1 bar floor](../assets/validation/adiabat_low_pressure.svg#only-light){ width="80%" }
![Top node temperature against the top pressure from 0.9 to 1.1 bar, step skipped below 1 bar and midpoint with the 1 bar floor](../assets/validation/adiabat_low_pressure_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x axis is the top pressure in bar, and the y axis the top node temperature minus its value at 1.1 bar, with the CMB anchor. The dashed line is a step that is skipped below 1 bar, computed in the test: it jumps by about 46 K at 1 bar. The solid line is the midpoint integration with the 1 bar floor and stays flat. The test asserts that no node of the solid profile changes by more than 0.01 K between neighbour points, and that the dashed line jumps by more than 10 K. A pass means a flat solid line.

??? info "Test details"
    - Reference: continuity in the top pressure; the exact solution $T = T_a (P'/P'_a)^{0.1}$ with $P' = \max(P, 10^5\,\mathrm{Pa})$ for the stub planet.
    - Tolerance: 0.01 K between neighbour top pressures at every node; relative $10^{-12}$ for the stub planet; exact equality for the padded top.
    - Test id: `tests/test_adiabat_real_profiles.py::test_temperature_is_continuous_across_one_bar`, `tests/test_adiabatic.py::TestMidpointAdiabat::test_low_pressure_rule_follows_the_floored_adiabat`, `::test_padded_top_integrates_like_the_floor`.
    - Command: `pytest -o "addopts=" tests/test_adiabat_real_profiles.py tests/test_adiabatic.py -k "one_bar or floored_adiabat or padded_top"`.

## Temperature lookup over the top cell

**Why this check exists.** Without the shell, the temperature table holds only the 2 ends of the top cell. The lookup then follows a straight line in $\log_{10} P$, and a solve that pads or not by round-off reads different temperatures above 1 bar. The tests fail when the lookup leaves the adiabat by more than 0.3 K, or moves with the padding of the top; the layer-boundary test fails when the shell does not change layer at the pressure where the adiabat cuts the cell, so that it misses the temperature of the next node.

**What it tests.** The density solve reads the temperature from a table of the adiabat against $\log_{10} P$, built on the nodes of the pass before. The top cell, from the top of the planet to the next node, spans 2 to 4 decades in pressure with no node inside, so the table gets the shell there: 64 pressures with the adiabat over the cell ([How the density solve reads the temperature over the top cell](../Explanations/adiabat_integration.md#how-the-density-solve-reads-the-temperature-over-the-top-cell)). Each test builds the table as the solve does, on stored structures, and reads it over the top cell:

- **Unpadded tops.** The 2 PROTEUS profiles, with their own tops at $1.2 \times 10^5$ and $5 \times 10^6$ Pa, and default start 0 with its top node set to $1.2 \times 10^5$ and $9.09 \times 10^4$ Pa.
- **Padded or not.** Default start 0 (surface anchor) and the 2 PROTEUS profiles (CMB anchor), each with its top node set to $P = 0$ (padded), 1 Pa, $10^5$ Pa and 1 atm; the test compares the lookups above 1 bar.
- **Layer boundary in the top cell.** A water layer from the middle of the top cell outward, with the EOS `Seager2007:H2O` (no temperature dependence) or `PALEOS:H2O`: on an unpadded top with the surface anchor, and on a padded and an unpadded top with the CMB anchor. Over an unpadded cell each shell point must take its enclosed mass from $P$ linear in $m$ between the 2 nodes, the rule of the [ice boundary](#the-adiabat-across-the-mantle-and-ice-boundary), with the boundary pressure as one more point.
- **Unit tests and a smoke test.** They check where the shell starts and ends, which node gives the shell its mixture, and that the solve passes the right masses and direction to the table. The Test details box lists them.

**How we know the right answer.** The test integrates $d \ln T / d \ln P = \nabla_\mathrm{ad}$ again with an independent solver (`scipy.integrate.solve_ivp`, DOP853), from the top temperature over the cell. Over an unpadded cell with a layer boundary it changes mixture at the boundary pressure, $P$ linear in $m$ between the 2 nodes; otherwise it uses the layer of the node whose mixture the adiabat of the solve takes over the cell, found with its own copy of the anchor rule. A layer without a T-dependent EOS, such as `Seager2007:H2O`, has no adiabatic gradient, so there the adiabat holds $T$. For a top below 1 bar the adiabat holds $T$ constant there, so the padded table and the tables of tops at 1 Pa and 1 bar must agree to round-off. Where a layer boundary lies inside the cell, the shell integrated on to the next node must give the temperature of that node, which the adiabat of the solve integrates over the same cell.

**Why it matters.** The top-cell temperature enters the density of the outer mantle where the EOS table covers it. On the stored PROTEUS solves its effect on the structure is small: the shell moves the CMB pressure of the initial-structure solves by at most $4.5 \times 10^{-6}$ (relative) and the radius of the grid start-up solves on the numpy path by at most $2 \times 10^{-8}$.

![Temperature against pressure over the top cell of the PROTEUS dummy profile: lookup, independent integration and a straight line in log10 P](../assets/validation/adiabat_top_cell_lookup.svg#only-light){ width="80%" }
![Temperature against pressure over the top cell of the PROTEUS dummy profile: lookup, independent integration and a straight line in log10 P](../assets/validation/adiabat_top_cell_lookup_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the pressure in Pa over the top cell of the PROTEUS `dummy` profile, and the y-axis the temperature in K. The solid line is the lookup of the solve and the dotted line the independent integration; the test asserts that they lie at most 0.3 K apart, and they lie on each other. The dashed straight line in $\log_{10} P$ between the ends of the cell is context: the lookup without the shell, up to 30.1 K away with PALEOS v2. A pass means that the solid and dotted lines meet. The test makes this plot only with `--validation-plots`.

Measured values with PALEOS v2:

| Case | Quantity | Measured | Test bound |
|---|---|---|---|
| `dummy`, `all_options` | lookup from the independent integration | 0.107 K, 0.032 K | 0.3 K |
| default start 0, top at $1.2 \times 10^5$ / $9.09 \times 10^4$ Pa | lookup from the independent integration | 0.0775 K, 0.0806 K | 0.3 K |
| the 6 stored profiles, as stored and padded | shell end from the next node | at most 4.1e-7 K | $10^{-5}$ K (unpadded cases above) |
| water layer, `Seager2007:H2O`: surface anchor; CMB anchor unpadded, padded | shell end from the next node; lookup | 8.86e-8, 8.69e-8, 0 K and 0.0772, 0.107, 1.36e-12 K | $10^{-5}$ K; 0.5 K |
| water layer, `PALEOS:H2O`, surface anchor | shell end from the next node; lookup | 5.44e-7 K and 0.273 K | $10^{-5}$ K; 0.5 K |
| water layer, `PALEOS:H2O`, CMB anchor, unpadded and padded | shell end from the next node; lookup | 3.13e-6 and 3.99e-6 K for the shell, 0.246 and 0.266 K for the lookup | $10^{-4}$ K; 0.5 K |
| tops at $P = 0$, 1 Pa, $10^5$ Pa / 1 atm, default start 0 | lookup above 1 bar from the padded one | 0 / 0.00127 K | $10^{-9}$ K / 0.01 K |
| the same, `dummy` and `all_options` | lookup above 1 bar from the padded one | 0 / 0.00170 K and 0.00150 K | $10^{-9}$ K / 0.01 K |

Measured once and not asserted: with a padded top, against a table with 4096 shell points, the largest difference of the lookup is about 0.08 K on `input/default.toml` at 2515 K and 0.1 K with a 3871 K WolfBower surface; the shell takes 0.53 to 0.68 % of the run time of a PROTEUS initial-structure solve.

**Known limits.**

- **JAX path.** On the JAX path the shell moves only the returned top-node temperature of the grid start-up solves, by up to 1.4 K; their structure stays the same bit for bit. The reason is the table: their top cells lie near 5640 K, and from $1.2 \times 10^5$ to $10^9$ Pa the PALEOS MgSiO$_3$ table gives the same density at 5000 K and above. It sets a temperature above its upper limit at that pressure to that limit (4882 K at $1.2 \times 10^5$ Pa).
- **The cell below a padded top cell.** With a padded top, the shell covers the cell from 1 bar to the outermost node with a positive pressure only. The next cell, from that node to the node below it, stays a straight line in $\log_{10} P$ as every cell between 2 nodes does, and it is the widest of them near the top. On the 4 padded default starts it spans 1.08 to 1.16 GPa to 2.30 to 2.38 GPa, and the lookup there lies at most 2.74, 2.92, 2.80 and 2.75 K from an independent integration from the temperature of the outermost node with a positive pressure. This is in every padded solve of `input/default.toml`; the tests on this page do not bound it.

??? info "Test details"
    - Reference: `scipy.integrate.solve_ivp` (DOP853), relative tolerance $10^{-12}$ and absolute tolerance $10^{-14}$ on $\ln T$, from the top temperature, changing mixture at the boundary pressure over an unpadded cell with a water layer and otherwise in the layer of the node whose mixture the adiabat of the solve takes over the cell; the padded table for the tops at 1 Pa, $10^5$ Pa and 1 atm; the temperature of the next node with the water layer.
    - Tolerance: 0.3 K over the top cell; the shell end to $10^{-5}$ K of the next node, also with the water layer except `PALEOS:H2O` with the CMB anchor ($10^{-4}$ K), and the lookup within 0.5 K with the water layer; $10^{-9}$ K for the tops at 1 Pa and $10^5$ Pa and 0.01 K for the top at 1 atm against the padded top.
    - Test ids: `tests/test_adiabat_real_profiles.py::test_the_lookup_follows_the_adiabat_over_an_unpadded_top_cell`, `::test_the_top_cell_lookup_does_not_flip_with_the_padding`, `::test_the_top_cell_shell_meets_the_next_node_across_a_layer_boundary`; `tests/test_adiabatic.py::TestAdiabatTable` (unit tier, among them `::test_an_unpadded_top_cell_gains_the_shell`, `::test_an_unpadded_top_at_or_near_the_floor`, `::test_the_shell_takes_the_masses_of_the_rule_over_the_cell`, `::test_the_ice_boundary_pressure_is_one_more_shell_point`, `::test_table_property_over_profiles` and `::test_a_padded_top_keeps_the_table_of_the_padded_rule`); `tests/test_accepted_on.py::test_the_solve_gives_the_table_the_masses_and_the_direction_of_its_adiabat` (smoke).
    - Unit-test checks: where the shell starts and ends, also at 1 bar, within $10^{-9}$ of it and 1 ULP (unit in the last place, the smallest step between 2 floating-point numbers) below it; the masses the shell takes over an unpadded cell and the node whose mass it takes over a padded one for each anchor, the boundary pressure as one more shell point, and that the table stays inside the node array on pressures out of node order (a guard; a solve gives pressures that fall outward); and that the table of a padded top with the surface anchor is, bit for bit, the nodes plus the shell from 1 bar. With the CMB anchor the padded shell takes the mass of the padded node; the table is the same when the 2 nodes of the top cell lie in one layer, as on both PROTEUS profiles. A smoke test checks that the solve gives the table the enclosed masses and the direction of its adiabat.
    - Command: `pytest -o "addopts=" tests/test_adiabat_real_profiles.py -k "top_cell"`; add `--validation-plots` to write the plot.

## The adiabat across the mantle and ice boundary

**Why this check exists.** A fault where the integration crosses the boundary between the mantle and an ice layer gives wrong temperatures below it. A test fails for each of 3 faults (the cases and the table test are defined under "What it tests"):

- **No cut of the node segment that holds the boundary** (case A fails). The segment takes one mixture over its whole length, and every node beyond it misses the adiabat. On the stored profiles of case B with PALEOS v2, the largest error ranges from 6.83 K to about 9290 K.
- **A cut at the wrong pressure** (case B2 fails with the cut at $\ln P$ linear in $m$). The 2 layers trade a part of the segment.
- **A temperature table that holds only the nodes** (the table test fails without the boundary point). Its lookup inside the segment runs straight over the change of slope.

**What it tests.**

- **Case A, stub planet.** `compute_adiabatic_temperature` on 31 nodes from 360 GPa to 2 bar with a constant $\nabla_\mathrm{ad}$ per layer: 0.2 in the mantle, 0.1 or none (a T-independent layer) in the ice, and an inert core. The boundary lies in the middle of the 1st, 2nd, 5th or 20th node segment from the top, with the surface and the CMB anchor. A Hypothesis test puts it at any fraction of any segment, on a node included. 2 more property tests check that a 2-layer profile does not change with `core_mantle_mass`, and that a mantle thinner than one segment keeps the profile falling outward with every piece in pressure order.
- **Case B, stored profiles.** An H2O layer is put on 2 stored 2-layer structures for the temperature only, from the middle of a node segment outward: the top cell of default start 0 with its top at $1.2 \times 10^5$ Pa (surface anchor), the top cell of the PROTEUS `dummy` profile (CMB anchor), and the 2nd, 5th, 20th and 40th segment of default start 0, each with `PALEOS:H2O` and `Seager2007:H2O`. The test keeps the stored pressures and masses. With `PALEOS:H2O` and the surface anchor, it sets the surface to 1300 K so the mantle stays inside the mantle tables of PALEOS v1.3 and v2.
- **Case B2, boundary pressure.** The same 12 cases against a reference whose boundary pressure comes from hydrostatic equilibrium.
- **The table inside the boundary segment.** The temperature table of the density solve, built as the solve does, read at 400 pressures inside the segment that holds the boundary, for the 2nd to the 40th segment.
- **Case C, solved planets.** 1 $M_\oplus$ with a core mass fraction of 0.325 and an ice layer of 0.1 of the planet mass, PALEOS iron and MgSiO$_3$, a 300 K surface and 150 nodes, each accepted on the full adiabat. One test uses a `Seager2007:H2O` layer; a second test uses a `PALEOS:H2O` layer, whose ice follows the H$_2$O adiabat inward from 300 K. Each test records the inputs of the last adiabat of its solve, on the pressures of the accepted structure, and runs the DOP853 reference of case B on them, with and without the cut.

**How we know the right answer.**

- **Case A.** With a constant $\nabla_\mathrm{ad}$ per layer the adiabat is the power law $T = T_a (P/P_a)^{\nabla_\mathrm{ad}}$ in each layer, joined at the boundary pressure, where $P$ is linear in the enclosed mass $m$ between the 2 nodes. The midpoint rule in $\ln P$ is exact for a constant $\nabla_\mathrm{ad}$, so every node must meet the closed form to round-off.
- **Case B.** The DOP853 reference of [Adiabat integration on real profiles](#adiabat-integration-on-real-profiles), which also cuts the segment at the ice boundary with $P$ linear in $m$. It takes the boundary pressure of the code, so it checks the integration across the cut, not where the cut lies.
- **Case B2.** The reference takes its boundary pressure from $\mathrm{d}P/\mathrm{d}m = -G m / (4 \pi r^4)$, integrated inward from the outer node of the segment with $r^3$ linear in $m$ (constant density over the segment). Integrated on to the inner node, it meets the stored node pressure within $1.9 \times 10^{-4}$ (relative). The case checks where the cut lies; the bounds lie above the measured miss of $P$ linear in $m$. A further test drops a node of a top segment and predicts its pressure from its 2 neighbours at its own mass: $P$ linear in $m$ comes back within 1 %, while $\ln P$ linear in $m$, the rule of the CMB, misses the top cell of `dummy` by more than 50 %. On the top cell of default start 0 (top at $1.2 \times 10^5$ Pa), $\ln P$ linear in $m$ puts the pressure at the middle mass at 12 MPa and $P$ linear in $m$ at 0.58 GPa, 0.44 % above the hydrostatic pressure.
- **The table.** A DOP853 march over the segment from the temperature of its outer node, cut at the same pressure.
- **Case C, `Seager2007:H2O`.** A layer whose EOS has no temperature dependence has no adiabatic gradient, so it holds the surface temperature exactly. On the last adiabat of the solve, the reference of case B gives the answer; without the cut the mantle would start at the deepest ice node, not at the boundary pressure. A cut at $\ln P$ linear in $m$, the rule of the CMB, puts the mantle start at the wrong pressure and misses the reference by 0.041 K, above the bound.
- **Case C, `PALEOS:H2O`.** The reference of case B on the last adiabat of the solve gives the answer at every node, the ice included. The top node must hold the 300 K of the surface anchor, the temperature must not fall inward over the ice nodes, and the deepest ice node must be hotter than the surface. Without the cut the reference lies 6.5 K off, above the 0.005 K bound.

**Why it matters.** Every solve with an ice layer in the temperature mode `adiabatic` takes the temperature of its mantle and core from this integration across the cut. In `adiabatic_from_cmb` the mantle starts at the CMB, so the cut changes only the temperature of the ice layer. In the PALEOS v1.3 measurements for case C with a `PALEOS:H2O` layer, the cut raises the centre temperature by 1.9 to 7.0 K in every one of 6 pairs of solves with and without it; these solves are measured, not asserted (box below the table).

![Temperature difference from the cut DOP853 reference against pressure for an H2O layer from the 5th node segment of default start 0, with and without the cut](../assets/validation/adiabat_ice_boundary.svg#only-light){ width="80%" }
![Temperature difference from the cut DOP853 reference against pressure for an H2O layer from the 5th node segment of default start 0, with and without the cut](../assets/validation/adiabat_ice_boundary_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The plot has these parts:

- **x-axis.** The pressure in GPa at the nodes of default start 0. A `PALEOS:H2O` layer starts in the middle of the 5th node segment from the top, at the vertical line.
- **y-axis.** The distance in K from the DOP853 reference with the cut, on a logarithmic scale; a node that meets the reference to round-off is drawn at $10^{-3}$ K.
- **Solid line.** The integration of Zalmoxis, which the test bounds by 1 K at every node.
- **Dashed line.** The reference without the cut, one mixture per segment: it meets the solid line above the boundary and lies about 27 to 79 K off below it.
- **Pass mark.** The test passes when the solid line stays below 1 K. The test makes this plot only with `--validation-plots`.

![Temperature difference from the cut DOP853 reference against pressure on the last adiabat of the solved case C planet with the `Seager2007:H2O` layer, with and without the cut](../assets/validation/adiabat_ice_planet.svg#only-light){ width="80%" }
![Temperature difference from the cut DOP853 reference against pressure on the last adiabat of the solved case C planet with the `Seager2007:H2O` layer, with and without the cut](../assets/validation/adiabat_ice_planet_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The plot has these parts:

- **x-axis.** The pressure in GPa at the 150 nodes of the solved case C planet with the `Seager2007:H2O` layer. The vertical line is the mantle and ice boundary.
- **y-axis.** The distance in K from the DOP853 reference with the cut, on a logarithmic scale; a node that meets the reference to round-off is drawn at $10^{-6}$ K, so in the ice both lines lie there.
- **Solid line.** The last adiabat of the solve, which the test bounds by 0.005 K.
- **Dashed line.** The reference without the cut: below the boundary it lies up to 0.72 K off.
- **Pass mark.** The test passes when the solid line stays below 0.005 K. The test makes this plot only with `--validation-plots`.

![Temperature difference from the cut DOP853 reference against pressure on the last adiabat of the solved case C planet with the `PALEOS:H2O` layer, with and without the cut](../assets/validation/adiabat_ice_planet_tdep.svg#only-light){ width="80%" }
![Temperature difference from the cut DOP853 reference against pressure on the last adiabat of the solved case C planet with the `PALEOS:H2O` layer, with and without the cut](../assets/validation/adiabat_ice_planet_tdep_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The axes and lines are those of the plot above, for the solved case C planet with the `PALEOS:H2O` layer, whose ice follows the H$_2$O adiabat. In the ice the dashed line lies at $10^{-6}$ K: the ice starts from the 300 K of the surface anchor, so the cut does not change it. Below the boundary the dashed line lies up to 6.5 K off, because without the cut the mantle starts from the temperature of the deepest ice node. The test passes when the solid line stays below 0.005 K. The test makes this plot only with `--validation-plots`.

Measured values, macOS arm64:

| Case | Quantity | Measured | Test bound |
|---|---|---|---|
| A | every node from the closed form (relative) | to round-off | $10^{-12}$ |
| B, top cell, surface anchor | from the reference: `PALEOS:H2O`, `Seager2007:H2O` | 0.000274 K, 0.60 K | 1 K |
| B, top cell, CMB anchor | the same | 2.80e-5 K, 3.24e-5 K | 1 K |
| B, 2nd to 40th segment | the same | up to 0.00022 K and 0.11 K | 1 K |
| B, every case | the reference without the cut from the one with it | 6.83 to about 9290 K | above 1 K |
| B2, top cell | from the hydrostatic reference: surface anchor, CMB anchor | 7.89 and 2.94 K, 1.15 and 0.113 K | 10 K |
| B2, 2nd to 40th segment | the same | up to 2.03 K | 2.5 K |
| table, 2nd segment | lookup inside the segment: `PALEOS:H2O`, `Seager2007:H2O` | 2.61 K, 0.627 K | 10 K, 1 K |
| table, 5th to 40th segment | the same | at most 0.38 K | 1 K |
| table, every case | lookup at the inner node | at most 0.000093 K | 0.01 K |
| dropped node, top 4 segments | $P$ linear in $m$, relative | at most 0.0097 | 0.01 |
| C (v1.3), `Seager2007:H2O` | ice nodes from 300 K | to round-off | $10^{-9}$ K |
| C (v1.3), `Seager2007:H2O`, last adiabat of the solve | from the reference with the cut, without it | $1.6 \times 10^{-4}$ K, 0.72 K | 0.005 K, above 0.005 K |
| C (v1.3), `PALEOS:H2O` | top node from 300 K; ice nodes inward | to round-off; do not fall, deepest above the top | $10^{-9}$ K; exact |
| C (v1.3), `PALEOS:H2O`, last adiabat of the solve | from the reference with the cut, without it | $3.5 \times 10^{-4}$ K, 6.5 K | 0.005 K, above 0.005 K |

??? info "Case C with PALEOS v1.3 (measured separately from the tests)"
    - Setup: the planet of case C with a `PALEOS:H2O` and with a `Seager2007:H2O` layer, at 150, 300 and 600 nodes and mass tolerances (`tolerance_outer`) of $10^{-3}$, the default, and $10^{-4}$: 6 pairs of solves with and without the cut for each EOS. The next 3 bullets give the `PALEOS:H2O` solves.
    - Centre temperature: the cut raises it by 1.9 to 7.0 K in every pair. The mean of the 6 runs is 923.61 K without the cut and 928.44 K with it; every run with the cut lies above every run without it, by at least 0.42 K.
    - Central pressure: the cut raises it by $1.2 \times 10^{-4}$ to $7.8 \times 10^{-4}$ (relative) in every pair.
    - Iteration limit: in 2 of the 6 pairs, both at the tolerance of $10^{-4}$, one run ends at the iteration limit (`max_iter`), not `strict`. The 4 pairs that end `strict` on both sides give the same range of the centre-temperature change, 1.9 to 7.0 K.
    - `Seager2007:H2O`: the cut moves the centre temperature by $-0.9$ to $+0.02$ K.
    - Radius: the cut moves it by $-4.3 \times 10^{-4}$ to $+3.1 \times 10^{-4}$ with either EOS, with no common sign; it spreads by $7.3 \times 10^{-4}$ to $1.05 \times 10^{-3}$ over these meshes and tolerances, with or without the cut.

**Known limits.**

- **Padded top cell.** The integration does not cut a padded top cell, so it does not resolve an ice boundary inside that cell ([known limits](../Explanations/adiabat_integration.md#known-limits-of-the-integration)). With the surface anchor the cell takes the mantle gradient from the surface temperature, so every node below it is off; with the CMB anchor only the padded node is off. Only an ice layer thinner than the top cell reaches this case. The solver then logs a warning for the accepted profile, with the text of its anchor.
- **Padded top cell, measured case.** One measured case on macOS arm64 with the surface anchor, not asserted by a test: the case C planet with a `Seager2007:H2O` layer of 0.003 of the planet mass (mantle mass fraction 0.672) at 150 nodes has 1 ice node, and its boundary lies in a top cell of 0.006 of the mass. The reference sets the padded node to $10^5$ Pa and integrates with DOP853, cut at the boundary; the centre of the solve lies 2.1 K above it.
- **CMB and ice boundary in one node segment.** When no node lies in the mantle, the cut at the CMB also takes $P$ linear in $m$, not $\ln P$ linear in $m$ ([layer boundaries inside a node segment](../Explanations/adiabat_integration.md#layer-boundaries-inside-a-node-segment)). On the case C planet with a `PALEOS:H2O` layer (core mass fraction 0.325, the ice takes the rest) at 150 nodes, a mantle of 0.005 or 0.002 of the planet mass still held 1 node; a mantle of 0.0005 held none. There the centre temperature differs by 0.011 K from a solve with the code changed to keep $\ln P$ linear in $m$ at the CMB (measured on macOS arm64, not asserted).
- **`adiabatic_from_cmb` with an ice layer.** No test solves it. Measured on macOS arm64: the case C planet with a `PALEOS:H2O` layer and the CMB at 737 K (the CMB temperature of its solve with the surface anchor) is accepted on the strict test in 15 passes, 14 without the cut, with its ice at 301 to 511 K. With the CMB at 4000 K the layer reaches 2600 K, far above the critical point of H$_2$O, and the solve ends on the iteration limit, with and without the cut.
- **The fluid range of `PALEOS:H2O`.** The 1300 K surface in the surface-anchored `PALEOS:H2O` profiles of cases B and B2 lies above the critical point of water. These tests use a water layer only for the temperature integration. A solved planet with an H2O ice layer must have a surface below 647 K (`validate_config`).
- **Solve noise.** The centre temperature of a solved `PALEOS:H2O` planet spreads by 4.40 K without the cut and 2.16 K with it over these 6 runs, so no test bounds its change with the mesh; the result above is a measurement, not a pass mark.

??? info "Test details"
    - References: the closed form of case A; the DOP853 reference of [Adiabat integration on real profiles](#adiabat-integration-on-real-profiles) with the ice cut at $P$ linear in $m$ (case B) or at the hydrostatic pressure (case B2); a DOP853 march over the boundary segment (relative tolerance $10^{-12}$, absolute $10^{-14}$ on $\ln T$) for the table.
    - Tolerances: see the table above.
    - Test ids: `tests/test_ice_boundary_cut.py` (unit tier: `::test_the_adiabat_follows_each_layer_across_the_ice_boundary`, `::test_the_cut_meets_the_closed_form_anywhere_in_a_segment`, `::test_a_two_layer_profile_ignores_core_mantle_mass`, `::test_a_thin_mantle_inside_one_segment_keeps_the_profile_monotone`, `::test_a_t_independent_layer_must_hold_one_temperature`); `tests/test_adiabat_real_profiles.py::test_the_adiabat_meets_the_reference_across_an_ice_boundary`, `::test_the_ice_boundary_pressure_meets_hydrostatic_equilibrium`, `::test_the_lookup_follows_the_cut_inside_the_boundary_segment`, `::test_pressure_is_near_linear_in_mass_over_a_top_segment`; `tests/test_ice_layer_solves.py::test_a_solved_ice_planet_is_isothermal_in_the_ice_and_meets_the_cut_reference`, `::test_a_solved_tdep_ice_planet_meets_the_cut_reference` (nightly job `paleos_adiabat`).
    - Invariant in the code: `compute_adiabatic_temperature` calls `_check_profile` on every profile, which raises `StructureInvariantError` when a layer without a T-dependent component does not hold one temperature over its integrated nodes.
    - Command: `pytest -o "addopts=" tests/test_ice_boundary_cut.py tests/test_adiabat_real_profiles.py -k "ice or boundary or top_segment"` for cases A, B, B2 and the table; add `--validation-plots` to write the plot `adiabat_ice_boundary`. `pytest -o "addopts=" tests/test_ice_layer_solves.py` for case C (2 full solves); add `--validation-plots` to write the plots `adiabat_ice_planet` and `adiabat_ice_planet_tdep`.

## Temperature at the CMB and the centre

**Why this check exists.** The density solve of a pass reads its temperature from the T(P) table of the pass before, and the CMB of that pass lies at another pressure. If the lookup ignored the layer of a node, a mantle node just above the CMB could read the core part of the table, and the core adiabat would start from the wrong temperature. If the table ended at its own central pressure, the centre nodes of a pass with a higher central pressure would all take the end value of the table. The test fails when a returned structure leaves its own adiabat near the CMB or at the centre.

**What it tests.** It runs 4 full solves: the 10 $M_\oplus$ planet of `tests/data/bench_performance.toml` with 3000 K at the surface and 300 radial levels, at 3 planet masses that differ by $k \times 10^{-12}$ of the value ($k$ = 0 to 2), and the 1 $M_\oplus$ planet of `input/default.toml`. On each returned structure it integrates $\mathrm{d} \ln T / \mathrm{d} \ln P = \nabla_\mathrm{ad}$ with an independent integrator and the same EOS tables, in 3 chains:

- the mantle from $10^{11}$ Pa, at the returned temperature there, to the first mantle node above the CMB;
- the mantle on to the CMB pressure, then the core to the top core node;
- the core from the returned top core node to the centre.

The lag of a node is the absolute difference between its returned temperature and the adiabat that the code computes again on the returned structure. The test bounds these values:

- first mantle node: at most 1.5 K from the first chain;
- top core node: the recomputed adiabat at most 1 K from the second chain;
- `adiabat_self_consistency_core`, the largest lag of the core nodes that the solve reports: equal to the largest lag that the test computes, and at most 10 K;
- centre: at most 0.5 K from the third chain;
- the 3 innermost nodes: not one shared temperature.

For the 3 starts at 10 $M_\oplus$ with PALEOS v2 on Linux x86_64, the largest difference between the recomputed temperature at the top core node and the second chain is 1.28 K at 150 radial levels and 0.206 K at 300 levels.

**How we know the right answer.** Each chain is the adiabat of the returned structure itself, integrated by `scipy.integrate.solve_ivp` with DOP853 at a relative tolerance of $10^{-12}$ and an absolute tolerance of $10^{-14}$ on $\ln T$; the second chain changes from the mantle to the core mixture exactly at the CMB pressure, with $\ln P$ linear in the enclosed mass between the 2 nodes around the CMB. At a relative tolerance of $10^{-10}$ DOP853 steps over the kink of $\nabla_\mathrm{ad}$ where the adiabat meets the melting curve of the iron table: on a 2515 K default core it then misses the converged answer by 0.7 K. This is a cross-code check of the adiabat, not an external reference.

**Why it matters.** The CMB temperature and the centre temperature of a structure start the thermal evolution of the core in a coupled model.

![Returned temperature minus the DOP853 chains against pressure for the 10 Earth-mass planet](../assets/validation/adiabat_cmb_centre.svg#only-light){ width="80%" }
![Returned temperature minus the DOP853 chains against pressure for the 10 Earth-mass planet](../assets/validation/adiabat_cmb_centre_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the pressure in GPa. The y-axis is $\Delta T$ in K: the returned temperature minus the DOP853 chain, for the 10 $M_\oplus$ planet at $k$ = 0.
The mantle line compares the mantle nodes below $10^{11}$ Pa with the first chain, and the core line the core nodes with the third chain.
The filled circle is the first mantle node (bound 1.5 K), and the open diamond is the centre (bound 0.5 K).
The filled square compares the returned top core temperature with the second chain through the CMB.
The dotted line marks the CMB pressure.
The square includes the lag of the returned temperature. The 1 K limit applies to the adiabat recomputed on the returned structure, which the plot does not show. The test checks all 4 solves.

??? info "Test details"
    - Reference: DOP853 integrations of $\nabla_\mathrm{ad}$ on the returned structure (cross-code check).
    - Tolerance: 1.5 K at the first mantle node; 1 K for the recomputed adiabat at the top core node; 0.5 K at the centre; `adiabat_self_consistency_core` equal to the largest core lag and at most 10 K; the 3 innermost nodes differ in temperature.
    - Across the 4 solves with PALEOS v2 on Linux x86_64, the largest absolute differences for the returned temperatures are 0.198 K at the first mantle node, 2.45 K at the top core node and 0.0189 K at the centre. The recomputed adiabat at the top core node lies 0.0154 to 0.206 K from the second chain. The lag at that node ranges from 0.070 to 2.24 K. The maximum over the core ranges from 0.100 to 4.10 K.
    - Test id: `tests/test_adiabat_centre.py::test_the_adiabat_meets_independent_integrations_at_the_cmb_and_the_centre` (markers `integration`, `physics_invariant` and `reference_pinned`; nightly job `main`).
    - Command: `pytest -o "addopts=" tests/test_adiabat_centre.py -s`; add `--validation-plots` to write the plot.

## Centre temperature over round-off starts

**Why this check exists.** Even with the same surface padding state, two starts of the same planet can meet the mass tolerance at different pressures. How much does that change the centre temperature? The test allows a spread of at most 17 K between the hottest and coolest centres. After correction for the pressures at the core-mantle boundary (CMB) and the centre, the spread must be less than 1 K.

**What it tests.** The test runs 4 full solves of `input/default.toml` at 2515 K, with a mass tolerance of $10^{-3}$. Their target planet masses differ by $k \times 10^{-12}$ of the value ($k$ = 0 to 3). Each solve must be accepted on the full adiabat (blend 1), within the mass tolerance, not on the wall clock, and without the retry with tighter parameters. All 4 must end in the same padding state. The test then integrates the adiabat again on each returned structure and compares the 4 centre temperatures.

**How we know the right answer.** The first check measures how closely the structure solve repeats. In 8 Linux starts with PALEOS v2, at the default mass tolerance, the centre temperatures span 15.08 K. Adding 10 % and rounding up to the next kelvin gives 17 K, about 0.25 % of the centre temperature.

The table gives the range (maximum minus minimum) on Linux. The first row uses the 4 starts of the test. The second includes 4 more starts at the same tolerance.

| Relative mass tolerance | Starts | Centre temperature range (K) |
|---|---:|---:|
| $10^{-3}$ | 4 | 13.9 |
| $10^{-3}$ | 8 | 15.1 |
| $3 \times 10^{-4}$ | 4 | 6.4 |
| $10^{-4}$ | 4 | 4.4 |

Acceptance on mass leaves both pressures free. For the 8 starts, the CMB pressure spans 0.311 GPa and the central pressure spans 0.477 GPa. To measure the slopes, we integrated the adiabat through the mantle and core, with one pressure fixed at its value for start 0. We varied the other over its 8 values and took slopes between adjacent pressures in increasing order.

- At a central pressure of 397.574 GPa, the slopes with respect to CMB pressure range from $-56.6$ to $-54.4$ K/GPa. The test uses $-55$ K/GPa.
- At a CMB pressure of 139.029 GPa, the slopes with respect to central pressure range from $6.10$ to $6.17$ K/GPa. The test uses $+6$ K/GPa.

For each start, take the pressure differences from start 0 in GPa. Add $55\,\Delta P_\mathrm{CMB}$ and subtract $6\,\Delta P_\mathrm{centre}$ from the centre temperature in K. This leaves a range of 0.09 K for the first 4 starts and 0.16 K for all 8.

We estimate the error of the linear correction from the 8 starts. The largest deviations from the two slopes used in the test are about 1.61 K/GPa at the CMB and 0.17 K/GPa at the centre. Multiply each difference by the corresponding pressure range and add the two contributions.

$$
(1.61 \times 0.311 + 0.17 \times 0.477)\,\mathrm{K} \simeq 0.58\,\mathrm{K}.
$$

We round this estimate up to 1 K for the second check.

**Why it matters.** The default configuration sets the initial core temperature. The two checks distinguish a change in the structure from a temperature difference that the pressure response cannot explain.

![Centre temperatures of 4 round-off starts of the default configuration with the 17 K band](../assets/validation/adiabat_start_spread.svg#only-light){ width="80%" }
![Centre temperatures of 4 round-off starts of the default configuration with the 17 K band](../assets/validation/adiabat_start_spread_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the start $k$ and the y-axis the centre temperature in K. The filled circles are the centre temperatures of the adiabats of the 4 returned structures, which the test asserts: their spread must fit inside the shaded 17 K band, drawn from the lowest of them. The open squares are the returned core temperatures, read from the T(P) table of the pass before; they are context and not bounded. The 4 circles must lie inside the band. The test also checks the pressure correction, which the plot does not show. The values move with round-off on each CPU, so the test makes this plot only with `--validation-plots`.

**Known limits.**

- **CMB pressure and central pressure.** The structure solve has no convergence criterion on the CMB or central pressure. The mass tolerance alone therefore gives no bound on the temperature spread. For the 4 starts in the table, the spread falls as the mass tolerance decreases. The 17 K limit applies to the default mass tolerance. The 1 K limit checks the spread after a local linear correction. Neither limit bounds the absolute error of the centre temperature.
- **Core temperature of a returned structure.** The return value uses the temperature table of the preceding pass. Its lag can change the centre temperature. In the 8 Linux starts, the largest difference between the returned and recomputed centre temperatures was 17.21 K. Both limits apply only to the spread of the recomputed values.
- **Retry on the wall clock.** A retry starts from the best pass with tighter parameters. Each start has 2400 s. The test rejects a retry because it changes the initial conditions of the comparison.

??? info "Test details"
    - Reference: the 4 starts against each other (reproducibility).
    - Tolerance: the centre temperatures of the adiabats of the 4 returned structures span at most 17 K before the pressure correction and less than 1 K after it. Each uncorrected temperature lies between 5000 and 7000 K; all 4 starts end in the same padding state; each is accepted at blend 1, not on the wall clock and without the retry, with a mass error at most `tolerance_outer`.
    - Test id: `tests/test_adiabat_start_spread.py::test_round_off_starts_keep_the_centre_temperature_within_17_k` (markers `slow`, `paleos_adiabat` and `physics_invariant`; nightly job `paleos_adiabat`).
    - Control: `test_centre_temperature_spread_at_fixed_pressures` runs in the unit tier. A 0.5 GPa rise in central pressure explains a 3 K rise in temperature. A 0.1 GPa rise in CMB pressure explains a 5.5 K drop. The test rejects both temperature changes at fixed pressures. It also rejects a corrected spread of 1 K and a raw spread of 18 K with zero corrected spread.
    - Command: `pytest -o "addopts=" tests/test_adiabat_start_spread.py -s`; add `--validation-plots` to write the plot.

## Binding energies of White and Li (2025)

**Why this check exists.** The heat of accretion and of core formation comes from 2 binding energies. An energy taken from the radius of the compressed planet counts the heat of compression as heat of core formation, and the planet starts too hot. At 2.23 Earth masses and 1.25 Earth radii that energy is more than 8 % too large, and the test checks this.

**What it tests.** `incompressible_binding_energies` gives the binding energy of a planet of iron and MgSiO$_3$ that do not compress, once mixed and once in 2 layers. The test compares both energies per kilogram at 190 points: 1 to 10 Earth masses at a core mass fraction of 0.32, and core mass fractions from 0 to 1 at 1, 2 and 4 Earth masses.

**How we know the right answer.** White & Li (2025)[^cite-white2025] published the numbers behind their Fig. 1 ([data file](https://doi.org/10.5281/zenodo.13899084), licence CC-BY 4.0).

**Why it matters.** The 2 energies set the start temperature of every PROTEUS run with `planet.temperature_mode = "accretion"`.

**Known limit.** The 2 densities of the code are fitted to the same data. So the test checks the formula, with its dependence on mass and on core mass fraction, and not the densities.

![Binding energy of the mixed and the layered planet against mass, and their difference against core mass fraction](../assets/validation/energetics_white2025_energies.svg#only-light){ width="80%" }
![Binding energy of the mixed and the layered planet against mass, and their difference against core mass fraction](../assets/validation/energetics_white2025_energies_dark.svg#only-dark){ width="80%" }

**How to read the plot.** Left: the energy in MJ/kg against the mass in Earth masses, for the mixed and the layered planet. Right: the difference of the 2 energies against the core mass fraction, for 1, 2 and 4 Earth masses. The lines are the code. The circles are some of the published points. The test compares all 190 points to a relative $10^{-6}$. The difference is 0 at a core mass fraction of 0 and of 1, because a planet of 1 material has nothing to separate. A pass means that the circles lie on the lines.

??? info "Test details"
    - Reference: White & Li (2025), Fig. 1a and 1b, data file of the paper.
    - Tolerance: relative $10^{-6}$ on both energies at the gravitational constant of the paper; the energy with the compressed radius must be more than 8 % larger.
    - Data: `tests/validation/data/white2025_fig1_energies.csv`.
    - Test id: `tests/test_energetics.py::test_energies_match_figure_1_of_white_and_li`. The unit tests in `TestIncompressibleEnergies`, `TestHeatBalance` and `TestInputRange` of the same file check the closed form against a sum over thin shells, the heat balance and the range of each input.
    - Command: `pytest -o "addopts=" tests/test_energetics.py -k "figure_1" --validation-plots`.

## Heat of rock and iron at 1 bar

**Why this check exists.** The retained heat becomes a temperature through the enthalpy of rock and iron at 1 bar. If the heat of melting is missing, or counted 3 times as in the enthalpy column of the iron table, the planet starts too hot or too cold.

**What it tests.** `isobaric_heat_curve` gives the heat that each material takes up from 298 K, from the PALEOS tables. The test compares it with a published table up to 3000 K, for a planet of rock only and for a planet of iron only. The rock melts at 1 temperature here, as in the published table.

**How we know the right answer.** The [NIST-JANAF tables](https://janaf.nist.gov) of Chase (1998)[^cite-chase1998] list the enthalpy of iron and of MgSiO$_3$, crystal and liquid, at 1 bar.

**Why it matters.** This heat sets the start temperature of every PROTEUS run with `planet.temperature_mode = "accretion"`.

**Known limit.** The melts of the PALEOS tables take more heat than those of JANAF. For the rock the excess is 9 % at 1900 K and 33 % at 3000 K. For iron it is 16 % at 1900 K, because the heat of melting is 0.50 MJ/kg against 0.25 MJ/kg. With the JANAF heats, a planet of 1 Earth mass would start at 2082 K and not at 1897 K.

![Heat of rock and of iron from 298 K against temperature, from the code and from the NIST-JANAF tables](../assets/validation/energetics_heat_at_1_bar.svg#only-light){ width="80%" }
![Heat of rock and of iron from 298 K against temperature, from the code and from the NIST-JANAF tables](../assets/validation/energetics_heat_at_1_bar_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the temperature in K and the y-axis the heat from 298 K in MJ/kg, for rock (a) and iron (b). The solid line is the code. The circles are every third value of the published table. The dotted line is the enthalpy column of the iron table, which the code does not use. The steps near 1830 K are the heat of melting. A pass means that the circles lie on the line for the solids; above the melting point the line can lie higher, within the limits that "Test details" gives.

??? info "Test details"
    - Reference: Chase (1998), NIST-JANAF tables Fe-007 and Mg-014.
    - Tolerance: solid iron 6 %, solid rock 8 %, heat of melting of the rock 5 %; from 1900 to 3000 K the ratio of code to table lies between 0.95 and 1.20 for iron and 1.35 for rock. The enthalpy column of the iron table must be more than 80 % too large at 1900 K.
    - Data: `tests/validation/data/janaf1998_heat_fe_mgsio3.csv`.
    - Test id: `tests/test_energetics_heat.py::test_the_heat_of_rock_and_iron_against_the_janaf_tables`. The unit tests of the same file check the balance on materials with constant heat capacities, for which the heat has a closed form.
    - Command: `pytest -o "addopts=" tests/test_energetics_heat.py -k "janaf" --validation-plots`.

## Start temperature against planet mass

**Why this check exists.** The start temperature must grow with the planet mass as the energy does. An energy with another power of the mass, or a heat capacity that changes with the mass by mistake, gives super-Earths a wrong start.

**What it tests.** Zalmoxis solves 5 planets of 1.04 to 13.6 Earth masses with a core mass fraction of 0.32 and the analytic equation of state, and computes the start temperature of each with constant heat capacities. Between neighbour masses, the warming of the surface must grow as the mass to the power 2/3.

**How we know the right answer.** The energy per kilogram of an incompressible planet grows as $M/R$, and $R$ as $M^{1/3}$. With a constant heat capacity the warming follows it.

**Why it matters.** The warming decides whether a planet starts molten, partly molten or solid.

**Known limit.** This case uses `initial_thermal_state`, which does not count the heat of melting. The test does not assert the core temperatures of Fig. 2 of White & Li (2025), because the code does not reproduce them. The masses of the 5 planets come from the structure model of the paper at its 5 radii, 1 to 2 Earth radii.

![Temperature at the core-mantle boundary against planet mass for 2 mean heat capacities, with the values of White and Li (2025)](../assets/validation/energetics_white2025_temperatures.svg#only-light){ width="80%" }
![Temperature at the core-mantle boundary against planet mass for 2 mean heat capacities, with the values of White and Li (2025)](../assets/validation/energetics_white2025_temperatures_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the planet mass in Earth masses and the y-axis the temperature at the core-mantle boundary in 1000 K. The solid line is the code with 994 J/kg/K, the mean of iron (450) and MgSiO$_3$ (1250). The dashed line is the code with 706 J/kg/K, which follows when the 2 values are exchanged. The circles are the published values for the same shares of retained heat, 4 % and 50 %. The plot does not show the power of 2/3 that the test asserts. All its marks are context: the plot shows that the paper lies between the 2 lines for the 2 smallest planets and below both for the others.

??? info "Test details"
    - Reference: the scaling $U/M \propto M^{2/3}$ of an incompressible planet (analytical); White & Li (2025), Fig. 2, shown and not asserted.
    - Tolerance: relative $10^{-9}$ on the power between neighbour masses, at the mass of each solved structure.
    - Data: `tests/validation/data/white2025_fig2_temperatures.csv`.
    - Test id: `tests/test_energetics.py::test_start_temperatures_of_the_planets_of_figure_2`.
    - Command: `pytest -o "addopts=" tests/test_energetics.py -k "figure_2" --validation-plots`.

## Mass dependence with the Seager et al. (2007) EOS

**Why this comparison exists.** The initial temperatures depend on the planet mass through the gravitational energy released in accretion; the figures show that dependence.

**What it shows.** `tools/validation/validate_thermal_state.py` runs Zalmoxis with the Seager et al. (2007)[^cite-seager2007] analytic EOS for 5 planet masses (0.5, 1, 2, 3, 5 $M_\oplus$) and computes the initial thermal state for each.

![Initial thermal state against planet mass](../img/validation/validate_thermal_state_mass.png)

Plot 1: (a) $T_\mathrm{CMB}$, the temperature at the CMB, against planet mass, with the Boujibar et al. (2020)[^cite-boujibar2020] polynomial overlay; (b) $T_\mathrm{surface}$, the surface temperature, against planet mass.

![Energy terms against planet mass](../img/validation/validate_thermal_state_energy.png)

Plot 2: $U_d$, $U_u$ and $\Delta U = U_d - U_u$ against planet mass. $U_d$ is the gravitational binding energy of the differentiated planet from its density profile, and $U_u = 3GM^2/5R$ that of an undifferentiated sphere of the same mass $M$ and radius $R$.

**How we know the right answer.** Plot 1 overlays the polynomial of Boujibar et al. (2020) on the CMB temperature.

**Why it matters.** The initial thermal state sets the start temperatures of the interior.

**Known limit.** The figures come from a script; no test asserts them, and the script does not run with the current `initial_thermal_state`.

??? info "Script details"
    - References: Seager et al. (2007); Boujibar et al. (2020) and White & Li (2025), reference named in the script docstring.
    - Tolerance: none (no test).
    - Test id: none; status: script figure, no test, not run in CI.
    - Command: `python tools/validation/validate_thermal_state.py`. The script does not run with the current `initial_thermal_state`, which returns `T_surf_accr` and no `T_surface` key.

## Constant and PALEOS material properties

**Why this comparison exists.** Constant material properties and PALEOS properties give different initial temperatures; the comparison shows how large that difference is.

**What it shows.** `tools/validation/validate_thermal_state_paleos.py` compares the initial thermal state from the Seager et al. (2007) EOS with PALEOS material properties. It compares with the mass-temperature trend in Fig. 3 of White & Li (2025)[^cite-white2025] in style only. The two calculations use the following inputs.

1. The Seager et al. (2007) structure with the default material properties of `initial_thermal_state`: heat capacities of 450 J/kg/K for iron and 1250 J/kg/K for silicate. The temperature follows the Gruneisen adiabat, an adiabat set by the Gruneisen parameter $\gamma$ = 1.3. The script docstring names other constants (C_Fe=840, C_sil=1200, nabla_ad=0.3), but the script does not pass them to `initial_thermal_state`.
2. The same structure with the adiabatic gradient `nabla_ad` from the PALEOS unified table and the default heat capacities. A step falls back to the Gruneisen step where the PALEOS change exceeds it by more than 50 %. The script defines a PALEOS heat-capacity function (`build_paleos_cp`) but does not call it.

The script also highlights the surface temperature issue: for 1 $M_\oplus$ planets, $T_\mathrm{surface}$ from the adiabatic integration can be well below the solidus, meaning the surface would accrete solid (not as a magma ocean).

![Initial thermal state, constant and PALEOS material properties](../img/validation/thermal_state_comparison.png)

![Energy budget, constant and PALEOS material properties](../img/validation/thermal_state_energy_comparison.png)

**How we know the right answer.** The script compares with the trend of White & Li (2025), Fig. 3, in style only, and overlays the Boujibar et al. (2020) polynomial; it plots no White & Li numbers.

**Why it matters.** It shows which material properties the initial thermal state needs.

**Known limit.** The figures come from a script; no test asserts them, and the script does not run with the current `initial_thermal_state`.

??? info "Script details"
    - References: White & Li (2025) and Boujibar et al. (2020), reference named in the script docstring.
    - Tolerance: none (no test).
    - Test id: none; status: script figure, no test, not run in CI.
    - Command: `python tools/validation/validate_thermal_state_paleos.py`. The script does not run with the current `initial_thermal_state`, which returns `T_surf_accr` and no `T_surface` key.

## Three levels of material properties

**Why this comparison exists.** The structure and the material properties can each come from the simple or the PALEOS model; the comparison separates their effects.

**What it shows.** `tools/validation/validate_thermal_state_full_paleos.py` compares 3 levels: the Seager et al. (2007) structure with constant properties, the same structure with the PALEOS adiabatic gradient, and the PALEOS structure with PALEOS properties at the CMB. It also sweeps the accretion heat retention efficiency $f_a$ from 0.01 to 0.40 for the full PALEOS case. It writes `thermal_state_three_tiers`, `thermal_state_fa_full_paleos` and `thermal_state_whiteli_comparison`; this page shows none of them.

**How we know the right answer.** The Boujibar et al. (2020) polynomial, and a run with the accretion efficiency of White & Li (2025), $f_a$ = 0.04 (with the differentiation efficiency $f_d$ = 0.50). The script also runs a case with the parameters of Boujibar et al. (2020): $f_a$ = $f_d$ = 0.40, with heat capacities of 840 and 1200 J/kg/K.

**Why it matters.** The script writes the effect of the accretion heat retention $f_a$ on the start temperatures to `thermal_state_fa_full_paleos`, which this page does not show.

**Known limit.** The results come from a script; no test asserts them, the page shows none of the figures, and the script does not run with the current `initial_thermal_state`.

??? info "Script details"
    - References: Boujibar et al. (2020) polynomial; White & Li (2025), accretion efficiency $f_a$ = 0.04.
    - Tolerance: none (no test).
    - Test id: none; status: script figure, no test, not run in CI.
    - Command: `python tools/validation/validate_thermal_state_full_paleos.py`. Like the 2 scripts above, it reads the `T_surface` key, which the current `initial_thermal_state` does not return.

## References

[^cite-anzellini2013]: S. Anzellini, A. Dewaele, M. Mezouar, P. Loubeyre, G. Morard, *[Melting of iron at Earth's inner core boundary based on fast X-ray diffraction](https://doi.org/10.1126/science.1233514)*, Science, 340, 464-466, 2013. [SciX](https://scixplorer.org/abs/2013Sci...340..464A/abstract).

[^cite-boujibar2020]: A. Boujibar, P. Driscoll, Y. Fei, *[Super-Earth internal structures and initial thermal states](https://doi.org/10.1029/2019JE006124)*, Journal of Geophysical Research: Planets, 125, e2019JE006124, 2020. [SciX](https://scixplorer.org/abs/2020JGRE..12506124B/abstract).

[^cite-seager2007]: S. Seager, M. Kuchner, C. A. Hier-Majumder, B. Militzer, *[Mass-radius relationships for solid exoplanets](https://doi.org/10.1086/521346)*, The Astrophysical Journal, 669, 1279-1297, 2007. [SciX](https://scixplorer.org/abs/2007ApJ...669.1279S/abstract).

[^cite-white2025]: N. I. White, J. Li, *[Initial thermal states of super-Earth exoplanets and implications for early dynamos](https://doi.org/10.1029/2024JE008550)*, Journal of Geophysical Research: Planets, 130, e2024JE008550, 2025. [SciX](https://scixplorer.org/abs/2025JGRE..13008550W/abstract).

[^cite-chase1998]: M. W. Chase, *NIST-JANAF Thermochemical Tables, 4th edition*, Journal of Physical and Chemical Reference Data, Monograph 9, 1998.
