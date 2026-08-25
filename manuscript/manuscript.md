# A calibrated input-model diagnostic is not a task-agnostic estimator policy in a nonlinear glucose–insulin inverse problem

**Author:** Alex Liu  
**Status:** Preprint, version 0.1.0, 25 August 2026  
**License:** CC BY 4.0

## Abstract

Mechanistic inference from nonlinear systems often treats a noisy upstream forcing trajectory as
known or separately estimated. A goodness-of-fit test for that input model may be calibrated yet
fail to identify the safest estimator for a scientific task. We tested this distinction in the
synthetic Bergman glucose minimal model while holding the glucose plant fixed and varying insulin
input shape and measurement noise. Calibration was conditional on supplying the true generating
log-error scales. We compared rigid, flexible, plug-in, and diagnostic-selected estimators using
component recovery, derived insulin sensitivity, and held-out intervention loss. At 15% insulin
error, a 400-seed diagnostic mapping estimated endpoint flexibility selection as 78.75% for a
delayed two-pulse family but 5.50% for a unimodal family. An independent 96-seed risk study estimated
2.1% for the latter, with overlapping Wilson intervals. Four of six prespecified Holm contrasts were
directionally supported. Flexible estimation improved low-noise unimodal component risk versus
rigid estimation (mean paired difference -0.03690; 95% bootstrap interval -0.06110 to -0.02064) and
delayed-family intervention loss (-2.13768; -2.92798 to -1.61681). High-noise unimodal nondetection
was consequential: rigid component risk exceeded plug-in risk by 0.04085 (0.01572 to 0.07075), and
the selected policy inherited rigid risk in 94/96 realizations. One transition contrast was
heavy-tail sensitive; another had an opposite-signed estimate but failed the Holm criterion in
either direction. Thus, conditional calibration of upstream adequacy was informative but
insufficient as a task-agnostic estimator policy.

## 1. Introduction

The Bergman minimal model is a canonical system for estimating glucose effectiveness and insulin
sensitivity from intravenous glucose tolerance tests [1]. Its apparent simplicity hides an
important information question: what does it mean to treat plasma insulin as a known input?
Published structural and practical analyses have variously assumed a continuous forcing function,
linear interpolation of measured insulin samples, or only commonly observed glucose and insulin
trajectories [2–5]. Those conventions define different inverse problems and cannot be exchanged
without qualification.

Input uncertainty is a general errors-in-variables problem. Joint upstream/downstream modeling can
improve inference when the upstream model is adequate, but can also propagate misspecification when
sparse input data force an overly rigid representation [6]. Nonparametric smoothing, spline sieves,
and positive regularized input estimation for nonlinear ODE and PK/PD systems are established
methods [7–10]. Likewise, nonparametric forcing functions and resampling tests are established tools
for diagnosing nonlinear dynamic-model misspecification [11,12]. The novelty question is therefore
not whether noisy or missing inputs matter, nor whether splines can reconstruct them.

Recent glucose-specific work further occupies joint recovery of incomplete inputs and physiological
parameters. Ozaslan et al. estimate sparse meal-input corrections jointly with personalized model
parameters and evaluate prediction on unseen clinical data [13]. GLU-INVERT combines latent meal
correction, physiological parameter inference, physics-informed constraints, and rolling-horizon
forecasting in an extended Bergman system [14]. More generally, René and Longtin compare fitted
dynamical models using uncertainty over replicate test-set risk and explicitly allow the comparison
loss to differ from the fitting loss [15]. These studies make joint input recovery, independent
prediction, and risk-based fitted-model comparison inappropriate novelty claims for the present
work.

A narrower unresolved question remains. Suppose an investigator first tests whether a simple input
model is adequate and then chooses a rigid or flexible downstream estimator from that test. A
calibrated preliminary test does not guarantee favorable risk for the resulting estimator;
pretest-estimator harm and nonregular post-selection inference are classical statistical concerns
[16,17]. What has not been established for this glucose inverse problem is whether an upstream
input-only diagnostic reliably orders the distinct scientific consequences that motivate model
fitting: recovery of component mechanisms, recovery of the derived insulin-sensitivity quantity,
and transfer to a new intervention.

We addressed that question with synthetic ground truth while holding the glucose plant, observation
schedule, estimands, optimizers, and intervention challenge fixed. We calibrated a bi-exponential
input-model diagnostic, mapped its transition over graded mismatch, and evaluated four estimator
policies in two input-shape families that were not used to construct the diagnostic. Six contrasts
and their multiplicity rule were specified before the 96-seed analysis. Our objective was not to
validate a universal selector. It was to determine whether diagnostic evidence, estimator choice,
and downstream scientific reliability share the same boundary.

## 2. Methods

### 2.1 Reference glucose plant

The glucose subsystem was

\[
\frac{dG}{dt}=-(S_G+X)G+S_GG_b,
\qquad
\frac{dX}{dt}=-p_2X+p_3(I-I_b),
\]

where glucose concentration \(G\) was observed, remote insulin action \(X\) was latent, and plasma
insulin \(I(t)\) was the uncertain forcing trajectory. Synthetic truth was
\(S_G=0.028\), \(p_2=0.025\), \(p_3=1.3\times10^{-5}\), \(G_0=280\), \(G_b=90\), and \(I_b=10\),
giving derived insulin sensitivity \(S_I=p_3/p_2=5.2\times10^{-4}\). Time ran from 0 to 180 min.
Glucose was sampled every 4 min (46 observations), and insulin at
\(0,2,4,6,8,10,12,14,16,20,25,30,40,50,60,80,100,120,150,180\) min. Independent lognormal
measurement errors had log-scale standard deviations 0.01 for glucose and either 0.05 or 0.15 for
insulin. Executable recovery, structural-algebra, and multistart checks accompany the study.

### 2.2 Input information and mismatch families

The rigid reference was
\(I_R(t)=I_b+115\{\exp(-0.035t)-\exp(-0.35t)\}\). Let
\(L(t;m,w)=\exp[-\{\log(t/m)/w\}^2/2]\) for \(t>0\), and zero otherwise. The unimodal endpoint was
\(I_U(t)=I_b+80.1363L(t;7.57794,1.1)\). For \(u=t/10.34843\), the delayed endpoint was
\(I_D(t)=I_b+80.01395\{L(u;1,0.8)+0.45L(u-1.5;1,0.6)\}\). Each mismatch path was the
above-basal convex mixture
\(I_s-I_b=(1-s)(I_R-I_b)+s(I_F-I_b)\), where \(F\) was unimodal or delayed and
\(0\leq s\leq1\). Severity zero was therefore identical rigid truth in both family labels.
Construction checks controlled positivity, area, endpoint peak, dense-basis representation, and
common random draws.

Paired seeds reused the same underlying standard-normal draws across cells. Measurements, starts,
bounds, and numerical tolerances were identical across policies and families, so comparisons
targeted within-realization differences.

### 2.3 Input-only adequacy diagnostic

The input-only diagnostic fit the rigid bi-exponential model to the noisy insulin samples and used
the resulting scaled residual sum of squares as a chi-square lack-of-fit statistic with 17 degrees
of freedom (20 observations minus three input parameters). The decision rule selected flexible
estimation when `p < 0.01`; this threshold was chosen before the mismatch experiments.

The generating log-error scales were treated as known rather than estimated. The glucose scale
normalized physiological residuals, while the insulin scale normalized the input diagnostic,
flexible-input smoothing selection, and both joint estimators.

Null size and easy-alternative power were estimated with 2,000 seeds per calibration cell. Graded
mismatch mapping and the two-family generalization analysis reported the continuous statistic,
p-value distribution, and selection probability rather than only binary classification. The latter
used 400 seeds per family/severity/noise cell with Wilson intervals.

### 2.4 Estimator policies

Four policies were evaluated:

1. **Plug-in:** linear interpolation of noisy insulin samples, treated as exact during physiological
   estimation.
2. **Rigid joint:** joint estimation of physiological parameters and the finite-dimensional
   bi-exponential input.
3. **Flexible joint:** joint estimation of physiological parameters and a positive log-spline input.
4. **Pretest selected:** exact copying of the rigid or flexible joint fit prescribed by the
   input-only diagnostic; no post-selection refit was performed.

Physiological bounds for \((S_G,p_2,p_3,G_0)\) were
\([0.001,0.1]\), \([0.001,0.1]\), \([10^{-6},10^{-3}]\), and \([150,400]\). Rigid-input bounds for
\((A,k_d,k_r-k_d)\) were \([10,500]\), \([0.005,0.2]\), and \([0.01,1]\). The flexible model used
a cubic B-spline for log insulin with 11 internal knots at
2, 4, 6, 8, 12, 16, 25, 40, 60, 100, and 140 min and coefficient bounds corresponding to insulin
between 1 and 600. Its integrated squared second-derivative penalty was selected from 49
logarithmically spaced values between \(10^{-4}\) and \(10^8\) by analytic leave-one-out error on
insulin only.

All nonlinear fits used SciPy trust-region reflective least squares on log parameters, five
deterministic random starts, and at most 3,000 function evaluations per start. Across 864 labeled
seed/cell realizations, the precision run executed 17,280 bounded optimizer starts for the input
diagnostic and three fitted estimators; the selected policy copied an existing result. Total compute
was 59,756.6 seconds. Spline flexibility is a comparator, not a novelty claim.

### 2.5 Scientific losses

For each physiological parameter, loss was squared log error relative to synthetic truth. The
component-mechanism composite was the mean squared log error across \(S_G\), \(p_2\), and \(p_3\).
Derived-quantity loss was squared log error for \(S_I\). Intervention loss was mean squared error of
the latent glucose trajectory under a two-pulse bi-exponential challenge not used for estimation.
The challenge used the reference pulse above plus a second pulse at 35 min with 55% amplitude and
was evaluated every 2 min. In-sample glucose RMSE was retained only as a diagnostic and was never
substituted for intervention transfer.

### 2.6 Precision analysis

The precision study used 96 paired seeds over five scientific cells plus shared exact-null controls.
Sample size was the maximum normal-approximation requirement across 21 declared paired contrasts at
prespecified loss-scale half-width targets, rounded from 92 to 96. Six primary contrasts were
specified before these seeds were run. Each was summarized by a
paired mean difference, paired standard deviation, 10,000-resample percentile bootstrap interval,
and two-sided paired t test. Holm adjustment controlled familywise error over six tests at 0.05. A
claim received directional support only when its mean had the specified sign and its Holm-adjusted
p-value was below 0.05. A 100,000-draw sign-flip test was specified as sensitivity analysis.

Independent programs reconstructed all result records and primary claims from raw JSON. Record
coverage, multistart minima, finite losses, selector copying, spline representation, grouped fit
success, and common-null identity were checked before interpretation. Additional numerical and
reproducibility specifications are in the [Supplementary Methods](supplement.md).

## 3. Results

### 3.1 Diagnostic transitions were shape- and noise-dependent

The input-only rule was well calibrated under rigid truth: it selected flexibility in 22/2,000
(1.10%) null realizations at 5% insulin error and 21/2,000 (1.05%) at 15% error.
Both held-out families showed ordered low-noise transitions, but the delayed two-pulse family
crossed the decision boundary earlier than the unimodal family. At 15% insulin error, the paths
diverged sharply: endpoint selection was 315/400 (78.75%; 95% Wilson interval 74.5%--82.5%) for the
delayed family and 22/400 (5.50%; 3.7%--8.2%) for the unimodal family (Figure 1). Applying the same
rule to the independent 96-seed risk study gave 75/96 (78.1%; 68.9%--85.2%) and 2/96 (2.1%;
0.6%--7.3%), respectively. The intervals overlap within each family; the numerical difference is
sampling variation, not a changed rule. Equal scalar severity nevertheless did not imply equal
diagnostic detectability across shapes.

![Diagnostic selection probability across held-out input families and noise levels.](figures/figure_1_diagnostic_boundary.svg)

**Figure 1.** Probability that the input-only rule selected flexible estimation across
mismatch severity. Shading gives 95% Wilson intervals over 400 seeds per cell. `U` and `D` denote
unimodal and delayed families. Black rings mark the severities carried into the independent
96-seed risk study.

### 3.2 Precision risks depended on family, noise, and task

All 3,456 precision records passed numerical gates. Under exact rigid truth and 15% error, rigid
joint estimation had the lowest mean component, \(S_I\), and challenge risk. At misspecified
endpoints, flexible estimation often had the lowest mean risk, but the diagnostic did not
necessarily select it (Figure 2). Median rankings are considered below.

At the 5% unimodal endpoint, component risk was 0.04427 for rigid and 0.00737 for flexible. At the
5% delayed endpoint, challenge MSE was 2.703 for rigid and 0.565 for flexible. At the 15% unimodal
endpoint, the rule selected flexibility in 2/96 realizations (2.1%; 95% Wilson interval 0.6%--7.3%);
component risk was 0.07097 for
rigid, 0.02521 for flexible, and 0.03012 for plug-in, while challenge MSE was 4.532, 3.589, and 3.738,
respectively. At the 15% delayed endpoint, selection reached 75/96 (78.1%; 68.9%--85.2%), yet
selected challenge MSE remained 3.451 versus 2.862 for always-flexible estimation.

Table 1 targets the declared mean-risk estimand, but mean and median best-policy labels differed in
10 of 21 cell-by-loss combinations (Table S1). At the high-noise unimodal endpoint, flexible had the
lowest mean component and challenge risk, whereas plug-in had the lowest medians; under both
summaries, selected and rigid policies remained worse than at least one nonselected alternative for
those tasks. Under 5% exact rigid truth, one valid rigid-fit component loss of 0.389 increased rigid
mean risk to 0.00746, while its median was 0.00142 and lowest among the three base estimators. Thus,
individual descriptive rank labels are distribution-sensitive and are not interpreted as universal
policy orderings.

![Cell-specific component, derived SI, and challenge risk for four policies.](figures/figure_2_precision_task_risk.svg)

**Figure 2.** Mean risk and pointwise 95% seed-bootstrap intervals over 96 paired seeds. `R0` denotes
rigid truth; `U` and `D` denote unimodal and delayed mismatch; the number following the family is
severity. Log-scaled axes show risk, not bar length. The best policy changes with exact versus
misspecified input, family, noise, and scientific task. These are marginal policy-wise intervals;
paired-difference inference is reported in Table 2 and Figure 3.

**Table 1. Precision-study risk by cell, task, and estimator policy.** Values are mean loss [pointwise
95% seed-bootstrap interval]. Rigid-truth rows collapse duplicated family labels that were
record-identical.

| Cell | Loss | Plug-in | Rigid joint | Flexible joint | Pretest selected |
|---|---|---:|---:|---:|---:|
| Rigid truth, 5% | Component | .004051 [.002850, .005506] | .007459 [.002520, .01622] | .004026 [.002887, .005339] | .007434 [.002525, .01628] |
| Rigid truth, 5% | Derived \(S_I\) | .0008811 [.0006416, .001152] | .0009141 [.0006266, .001262] | .0008096 [.0005909, .001055] | .0009146 [.0006298, .001271] |
| Rigid truth, 5% | Challenge | .6491 [.5455, .7641] | .7284 [.4969, 1.108] | .6191 [.5199, .7344] | .7254 [.4963, 1.113] |
| Unimodal transition, 5% | Component | .008054 [.003825, .01523] | .01857 [.01095, .03233] | .005624 [.003914, .007727] | .01687 [.009178, .03070] |
| Unimodal transition, 5% | Derived \(S_I\) | .001105 [.0007908, .001469] | .001612 [.001223, .002074] | .0009221 [.0006795, .001193] | .001564 [.001168, .002021] |
| Unimodal transition, 5% | Challenge | .8033 [.5991, 1.096] | 1.335 [.9828, 1.918] | .6690 [.5530, .7996] | 1.206 [.8499, 1.780] |
| Unimodal endpoint, 5% | Component | .008331 [.004423, .01436] | .04427 [.02805, .06857] | .007370 [.004758, .01077] | .008790 [.005887, .01255] |
| Unimodal endpoint, 5% | Derived \(S_I\) | .001186 [.0008625, .001550] | .003476 [.002755, .004279] | .001046 [.0007761, .001346] | .001131 [.0008034, .001494] |
| Unimodal endpoint, 5% | Challenge | .8257 [.6377, 1.077] | 2.363 [1.873, 3.081] | .7411 [.5980, .9131] | .8394 [.6651, 1.046] |
| Delayed endpoint, 5% | Component | .002413 [.001791, .003112] | .01246 [.005694, .02461] | .002351 [.001762, .003044] | .002351 [.001754, .003032] |
| Delayed endpoint, 5% | Derived \(S_I\) | .0009625 [.0007078, .001247] | .001536 [.001215, .001894] | .0006792 [.0004929, .0008895] | .0006792 [.0004946, .0008876] |
| Delayed endpoint, 5% | Challenge | .6900 [.5772, .8086] | 2.703 [2.173, 3.502] | .5651 [.4746, .6661] | .5651 [.4738, .6649] |
| Rigid truth, 15% | Component | .02651 [.01136, .04807] | .01538 [.007490, .02611] | .02541 [.01463, .03915] | .01533 [.007249, .02560] |
| Rigid truth, 15% | Derived \(S_I\) | .005767 [.004088, .007714] | .004609 [.003342, .006120] | .004677 [.003319, .006226] | .004626 [.003338, .006050] |
| Rigid truth, 15% | Challenge | 3.362 [2.694, 4.099] | 2.816 [2.203, 3.498] | 4.042 [3.042, 5.203] | 2.824 [2.239, 3.507] |
| Unimodal endpoint, 15% | Component | .03012 [.01630, .04785] | .07097 [.04655, .1014] | .02521 [.01773, .03435] | .06981 [.04524, .1004] |
| Unimodal endpoint, 15% | Derived \(S_I\) | .006115 [.004350, .008095] | .009557 [.007222, .01218] | .005220 [.003723, .006935] | .009523 [.007229, .01216] |
| Unimodal endpoint, 15% | Challenge | 3.738 [2.986, 4.539] | 4.532 [3.836, 5.290] | 3.589 [2.831, 4.521] | 4.509 [3.817, 5.274] |
| Delayed endpoint, 15% | Component | .008053 [.006256, .01017] | .03228 [.01516, .05300] | .008488 [.006649, .01053] | .01846 [.007756, .03237] |
| Delayed endpoint, 15% | Derived \(S_I\) | .005256 [.003886, .006800] | .004886 [.003724, .006232] | .003875 [.002715, .005201] | .003887 [.002825, .005122] |
| Delayed endpoint, 15% | Challenge | 3.426 [2.717, 4.198] | 5.250 [4.086, 6.617] | 2.862 [2.277, 3.496] | 3.451 [2.607, 4.507] |

### 3.3 Four of six prespecified primary claims were directionally supported

Flexible estimation improved low-noise endpoint component recovery in the unimodal family (P2:
-0.03690; 95% bootstrap interval -0.06110 to -0.02064; Holm `p = 0.00350`) and intervention transfer
in the delayed family (P3: -2.13768; -2.92798 to -1.61681; Holm `p = 1.04e-7`). The consequential
high-noise unimodal blind spot was also supported: rigid component risk exceeded plug-in risk by
0.04085 (0.01572 to 0.07075; Holm `p = 0.01495`; P4). In the delayed high-noise endpoint, the
selected policy improved challenge loss relative to rigid by -1.79894 (-2.79904 to -0.84505; Holm
`p = 0.00237`; P6). This policy-risk contrast is unconditional over all 96 realizations, including
21 structural zeros when the diagnostic selected rigid. Conditional on the 75 switches, the mean
difference was -2.30264; the unconditional mean is the relevant quantity for evaluating the policy.

Post-result distribution summaries agreed with the specified directions for all four supported
contrasts: P2 had median -0.02626 with 90/96 negative differences; P3, -1.9812 with 85/96 negative;
P4, 0.02535 with 77/96 positive; and P6, -0.61793 with 52 negative, 23 positive, and 21 zero
differences. These sign summaries support robustness of direction but do not replace the
multiplicity-controlled mean-risk decisions.

P1, selected-minus-flexible component loss in the low-noise unimodal transition, retained its
specified positive direction (0.01124; 0.00389 to 0.02406) but did not meet the primary t/Holm
criterion (`p = 0.05881`). Its paired differences were extremely skewed (skewness 9.32): seed 17091
contributed 52.0% of the signed sum, and deleting it reduced the mean to 0.00546. The median was
0.00513; 64 differences were positive, 10 negative, and 22 exactly zero because the selector copied
the flexible fit. The prespecified sign-flip sensitivity was below 0.00001. A post-result exact sign
test over the 74 nonzero pairs gave `p = 8.96e-11`; it describes frequent positive differences but
does not replace the unsupported primary mean-risk decision.

For P5, flexible-minus-rigid high-noise unimodal challenge loss was -0.94331 (-1.72756 to -0.11136),
opposite the anticipated direction. The raw paired-t `p` was 0.02636 and Holm-adjusted `p` was
0.05272. The anticipated ranking was therefore not supported; the declared familywise criterion
was not met in either direction, so the opposite ranking is not promoted as a confirmatory claim.

**Table 2. Prespecified precision-study contrasts.** Differences are first policy minus second.
Directional support required the specified sign and Holm `p < 0.05`.

| ID | Comparison | Cell; loss | Mean (SD) | 95% bootstrap interval | Raw p | Holm p | Decision |
|---|---|---|---:|---:|---:|---:|---|
| P1 | Selected - flexible | Unimodal, 5%, s=.6; component | .01124 (.05759) | [.00389, .02406] | .0588 | .0588 | Expected sign; not supported |
| P2 | Flexible - rigid | Unimodal, 5%, s=1; component | -.03690 (.10520) | [-.06110, -.02064] | .000876 | .00350 | Supported |
| P3 | Flexible - rigid | Delayed, 5%, s=1; challenge | -2.1377 (3.4001) | [-2.9280, -1.6168] | 1.74e-8 | 1.04e-7 | Supported |
| P4 | Rigid - plug-in | Unimodal, 15%, s=1; component | .04085 (.13921) | [.01572, .07075] | .00498 | .01495 | Supported |
| P5 | Flexible - rigid | Unimodal, 15%, s=1; challenge | -.94331 (4.0967) | [-1.7276, -.11136] | .0264 | .05272 | Opposite sign; not supported |
| P6 | Selected - rigid | Delayed, 15%, s=1; challenge | -1.7989 (4.8691) | [-2.7990, -.84505] | .000475 | .00237 | Supported |

![Direction-aligned standardized primary contrasts.](figures/figure_3_primary_contrasts.svg)

**Figure 3.** Prespecified primary paired mean differences divided by their paired standard
deviations. Positive values favor the prespecified direction. Green denotes directional Holm
support, amber the expected direction without primary support, and red an estimate opposite the
specified direction.
Error bars are standardized 95% percentile-bootstrap intervals. P1's bootstrap interval excludes
zero while its t/Holm decision is unsupported because skewness makes the percentile interval and
the symmetric t reference disagree; the t/Holm rule remains primary.

## 4. Discussion

### 4.1 Adequacy evidence and scientific reliability have different boundaries

The input-only statistic was informative: low-noise detection increased with mismatch, and endpoint
rigid failure was consequential in both held-out families. It was not sufficient. At the high-noise
unimodal endpoint it selected flexibility in only 2/96 realizations, so the selected policy inherited
the rigid fit in 94/96. P4 showed that rigid component risk exceeded even plug-in risk, while Table 1
shows selected component and challenge risks remained near rigid and above flexible. This composite
of a precisely estimated switching probability, a multiplicity-controlled consequence contrast,
and observed policy risk directly establishes the title claim for that cell.

The delayed high-noise endpoint supplies the necessary counterweight: 75/96 switching improved
challenge loss relative to rigid in P6, although selected risk remained above always-flexible risk.
Within these two held-out families, the rule could therefore help relative to rigid in one setting
without being task-safe across settings; this statement does not characterize behavior in other
generator families. A failure to reject the input model was not evidence that the mechanism or
intervention response was reliable.

The result also distinguishes estimator adequacy from diagnostic adequacy. Flexible estimation
repaired the principal endpoint failures in the precision study, but exact high-noise truth favored
the rigid model, and plug-in estimation remained competitive in several cells. We do not infer that
flexibility should always be selected. Rather, a test calibrated to input residuals cannot become a
task-agnostic estimator policy without direct validation against the task loss.

### 4.2 Component, derived, and intervention claims must be separated

The same realization could yield different rankings for the component composite, derived \(S_I\),
and held-out intervention trajectory. This matters because a stable ratio such as \(p_3/p_2\) can
mask errors in its components, and good reconstruction under the estimation input does not guarantee
transfer under a new challenge. Reporting only \(S_I\) or in-sample glucose fit would have hidden
part of the failure boundary. In every mismatched precision cell, the rigid-to-flexible mean-risk
ratio was larger for the component composite than for \(S_I\): for example, the ratios were 6.01
versus 3.32 at the 5% unimodal endpoint and 3.80 versus 1.26 at the 15% delayed endpoint. No primary
contrast targeted \(S_I\); the six contrasts comprised three component and three challenge outcomes,
so this task separation is descriptive by design.

### 4.3 Relation to prior work

Our findings agree with general errors-in-variables and pretest-estimator warnings [6,16,17] and do
not make flexible input reconstruction or forcing-function diagnosis new [7–12]. Unlike recent
glucose latent-input studies [13,14], we do not propose a new recovery architecture or claim clinical
forecast improvement. Unlike general risk-aware fitted-model selection [15], we do not propose a
new risk distribution or rejection criterion.

The contribution is the controlled linkage of these established elements in one attributable
inverse problem: a calibrated upstream specification statistic, shape/noise-dependent detection,
an induced pretest estimator, and separately measured component, derived, and intervention risk.
The negative policy result is application-specific; the general phenomenon is prior art.

## 5. Limitations

This is a demonstration that diagnostic and scientific-risk boundaries can diverge, not a
characterization of when they diverge. The study uses one synthetic glucose plant, one observation
schedule, five scientific precision cells, one intervention challenge, and one flexible spline
construction. The two input generators test shape transport, not biological, clinical, or
population transport, and the spline's behavior does not characterize every Bayesian, Gaussian-
process, PINN, or state-space input model. Contrast and sample-size planning used a separate 12-seed
dataset from the same families; the 96 analysis seeds were disjoint. These are within-family
replication claims, not a second new-family validation.

Calibration and risk estimates are conditional on oracle knowledge of independent, homoscedastic
log-error scales. Estimating or misspecifying assay variance, or introducing heteroscedastic,
correlated, or censored measurement error, could alter diagnostic size and power, smoothing, and
estimator behavior; those cases were not tested. Supplying the same true scales to every policy
preserves the internal paired comparison but does not establish practical transport.

Mean and median best-policy labels differed in 10/21 cell-by-loss combinations, so descriptive mean
rankings should not be read as typical-case rankings. The paired t test directly targeted the
declared mean-risk estimand but disagreed with bootstrap and sign-flip sensitivity for P1; one valid
realization contributed 52.0% of its signed sum. We disclose robust descriptions without replacing
the primary rule after seeing the data. For P5, an opposite-signed point estimate did not meet the
Holm criterion in either direction, so it supports only nonconfirmation of the anticipated ranking.
Finally, no dosing, diagnostic, or treatment conclusion follows from a synthetic reference model.

## 6. Conclusion

A calibrated lack-of-fit test for a noisy upstream input model can be scientifically informative
without being a reliable estimator-selection policy. In the glucose minimal model, diagnostic
detectability changed with input shape and noise, while estimator risk changed additionally with
the component, derived quantity, or intervention task being protected. Consequential failure could
remain nearly undetected, and a small-run ranking could fail to receive multiplicity-controlled
support at higher precision. Input-model adequacy, estimator choice, and downstream scientific
reliability should therefore be validated as separate links rather than collapsed into one decision.

## Data and code availability

All experiments are synthetic. Configurations, source code, independent audits, table and figure
generation, and a cryptographic [release manifest](../results/release_manifest.json) accompany
the study. Generated raw result JSON is included only through that explicit inventory. No personal,
clinical, restricted, or identity-bearing data are used.

## Use of AI-assisted technologies

OpenAI Codex and Anthropic Claude were used under human direction during study development and
manuscript preparation to assist with literature discovery, experimental and software
implementation, statistical analysis, figure and table generation, manuscript drafting and editing,
and reproducibility audits. AI outputs were treated as provisional and checked against source
literature, executable code, stored results, or independent recomputation as applicable. The human
author made the final scientific and editorial decisions, reviewed the submitted materials, and
assumes responsibility for their accuracy and integrity. No AI system is listed as an author.

## References

1. Bergman RN, Ider YZ, Bowden CR, Cobelli C. Quantitative estimation of insulin sensitivity.
   *Am J Physiol*. 1979. https://doi.org/10.1152/ajpendo.1979.236.6.E667
2. Pillonetto G, Sparacino G, Cobelli C. Numerical non-identifiability regions of the minimal model
   of glucose kinetics. *Math Biosci*. 2003. https://doi.org/10.1016/S0025-5564(03)00044-0
3. Chin SV, Chappell MJ. Structural identifiability and indistinguishability analyses of the Minimal
   Model. *Comput Methods Programs Biomed*. 2011. https://doi.org/10.1016/j.cmpb.2010.08.012
4. Prigeon RL, et al. Reliability of error estimates from the minimal model. *Am J Physiol*. 1994.
   https://doi.org/10.1152/ajpendo.1994.266.2.E279
5. Villa-Tamayo MF, Pavan J, Breton MD. Analysis on the Practical Identifiability of the
   Subcutaneous Oral Glucose Minimal Model. *IFAC-PapersOnLine*. 2024.
   https://doi.org/10.1016/j.ifacol.2024.11.048
6. Bennett JE, Wakefield JC. Errors-in-variables in joint population pharmacokinetic/pharmacodynamic
   modeling. *Biometrics*. 2001. https://doi.org/10.1111/j.0006-341X.2001.00803.x
7. Liang H, Wu H. Parameter estimation for differential equation models using a framework of
   measurement error. *J Am Stat Assoc*. 2008. https://doi.org/10.1198/016214508000000797
8. Xue H, Miao H, Wu H. Sieve estimation of constant and time-varying coefficients in nonlinear ODE
   models. *Ann Stat*. 2010. https://doi.org/10.1214/09-AOS784
9. Wu H, Xue H, Kumar A. Numerical discretization-based estimation methods via penalized spline
   smoothing. *Biometrics*. 2012. https://doi.org/10.1111/j.1541-0420.2012.01752.x
10. Trägårdh M, Chappell MJ, Ahnmark A, et al. Input estimation for drug discovery using optimal
    control and Markov chain Monte Carlo approaches. *J Pharmacokinet Pharmacodyn*. 2016.
    https://doi.org/10.1007/s10928-016-9467-z
11. Hooker G. Forcing function diagnostics for nonlinear dynamics. *Biometrics*. 2009.
    https://doi.org/10.1111/j.1541-0420.2008.01172.x
12. Hooker G, Ellner SP. Goodness of fit in nonlinear dynamics: misspecified rates or misspecified
    states? *Ann Appl Stat*. 2015. https://doi.org/10.1214/15-AOAS828
13. Ozaslan B, et al. Personalized model identification for glucose dynamics from clinical data with
    incomplete inputs. *IEEE Trans Biomed Eng*. 2025. https://doi.org/10.1109/TBME.2025.3530711
14. Zhang C, Ma Y. Identification of physiological parameters and missing inputs in glucose dynamics
    via PINN-constrained inference. *Comput Methods Programs Biomed*. 2026.
    https://doi.org/10.1016/j.cmpb.2026.109335
15. René A, Longtin A. Selecting fitted models under epistemic uncertainty using a stochastic
    process on quantile functions. *Nat Commun*. 2025.
    https://doi.org/10.1038/s41467-025-64658-7
16. Danilov D, Magnus JR. On the harm that ignoring pretesting can cause. *J Econometrics*. 2004.
    https://doi.org/10.1016/j.jeconom.2003.10.018
17. Leeb H, Pötscher BM. Model selection and inference: facts and fiction. *Econometric Theory*.
    2005. https://doi.org/10.1017/S0266466605050036
