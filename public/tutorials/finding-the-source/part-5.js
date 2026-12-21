chapters[13]=String.raw`
# Separate the reusable work from the new case
The forward solver predicts readings from a release. A surrogate learns that direction too. It does not learn a direct map from noisy observations to source coordinates. This distinction lets us change a noise model or prior without automatically having to retrain the forward approximation.
Offline, solve for unit releases, train the branch and trunk, freeze the weights, and measure prediction errors on held-out positions. Online, accept a new observation vector $\mathbf d$, a sensor layout and a noise scale. No clean reading or true release parameter belongs in the online inputs.
At fixed sensors cache the matrix $T$ of trunk values. Given source coordinates $\mathbf s$, the predicted unit readings are
> \mathbf g_w(\mathbf s)=\varsigma(T\mathbf b(\mathbf s)+b_0\mathbf 1).
The vector $\mathbf1$ adds the same output bias at each station. Rate multiplies the whole expression. The inversion will call this cheap function many times.
# Estimate the error at the observations
At held-out source $j$, let $G_{ij}$ be the reference unit reading and $\hat G_{ij}$ the surrogate value. Divide each error by the peak magnitude for that source before pooling across the $M$ releases and $m$ sensors.
> a_{ij}=\frac{\hat G_{ij}-G_{ij}}{\max_k|G_{kj}|}
> e_{\rm rel}=\sqrt{\frac{1}{Mm}\sum_{j=1}^M\sum_{i=1}^m a_{ij}^2}
The 200 held-out releases give $e_{\rm rel}=0.163\%$ for the reference model. The 0.21% quoted for forward accuracy is a different statistic. It takes the median of relative vector norms over releases. One cannot substitute it without changing the model.
The true peak for a new case is unknown. Use the observed peak as a scale estimate, $\sigma_m=e_{\rm rel}\max_i|d_i|$. This is a practical approximation. The peak itself is noisy and the error may depend strongly on source location.
# Derive the modified likelihood
Write the data-minus-surrogate residual as measurement noise plus forward prediction discrepancy. For centred errors $a,b$,
> \operatorname{Var}(a+b)=E[(a+b)^2]
> {}=E[a^2]+E[b^2]+2E[ab]
The first two expectations are the individual variances and $E[ab]$ is their covariance because both means vanish.
Independence removes the covariance. If both terms are Gaussian with common scales across sensors and no cross-sensor correlation, their sum gives
> \sigma_{\rm eff}^2=\sigma_n^2+\sigma_m^2
> \Phi_w=\frac{\|\mathbf d-q\mathbf g_w\|^2}{2\sigma_{\rm eff}^2}.
With a peak of 3 the model term is $0.00489$. For $\sigma_n=0.15$ the combined scale is about 0.15008. Its effect on the variance is only about 0.106%. When the noise falls, that same model error becomes more important.
~Multiplying the entire squared misfit by a positive constant changes the spread of a uniform-prior posterior but leaves its minimum in place. Inflating a scalar variance cannot correct a biased forward map.
# Remove one parameter and constrain the other two
For each proposed position compute the rate that minimises the squared residual. The derivation in Chapter 5 applies unchanged because the effective scale is fixed for this case.
> q_*=\operatorname{clip}\left(\frac{\mathbf g_w^\top\mathbf d}{\mathbf g_w^\top\mathbf g_w},0.5,2\right)
Avoid division if the sensor response is effectively zero. For each position coordinate with lower and upper limits $l,h$, transform an unrestricted variable $u$ by a sigmoid.
> s=l+(h-l)p,\qquad p=\frac1{1+e^{-u}}
> \frac{ds}{du}=(h-l)p(1-p)
At $u=0$ the coordinate lies halfway across its interval. Near either bound the derivative becomes small. This smooth parametrisation keeps iterates feasible but can slow motion near a boundary. Check boundary fits separately. This is a coordinate change for optimisation. Sampling a density in transformed coordinates would also require the Jacobian factor.
# Differentiate the profiled objective
Let $\mathbf r=\mathbf d-q_*\mathbf g_w$. At an interior best rate $\mathbf r^\top\mathbf g_w=0$. Differentiating with respect to a position component $s$ gives two terms.
> \frac{d\Phi_w}{ds}=-\frac{\mathbf r^\top}{\sigma_{\rm eff}^2}\left(q_*\frac{d\mathbf g_w}{ds}+\mathbf g_w\frac{dq_*}{ds}\right)
The second term vanishes by orthogonality. On an interval where clipping is active the rate is constant, so its derivative is zero there too. At a switch of active constraint, check smoothness before trusting curvature estimates.
The implementation tries 32 initial positions, runs 100 Adam updates at learning rate 0.1 in parallel and retains the smallest final misfit. Combining independent losses into a sum gives a separate gradient for each starting point. Agreement across starts is useful evidence. A dense grid is an independent way to look for missed modes.
# Put uncertainty back into the answer
Profiling is a shortcut for the optimum. For credible intervals return to the three-dimensional likelihood. A Laplace approximation uses the Hessian with respect to physical coordinates and rate. A sampler instead proposes all three parameters and rejects states outside the prior box.
On 200 validation scenarios the reference surrogate with the error term covered $x_0,y_0,q$ individually in 95.0%, 94.5% and 95.5% of cases. All three intervals covered simultaneously in 86.5%. A surrogate trained on 30 solves still had median location error 0.039 but crosswind coordinate coverage fell to 89.5%. A point metric alone missed that problem.
!Set both error scales to 0.05. Compare the effective scale with 0.10. Now set the model error to zero. Explain why adding independent uncertainties differs from adding two systematic shifts.
?A surrogate has a relative RMS error of 2% and the peak reading is 5. The sensor noise standard deviation is 0.1. Find the combined variance and standard deviation.
The model scale is $0.02(5)=0.1$. The variance is $0.01+0.01=0.02$ and the standard deviation is about 0.1414. Using 0.2 would implicitly treat the errors as perfectly positively correlated.
?For the horizontal interval $[0.2,0.8]$, find the unconstrained variable corresponding to $x_0=0.65$.
The box fraction is $(0.65-0.2)/0.6=0.75$. Invert the sigmoid using $u=\log(p/(1-p))=\log3\approx1.099$. The derivative there is $0.6(0.75)(0.25)=0.1125$.
`;

chapters[14]=String.raw`
# Design a paired comparison
Suppose one method is tested on releases near the sensors and another on distant releases with weak signals. A difference in median error might reflect those case selections alone. Give each method the same true sources, sensor locations, forward data and noise draws.
The nominal comparison keeps 20 validation scenarios for method development and 50 separate test scenarios for reporting. Draw a source in the box and solve on the refined grid. For each sensor draw a standard normal value $z_i$ once. With noise fraction $\rho$ form
> d_i(\rho)=F_i^{\rm fine}+\rho\max_jF_j^{\rm fine}\,z_i.
Reuse those standard normal draws when sweeping the noise fraction. This isolates the effect of scaling noise from the effect of drawing a different sample. Only the evaluator sees the truth. The two PINNs were run on the first five test scenarios, so comparisons that include them must restrict the other methods to those five.
# Resolve position error along the wind
Subtract the true position from the estimate. Write $\Delta x=\hat x_0-x_0$ and $\Delta y=\hat y_0-y_0$. The ordinary distance is the Euclidean length. To understand why it is large, project onto the wind direction and its perpendicular.
> e_\parallel=\Delta x\cos\alpha+\Delta y\sin\alpha
> e_\perp=-\Delta x\sin\alpha+\Delta y\cos\alpha
Square and add. The mixed products cancel and $\sin^2\alpha+\cos^2\alpha=1$ gives $e_\parallel^2+e_\perp^2=\Delta x^2+\Delta y^2$. Report absolute component errors to avoid cancellations across releases.
For $\Delta x=0.04$ and $\Delta y=0.01$ at ten degrees, $e_\parallel\approx0.0411$ and $e_\perp\approx0.0029$. Almost all of the location error lies along the wind. Compute relative rate error separately as $|\hat q-q|/q$. A rate estimate of 1.2 for truth 1.25 has error 4%.
# Read the distribution of test errors
Sort the 50 distances. The median is the average of the two central values. A 90th percentile describes an adverse case that about nine tenths of cases do not exceed. It is informative when a method occasionally fails badly.
%Method at 5% noise|Median distance|90th percentile|Median rate error
%Response table|0.040|0.100|2.7%
%DeepONet|0.042|0.101|2.7%
%Gaussian plume|0.048|0.105|3.0%
The no-skill box centre has median error 0.185. The table reduces the median by about $1-0.040/0.185=78\%$. Its along-wind and crosswind component medians are 0.039 and 0.005. Their ratio is about 7.8. The median of a distance cannot generally be recovered by combining the two component medians.
To compare two methods on individual cases, compute $\Delta_j=e_{A,j}-e_{B,j}$ for each shared case. Report the distribution of these differences or resample whole paired cases to quantify uncertainty. Subtracting separately reported medians need not equal the median paired difference.
# Test uncertainty separately
An interval can look narrow because the method is precise or because it is overconfident. Pair its width with empirical coverage. For nominal level $p$ and intervals $[l_j,u_j]$, use an indicator equal to one when the truth lies inside.
> \widehat C_p=\frac1N\sum_{j=1}^N\mathbf1\{l_j\le\theta_j^{\rm true}\le u_j\}
In the 50 test cases the DeepONet sampler and Laplace approximation both had 96%, 98% and 96% coverage for the three coordinates at the 95% level. The median horizontal interval widths were 0.234 and 0.246 respectively. Similar coverage can conceal a width difference.
A second diagnostic is the reduced chi-square. Fitting three locally independent parameters to eight independent Gaussian readings leaves roughly five residual degrees of freedom.
> \chi^2_{\rm red}=\frac1{8-3}\sum_{i=1}^{8}\left(\frac{d_i-F_i(\hat\theta)}{\sigma_n}\right)^2
For a correct linear model with interior solution its expected value is one. The distribution is skewed, so its median is lower, near 0.87 for five degrees of freedom. This checks residual size. It cannot certify the release location.
# Change the noise to expose approximation error
%Noise|Table error|Plume error|DeepONet error|Plume 95% coverage
%1%|0.008|0.016|0.010|78%
%2%|0.017|0.024|0.017|91%
%5%|0.040|0.048|0.042|95%
%10%|0.077|0.085|0.078|96%
At 1% noise the plume has twice the median distance of the table. At 10% noise the ratio is only about 1.10. The approximate physics has not improved at high noise. Measurement variability now dominates the differences. The coverage column pools individual parameter intervals, which are dependent within a scenario.
# Account for cost over repeated cases
If setup costs $A$ seconds and each subsequent case costs $b$, the serial total after $N$ cases is $A+Nb$. Equal totals for two methods occur at $N=(A_2-A_1)/(b_1-b_2)$ when the denominator is nonzero.
The forward-built table cost 15.6 seconds. DeepONet data generation and training cost $4.9+76.1=81.0$ seconds. The reported median online times were 0.177 seconds for table inversion with local refinement and 0.0699 seconds for surrogate MAP and Laplace.
> N\approx\frac{81.0-15.6}{0.177-0.0699}\approx611
This illustrative crossing changes if the table is built with eight adjoints, if local refinement is omitted, or if posterior sampling is required. The table grid search by itself took about 1.3 milliseconds. Timings are machine dependent and the procedures return different summaries.
!Compare 50 cases with 1,000 in the time chart. The bars show only repeated online work. Add the setup times by hand and decide whether the same ranking holds.
?A nominal 95% interval includes the true horizontal coordinate 48 times in 50 cases. Is this evidence of serious overcoverage?
The empirical fraction is $48/50=0.96$. Under independent cases the standard deviation of this fraction near 0.95 is about 0.031. A one-percentage-point difference is small relative to that variation.
?A method gives errors $(1,2,20)$ and a second gives $(0,10,11)$ for the same three cases. Compare their medians and the paired differences.
The separate medians are 2 and 10, a difference of $-8$. Paired differences are $(1,-8,9)$ with median 1. The first method actually loses on two cases. Always state the quantity being compared.
`;

chapters[15]=String.raw`
# Separate measurement noise from wrong physics
Let $\zeta$ collect meteorological quantities such as wind speed, angle and diffusivity. The true environment is $\zeta_*$ while the inversion fixes it at $\zeta_0$. Write $\theta_*$ for the actual source. The observed data satisfy
> \mathbf d=F(\theta_*,\zeta_*)+\boldsymbol\varepsilon.
Add and subtract the model evaluated at the correct source under the assumed weather. The discrepancy $\mathbf b$ is the prediction change caused by weather alone.
> \mathbf b=F(\theta_*,\zeta_*)-F(\theta_*,\zeta_0)
> \mathbf d=F(\theta_*,\zeta_0)+\mathbf b+\boldsymbol\varepsilon
Repeat the measurement in the same conditions. The random noise averages toward zero. A persistent discrepancy remains. Increasing the number of measurements can make the estimated source more confidently wrong.
# Derive the displacement of the estimate
Linearise the assumed model around the true source, using $J=\partial F/\partial\theta$ at $(\theta_*,\zeta_0)$. A position and rate adjustment $\delta$ changes its predictions by $J\delta$. The new residual is approximately $\mathbf b+\boldsymbol\varepsilon-J\delta$.
For independent equal-variance errors differentiate the squared norm as in Chapter 5. Assuming full column rank and no active bound,
> \hat\delta\approx(J^\top J)^{-1}J^\top(\mathbf b+\boldsymbol\varepsilon).
Taking the expectation over measurement noise gives a bias and a covariance.
> E[\hat\delta]\approx(J^\top J)^{-1}J^\top\mathbf b
> \operatorname{Cov}(\hat\delta)\approx\sigma_n^2(J^\top J)^{-1}
The reported standard deviations can shrink with the measurement noise even when the expected displacement stays fixed. The mean squared error combines variance and squared bias. A covariance calculation alone misses the second contribution.
# Understand why a good fit can be misleading
Substitute the displacement into the residual. Define the projection $P=J(J^\top J)^{-1}J^\top$. It keeps precisely the part of a reading vector that can be reproduced by small source changes.
> \mathbf r_{\rm fit}\approx(I-P)(\mathbf b+\boldsymbol\varepsilon)
For any vector $\mathbf v$, $PJ\mathbf v=J\mathbf v$. Thus if the model error happens to equal $J\mathbf v$, it is entirely absorbed into a source displacement $\mathbf v$. The residual looks like ordinary fitted noise.
For an explicit two-reading example take one unknown, $J=(1,2)^\top$ and $\mathbf b=(0.1,0.2)^\top$. The bias is $(0.1+0.4)/5=0.1$ and the remaining discrepancy is zero. In contrast $(0.2,-0.1)^\top$ is perpendicular to $J$. It changes the fit statistic but gives no first-order bias.
# Predict the direction of the error
A Gaussian cross-section has variance $\sigma^2+2K\xi/U$. Match the observed width using the same initial variance. Subtract the initial contribution and cancel two.
> \frac{K_{\rm fit}\xi_{\rm fit}}{U_{\rm fit}}=\frac{K_{\rm true}\xi_{\rm true}}{U_{\rm true}}
> \frac{\xi_{\rm fit}}{\xi_{\rm true}}=\frac{K_{\rm true}}{K_{\rm fit}}\frac{U_{\rm fit}}{U_{\rm true}}
If true diffusivity is 25% lower than assumed, the inferred distance is 75% of the true distance at equal wind speed. The fitted release moves toward the sensor line. If true speed is 20% higher than assumed, the inferred distance is about 83% of the true distance at fixed diffusivity.
The area across the plume is $q/U$. Matching this area requires $q_{\rm fit}/q_{\rm true}=U_{\rm fit}/U_{\rm true}$. The speed error therefore affects both distance and rate. A direction error $\Delta\alpha$ instead displaces the centreline sideways by about $\xi\Delta\alpha$ for small angles in radians. At distance one, five degrees means about 0.087.
~These relations match a single idealised cross-section. Several sensor lines, walls and the prior box constrain how much compensation is possible. Use the formulas to predict the sign and rough scale of a bias.
# Read the controlled experiment
Use the same 50 releases with 5% noise, generate data under changed conditions and keep the inversion at nominal physics. The table gives median position errors and a fit diagnostic for the response table, alongside pooled 95% interval coverage for the surrogate sampler.
%Data generation|Position error|Reduced chi-square|Coverage
%Nominal|0.040|0.86|97%
%Diffusivity 25% lower|0.136|1.19|62%
%Diffusivity 25% higher|0.105|1.00|71%
%Direction 5° higher|0.081|2.13|67%
%Speed 20% higher|0.087|1.12|57%
The higher-diffusivity case gives a median reduced chi-square of 1.00 even as position error grows by a factor of $0.105/0.040\approx2.63$. Wind direction is harder to hide because different distances accumulate different lateral shifts. The diagnostic reacts more strongly in that case.
# Propagate uncertain weather
Assign plausible meteorologies weights based on external measurements. For each weather choice compute the likelihood of each candidate source. Average these likelihoods with the weather prior before normalising over the source, assuming independent source and weather priors.
> p(\theta\mid\mathbf d)\propto p(\theta)\int p(\mathbf d\mid\theta,\zeta)p(\zeta)\,d\zeta
A local alternative is to linearise weather effects with Jacobian $J_\zeta$. With independent weather errors of covariance $C_\zeta$, the extra observation covariance is $J_\zeta C_\zeta J_\zeta^\top$. A single wind error can move several readings together, so adding independent noise at each station loses information about that structure.
!Set true diffusivity to 0.015 and assumed diffusivity to 0.020. Now reverse them. Explain why the two distance ratios are reciprocals despite equal absolute parameter differences.
?A true release is 0.8 units upwind. The model uses speed 1 while the true speed is 1.2. With correct diffusivity, what distance and rate would a single ideal cross-section imply for true rate 1.5?
Multiply each by $1/1.2$. The fitted distance is approximately 0.667 and the fitted rate is 1.25. The two compensations preserve width and crosswind area simultaneously.
?If noise standard deviation halves and model bias stays constant, what happens to bias measured in reported standard deviations?
In the local calculation each reported standard deviation halves. The ratio of fixed bias to that standard deviation doubles. This is one reason high-precision sensors can expose previously hidden modelling errors.
`;

chapters[16]=String.raw`
# Design before measurements exist
Imagine choosing eight locations from many possible sites. A sensor in the strongest part of the plume may be excellent for estimating rate. A weaker reading on the flank may be better for detecting a small displacement. We need a way to ask which parameter changes a proposed layout can distinguish.
For one hypothetical source define the sensitivity row $\mathbf j_i=\partial F_i/\partial\theta$. It contains the changes in the predicted reading at station $i$ per unit change in each source parameter. Stack these rows to form $J$. For a small perturbation $\delta$, the predicted changes are approximately $J\delta$.
# Derive the Fisher information
With independent Gaussian noise of fixed variance $\sigma_n^2$, the log likelihood is a constant minus $\|\mathbf d-F(\theta)\|^2/(2\sigma_n^2)$. Its gradient, called the score, is
> \mathbf s=\frac{J^\top(\mathbf d-F)}{\sigma_n^2}.
The Fisher information is the expected outer product of this score with itself under the proposed source. The residual is then pure noise, with $E[\boldsymbol\varepsilon\boldsymbol\varepsilon^\top]=\sigma_n^2I$.
> \mathcal I=E[\mathbf s\mathbf s^\top]=\frac{J^\top J}{\sigma_n^2}
> \mathcal I=\sum_i\frac{\mathbf j_i^\top\mathbf j_i}{\sigma_n^2}
Each station adds a matrix of rank at most one. Repeating a location improves precision in the direction it measures. Only a genuinely different row can add a missing direction. Importantly, the calculation uses predictions and their derivatives, so we can do it before the release.
# See the geometry in two dimensions
Take two parameters and two unit sensitivity rows with angle $\beta$ between them. Choose coordinates so the first row is horizontal. Let the noise variance be one.
> J=\begin{pmatrix}1&0\\\cos\beta&\sin\beta\end{pmatrix}
> \det(J^\top J)=(\det J)^2=\sin^2\beta
Parallel or opposite rows give zero determinant. At 90 degrees the determinant reaches one. If the rows have lengths $a$ and $b$, the determinant becomes $a^2b^2\sin^2\beta$. A good layout needs both strong responses and independent directions.
# Rank complete layouts
Near a posterior peak, approximate the precision by $M=\mathcal I+P$, where $P$ represents prior information. For design, approximate an independent uniform interval of width $w$ by a Gaussian with variance $w^2/12$. The corresponding precision is $12/w^2$. This convenient surrogate for a box does not reproduce its hard edges.
Diagonalise $M$ into orthogonal directions with eigenvalues $\lambda_k$. The ellipsoid $\delta^\top M\delta\le c$ has semiaxes $\sqrt{c/\lambda_k}$. Multiply the axis lengths to find the volume scaling.
> V\propto\prod_k\lambda_k^{-1/2}=\det(M)^{-1/2}
D-optimal design maximises the log determinant. Since the release is unknown, average over candidate releases from the prior. For a layout $S$ and $N$ sampled sources the estimated criterion is
> \Psi_D(S)=\frac1N\sum_{j=1}^N\log\det M(S;\theta_j).
Use the same sample of possible releases for every competing layout. To evaluate many sites efficiently, differentiate $A\mathbf c=\mathbf f(\theta)$ with fixed $A$. Each derivative solves $A\mathbf c_{\theta_j}=\mathbf f_{\theta_j}$ and can reuse the same factorisation. Sample the resulting sensitivity fields at candidate sites.
# Remove information spent estimating weather
Let $\zeta=(\alpha,K)$ be unknown in addition to the three source parameters. Partition the joint precision into source, interaction and weather blocks. For small displacements $x$ in source coordinates and $z$ in weather coordinates the quadratic penalty is
> x^\top Ax+2x^\top Bz+z^\top Cz.
Complete the square in $z$ by adding and subtracting $x^\top BC^{-1}B^\top x$. The result is
> (z+C^{-1}B^\top x)^\top C(z+C^{-1}B^\top x)
> {}+x^\top(A-BC^{-1}B^\top)x.
Integrating the first Gaussian factor over weather contributes a constant in this local approximation. The remaining source precision is the Schur complement $A-BC^{-1}B^\top$. A source-focused design, often called $D_s$, maximises its log determinant. Averaging the known-weather score over weather does not subtract this loss of information.
# Prove why a second line matters
On the vertical line $x=s$, approximate the cross-section by a Gaussian whose downwind distance is evaluated at the centreline. The centre $c_s$ and width $v_s$ measured along the vertical line satisfy
> c_s=y_0+(s-x_0)\tan\alpha
> v_s^2\cos^2\alpha=\sigma^2+\frac{2K(s-x_0)}{U\cos\alpha}.
Its peak is $q/(\sqrt{2\pi}Uv_s\cos\alpha)$. No matter how densely we sample this single bell curve, there are only three features for five unknowns. The sensitivity matrix factors through those three features and has rank at most three in this approximation.
For two lines subtract the centres and the squared widths. The intercepts cancel.
> \tan\alpha=\frac{c_2-c_1}{s_2-s_1}
> K=\frac{U\cos^3\alpha}{2}\frac{v_2^2-v_1^2}{s_2-s_1}
With known $U,\sigma$ and nonzero spread, recover $x_0$ from either width, $y_0$ from its centre, and $q$ from its peak. For clean positive measurements, three distinct points can determine a Gaussian profile by fitting a quadratic to its logarithm. In noise, very weak readings and small line separations make the subtractions unstable.
# Test the design on actual inversions
The extended synthetic study used 200 releases, uncertain angle and diffusivity, a noise floor plus a relative term, and one kilometre per domain unit. These numbers are metres and use a different noise model from Chapter 14. The source-focused layout moved three of eight sensors to a distant second line.
%Layout|Weather known|Weather marginalised|Wrongly fixed
%Reference|22.4 m|44.6 m|73.5 m
%Weather-averaged D|13.4 m|49.2 m|55.1 m
%Source-focused D|16.8 m|31.3 m|55.4 m
Known weather rewards close sensors. Estimating weather reverses the ranking. Wrongly fixing it reduced coverage to roughly 55–58% across the layouts. Choosing stations cannot by itself repair an incorrect likelihood.
!Compare angles of 30°, 90° and 150°. Explain the symmetry about 90° and why two opposite sensitivity rows still leave one direction unmeasured.
?For joint precision blocks $A=9$, $B=4$ and $C=4$, compare the source variances with weather known and unknown.
Known weather gives variance $1/9$. With weather uncertain the remaining precision is $9-16/4=5$, giving variance $1/5$. The standard deviation grows by a factor $\sqrt{9/5}$.
?Two sensor lines are 0.6 units apart. Their fitted centres differ by 0.106 units. Estimate the wind angle.
The slope is $0.106/0.6\approx0.1767$, so $\alpha=\arctan(0.1767)\approx10.0^\circ$. Halving the line separation would double the slope error caused by the same absolute centre error.
`;

chapters[17]=String.raw`
# Read the field experiment as a data problem
In the summer of 1956 near O’Neill, Nebraska, Project Prairie Grass released sulphur dioxide for ten minutes at a time over flat grassland. The source was 0.46 m above the ground, or 1.5 m in the last few runs. Samplers 1.5 m high stood on arcs at 50, 100, 200, 400 and 800 m. Up to 545 stations reported a time-averaged concentration for each run.
The study compared two transcriptions, discarded disputed and doubtful entries, applied evaporation corrections and required complete wind records. Sixty runs remained. A typical run has about 499 usable stations but only around 80 measurable concentrations. Discarding all the others would discard most evidence about where the plume did not pass.
Distinguish a missing station, which tells us nothing, from a working station that reports a concentration below its detection limit. The latter is a censored observation. It tells us an inequality even though it does not supply a precise number.
# Build a concentration model with the correct units
The ideal two-dimensional field gives amount per area. Here the readings are amount per volume. Let $\xi$ be downwind distance, $\eta$ crosswind offset, $h$ release height, $z$ sampler height and $U$ wind speed. Define a normalised Gaussian density of width $s$.
> \phi_s(t)=\frac{1}{s\sqrt{2\pi}}\exp[-t^2/(2s^2)]
The horizontal density integrates to one. The reflected vertical profile also integrates to one over nonnegative heights. Multiply them by the amount transported per unit length, $q/U$.
> H=\phi_{\sigma_y}(\eta)
> V=\phi_{\sigma_z}(z-h)+\phi_{\sigma_z}(z+h)
> \mu=\frac qU HV
For $q$ in grams per second and $U$ in metres per second, $q/U$ is grams per metre. The two densities each contribute inverse metres. Multiply the result by 1,000 to convert grams per cubic metre to milligrams per cubic metre. Apply the downstream formula only where $\xi>0$.
# Estimate widths from weather
A small angular change in radians moves the centreline sideways by about distance times angle. If the measured wind angle has standard deviation $\sigma_\theta$, a first horizontal width is $\xi\sigma_\theta$. The operational rule reduces the rate of growth at large distances. For neutral stability, class D, the vertical curve is also empirical. Both formulas below take distance in metres.
> \sigma_y=\frac{\sigma_\theta\xi}{\sqrt{1+10^{-4}\xi}}
> \sigma_z=\frac{0.06\xi}{\sqrt{1+0.0015\xi}}\quad\text{(class D)}
At $\xi=100$ m and $\sigma_\theta=10^\circ=0.1745$ radians, these give approximately 17.37 m and 5.60 m. Inserting ten directly instead of its radian equivalent would exaggerate the horizontal width by a factor of about 57.
For a numerical example take $q=60$ g/s, $U=4$ m/s and $\eta=0$. The horizontal density is approximately $0.0230$ per metre. The two vertical terms at $z=1.5$ and $h=0.46$ sum to about $0.137$ per metre. The resulting prediction is about $15(0.0230)(0.137)=0.0473$ grams per cubic metre, or 47.3 milligrams per cubic metre.
This example assumes class D. Actual vertical spreading changes with atmospheric stability. Strong heating promotes vertical mixing and stable nighttime conditions suppress it. The field model uses a stability-specific curve and allows an angle correction and a common dispersion multiplier.
# Measure forward error before inversion
Put the known experimental releases into the model. For positive readings define success within a factor of two by $1/2\le\mu_i/y_i\le2$. Average the indicators over the chosen observations. In this study about 51% of the evaluated readings satisfied that condition with measured weather.
A prediction of 2 for an observation of 1 and a prediction of 200 for an observation of 100 have very different absolute errors. Both are off by the same factor. This is a reason to consider log residuals, but the data also contain zeros, thresholds and extreme deviations.
# Derive three candidate likelihoods
First try a Gaussian error whose variance grows with predicted concentration, $v_i=\sigma_0^2+r^2\mu_i^2$. The instrument floor $\sigma_0$ matters at low concentrations. The term $r\mu_i$ allows proportional error at high concentrations. Taking the negative logarithm of the Gaussian density gives
> L_i=\frac{(y_i-\mu_i)^2}{2v_i}+\frac12\log v_i+\text{constant}.
The logarithm of variance must remain because the prediction changes the denominator. Without it, large assumed variances could make observations artificially cheap to fit. The chosen relative error reached the search limit of 100%, a warning that the assumed family or search range was inadequate.
Next introduce an offset $c_0>0$ and a positive log scale $s$. Define
> z_i=\frac{\log(y_i+c_0)-\log(\mu_i+c_0)}{s}.
A log-normal error model treats this as standard normal. For a detected value the density transformation contributes $1/[s(y_i+c_0)]$. This factor matters when fitting $s$ or $c_0$. As $c_0$ becomes very large, $\log(1+y/c_0)\approx y/c_0$ and the difference reverts to approximately $(y-\mu)/c_0$. In the study the search drifted toward that limit, and the model was set aside without being applied to the test runs.
The cause was a coding error. The factor $1/(y_i+c_0)$ had been left out, and without it a larger $c_0$ always raises the likelihood. With the factor restored, the best fit on the calibration runs is a purely multiplicative error with $s=2.8$, a factor of about 16. The additive limit is about 8,400 log-likelihood units worse. Even the corrected fit describes the data poorly. A light-tailed model can only accommodate a few very large misfits by becoming wide for every reading.
~A term may be dropped from a likelihood when it does not depend on the unknowns. That stops being true as soon as a quantity it does depend on, here $c_0$, is fitted as well.
The third attempt used a Student distribution with $\nu$ degrees of freedom for $z_i$. At fixed scale and offset the part of its negative log likelihood varying with the prediction is
> L_i=\frac{\nu+1}{2}\log(1+z_i^2/\nu).
Its derivative with respect to $z_i$ is $(\nu+1)z_i/(\nu+z_i^2)$. At large discrepancies that derivative shrinks, whereas the Gaussian derivative grows as $z_i$. The fitted log scale was 1.4 with $\nu=2$, and on the calibration runs this model beats the corrected log-normal fit by 588 log-likelihood units. A shift of one scale corresponds to a factor $e^{1.4}\approx4.06$ in offset concentration. This scale is not a standard deviation.
# Include nondetections and uncertain weather
If the report says only $y_i<L_i^{\rm det}$, use the probability of this event. Let $T_\nu$ be the cumulative distribution function of a standard Student variable. Because the logarithm is increasing,
> z_{\rm lim}=\frac{\log(L_i^{\rm det}+c_0)-\log(\mu_i+c_0)}{s}
> P(y_i<L_i^{\rm det}\mid\mu_i)=T_\nu(z_{\rm lim}).
An unexpectedly large prediction at a quiet station yields a small probability. Use the logarithm of that probability in the joint log likelihood. A missing station contributes no term.
The search used a 60 m by 60 m position box and rates from 20 to 160 g/s. With uncertain weather it also considered angle offsets from −15° to 15° and width multipliers from 0.5 to 2. A grid of $31^2$ positions, 30 rates, 13 offsets and 9 multipliers has 3,373,110 combinations. Sum the posterior over the last two dimensions before reporting source intervals.
# Interpret results with limited evidence
Alternating runs provided calibration and test groups. The first Gaussian test results were already known when the Student model was selected. This weakens the independence of that comparison. Also, only runs with at least three usable readings among the selected stations entered the inversion.
%Eight stations at 50 m|Runs|Median distance|East coverage|East width
%Gaussian, fixed weather|25|8.2 m|68%|18 m
%Gaussian, integrated weather|25|6.8 m|100%|39 m
%Student, fixed weather|29|10.6 m|93%|17 m
%Student, integrated weather|29|6.6 m|100%|38 m
Weather uncertainty widened the intervals substantially. With 25 independent cases and genuinely calibrated 95% intervals the probability of covering every case would still be $0.95^{25}\approx0.277$. At this level a correct interval cannot be told from one that is too wide.
Lower levels can decide. With weather integrated, position intervals that claim 50% contained the truth in 84% of cases with Gaussian errors and 90% with Student errors. These intervals are too wide, probably because the prior allows wind offsets much larger than those found. With weather fixed the same level gave 40% and 29%, which is overconfident.
The source-focused layout favoured by synthetic calculations showed no advantage here. With weather integrated out, its median distance was 11.1 m versus 6.8 m for the known-weather design under Gaussian errors. With some 25 runs and several comparisons this difference is not significant, so the data do not show that the ranking reversed. Local information scores inherit the quality of their model. Check designs on real releases before trusting the ranking.
!The exercise uses positive readings without an offset. Compare observed/predicted pairs 10/5 and 5/10. Then try 20/10. Explain what happens to the log error and why censored readings require a different calculation.
?For a nondetection, suppose the model predicts exactly the detection threshold. What is its contribution under the symmetric log Student model?
The two logarithms coincide, giving $z_{\rm lim}=0$. Half the symmetric density lies below zero. The observation contributes probability 0.5, or negative log likelihood $-\log(0.5)\approx0.693$.
?At $z=5$, compare the Gaussian loss derivative with the Student derivative for two degrees of freedom.
The Gaussian derivative is 5. The Student derivative is $3(5)/(2+25)=15/27\approx0.556$. The large residual has much less influence on the Student fit.
`;

chapters[18]=String.raw`
# Specify the decision before choosing a method
A team hands you eight readings and asks where the release was. Ask what answer will be used. A single coordinate, a probability map, an interval for emission rate and a full concentration field require different calculations. Decide which quantity matters, how much error is tolerable and when the answer is needed.
Write the forward model, list known and unknown inputs, specify a measurement model and state the range of plausible sources. Sketch which sensor patterns could be confused. If the downstream width can be matched by changing either distance or diffusivity, a faster optimiser cannot tell those effects apart without extra information.
# Derive the estimator from the loss
Suppose the posterior assigns probabilities $P_j$ to candidate positions $\mathbf s_j$. You must announce a single point $\mathbf a$. For squared distance, the expected penalty is
> R(\mathbf a)=\sum_j P_j\|\mathbf a-\mathbf s_j\|^2.
Expand each square and use $\sum_j P_j=1$. The last term below is independent of the announced point.
> R(\mathbf a)=\|\mathbf a\|^2-2\mathbf a^\top\bar{\mathbf s}+\sum_jP_j\|\mathbf s_j\|^2
> \bar{\mathbf s}=\sum_jP_j\mathbf s_j
Differentiate. The gradient $2(\mathbf a-\bar{\mathbf s})$ vanishes at the posterior mean. For a discrete decision scored by whether the exact chosen cell is correct, the expected success probability is the mass of that cell, so choose the largest one.
For positions 0.2 and 0.8 with probabilities 0.6 and 0.4, the most probable cell is 0.2 and the mean is 0.44. The mean is best for squared distance even though neither candidate lies there. In a multimodal case report the map as well. If a team searches a disk of fixed radius, maximise the sum of probabilities inside the disk instead.
# Estimate computation and memory
If parameter $j$ has $n_j$ possible values, every choice can be paired with all choices of the other parameters. Multiplication gives
> N=\prod_{j=1}^d n_j
If every parameter uses the same number $n$ of grid values, this simplifies to $N=n^d$.
Fifty values per parameter means 125,000 combinations in three dimensions. In five dimensions this becomes 312,500,000. Storing one eight-byte number per combination takes 2.5 billion bytes before temporary arrays or predicted readings. Adding a sixth parameter multiplies that memory by 50.
A grid may still be useful if structure lets us avoid storing all combinations. Profile rate analytically for a point estimate, or stream through rate slices and accumulate marginal weights for a posterior. Cache unit responses for each fixed weather setting. These tricks reduce particular costs but do not remove the exponential growth in all remaining dimensions.
# Decide what can be reused
For a fixed linear transport matrix $A$, $m$ sensors and $N_s$ source positions, building a response table takes either $N_s$ forward solves or $m$ transposed solves plus the source pairings. When the sensor layout changes, adjoints for those sensors must be recomputed. When the wind changes, the operator changes and both the table and factorisation may need replacement.
If the solver is a black box, a Gaussian process can fill a table from a subset of positions. On 50 synthetic tests with grid MAP estimates and no continuous refinement, the 100-solve emulator had median distance zero from the exact grid estimate and a maximum difference of 0.021. At 300 solves the largest difference was 0.005. Agreement with the exact grid measures approximation error. Both estimates can still miss the truth.
%Need|First calculation|What to check
%Quick location with moderate noise|Fit a Gaussian plume|Boundary effects and noise sweep
%Few unknowns, fixed sensors|Adjoint table and grid posterior|Grid resolution and source bounds
%Few expensive black-box solves|Gaussian process for readings|Held-out sensor errors
%Many full maps|POD with coefficient interpolation|Projection and reconstruction errors
%Known free-space response|Analytic field plus correction|Independent boundary and field residuals
%Uncertain wind and spread|Joint likelihood and marginalisation|Coverage and layout sensitivity
%High-dimensional or field input|Evaluate a surrogate with sampling|Mixing, distribution shift and validation cost
The last row is a direction to investigate. The benchmark did not demonstrate that a neural operator wins for a time-varying wind field or many simultaneous sources.
# Budget errors as well as time
Break a discrepancy at the true release into measurement noise, wrong physics, discretisation error and surrogate error. Introduce $F_{\rm actual}$, the idealised continuous model $F$, its numerical solution $F_h$ and a surrogate $\hat F$. Add and subtract intermediate predictions.
> \mathbf d-\hat F=\boldsymbol\varepsilon+(F_{\rm actual}-F)
> \hphantom{\mathbf d-\hat F={}}+(F-F_h)+(F_h-\hat F)
This is an identity when all predictions refer to the same parameters. Squaring the total introduces cross terms. Adding variances alone requires appropriate independence or zero covariance and leaves systematic bias unaddressed.
Use independent evidence for each contribution. Refine the mesh to test discretisation, compare the surrogate against unseen numerical solves, and compare the physical model against measured releases. If numerical and surrogate errors are tiny compared with uncertainty in wind, improving a network’s final decimal is unlikely to improve the inferred location.
# Capstone · Reconstruct a release from two profiles
Consider two clean Gaussian cross-sections below a horizontal wind of known speed $U=1$. Let the initial width be 0.03. At $x_1=1.0$ the fitted variance is 0.0249 and at $x_2=1.6$ it is 0.0489. Both profiles have centre 0.40 and area 1.50. Recover the release without an optimiser.
First write $v_i=\sigma^2+2K(x_i-x_0)/U$. Subtraction removes the source coordinate and initial variance.
> K=\frac{U(v_2-v_1)}{2(x_2-x_1)}=\frac{0.024}{1.2}=0.02
Now substitute the inferred diffusivity into the first profile.
> x_0=x_1-\frac{U(v_1-\sigma^2)}{2K}
> x_0=1-\frac{0.024}{0.04}=0.40
The wind is horizontal, so $y_0=0.40$. Since the crosswind area is $q/U$, the emission rate is 1.50. Check the second profile independently by substitution. Its variance is $0.0009+0.04(1.6-0.4)=0.0489$.
Now take away the second line. One equation remains for both $K$ and $x_0$. With $K=0.03$ we would infer $x_0=0.60$ and reproduce the first profile just as well. This is the ambiguity that the design problem in Chapter 16 was built to resolve.
# Report an answer someone can evaluate
A complete analysis states the measured inputs and units, the forward approximation, unknowns, priors, noise assumptions, estimated source and uncertainty. Include a residual plot or summary, a sensitivity test to weather, and comparisons with a simple baseline. Report setup and repeated costs separately.
On this steady synthetic problem the response table provides a stringent reference, and several faster approximations reach similar location errors at 5% noise. The plain inverse PINN struggled with the narrow source. On real releases, weather and observation assumptions substantially changed interval coverage. Treat each conclusion as conditional on its experiment.
!Increase the number of unknowns from three to five at 50 values each. Then reduce the grid to 20 values per unknown. Estimate the memory saved and identify a posterior feature that the coarser grid might miss.
?In the capstone, suppose the second measured variance rises by 0.0024 while the first stays fixed. What happens to the inferred diffusivity and location?
The variance difference becomes 0.0264, giving $K=0.0264/1.2=0.022$. Now $x_0=1-0.024/0.044\approx0.455$. A small width error has moved the source about 0.055 units even with perfect centres.
?You need a 95% interval for rate and have only five unknowns. Is profiling out the rate sufficient? Design a check.
Profiling retains only the best rate at each position and weather setting. Keep rate as a grid dimension, or integrate its conditional distribution, to recover its marginal probabilities. Sum over the other four unknowns, find the 2.5th and 97.5th percentiles and test coverage on independent simulated releases. Repeat under perturbed weather.
`;

