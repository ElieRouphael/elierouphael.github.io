chapters[5]=String.raw`
# From noisy observations to an objective
The unknown source is $\theta=(x_0,y_0,q)$. For a position $\mathbf s=(x_0,y_0)$ let $\mathbf g(\mathbf s)$ contain the readings predicted for a unit release. Linearity gives $F(\theta)=q\mathbf g(\mathbf s)$. Position changes the pattern, whereas rate multiplies its amplitude.
Suppose the $m$ errors are independent normal variables with common known standard deviation $\sigma_n$. A single observed value has density
> p(d_i\mid\theta)=\frac{1}{\sqrt{2\pi}\sigma_n}\exp\!\left[-\frac{(d_i-F_i)^2}{2\sigma_n^2}\right].
Multiply the densities to describe all sensors together. A logarithm turns the product into a sum. Change the sign to convert maximisation into minimisation and drop terms independent of the source.
> -\log p(\mathbf d\mid\theta)=\text{constant}+\Phi(\theta)
> \Phi(\theta)=\frac{\|\mathbf d-F(\theta)\|_2^2}{2\sigma_n^2}
The squared Euclidean norm is the sum of the squared entries. If errors have different known scales, divide each squared residual by its own variance. With correlated noise the corresponding quadratic form uses the inverse covariance matrix.
# Solve for the rate before searching for position
Hold the position fixed. The dot product $\mathbf a^\top\mathbf b$ means $\sum_i a_i b_i$. Expand the squared residual as a quadratic in one scalar.
> R(q)=(\mathbf d-q\mathbf g)^\top(\mathbf d-q\mathbf g)
> R(q)=\mathbf d^\top\mathbf d-2q\mathbf g^\top\mathbf d+q^2\mathbf g^\top\mathbf g
Differentiate with respect to $q$. The term containing only data disappears.
> R'(q)=-2\mathbf g^\top\mathbf d+2q\mathbf g^\top\mathbf g
> R''(q)=2\|\mathbf g\|^2
If at least one sensor responds, the second derivative is positive. The stationary point is the unique unconstrained minimum.
> q_*=\frac{\mathbf g^\top\mathbf d}{\mathbf g^\top\mathbf g}
The permissible interval is $[0.5,2]$. If $q_*$ lies outside it, the convex parabola reaches its smallest feasible value at the nearer endpoint. Clamp the rate before evaluating the residual. When $\mathbf g$ vanishes, no rate can change the prediction, so division is undefined.
# Interpret the projection
At an interior optimum, $\mathbf g^\top(\mathbf d-q_*\mathbf g)=0$. Geometrically all possible predictions at this location lie on a line in measurement space. Minimising distance drops a perpendicular from the data to that line.
For $\mathbf d=(1,3)$ and $\mathbf g=(1,2)$ the numerator is 7 and denominator 5. The fitted vector is $(1.4,2.8)$. Check perpendicularity directly with $1(-0.4)+2(0.2)=0$.
Insert the optimum into the expanded quadratic to obtain the profiled residual for an unconstrained rate.
> R(q_*)=\|\mathbf d\|^2-\frac{(\mathbf g^\top\mathbf d)^2}{\|\mathbf g\|^2}
Suppose moving the source simply multiplies $\mathbf g$ by 1.4. The numerator and denominator of the fraction both scale by $1.4^2$. The new fitted rate falls from 1.4 to 1, but the residual stays the same. The data cannot distinguish these two releases.
# Quantify which direction is uncertain
Near a chosen source $\theta_0$, small parameter changes $\delta$ change predictions approximately linearly. The Jacobian $J$ is the rectangular matrix of partial derivatives. Each column describes how all sensors respond to one parameter.
> J_{ij}=\frac{\partial F_i}{\partial\theta_j}
> F(\theta_0+\delta)\approx F(\theta_0)+J\delta
At the true source the residual is the noise $\boldsymbol\varepsilon$. The local least-squares problem is to minimise $\|\boldsymbol\varepsilon-J\delta\|^2$. Differentiating with respect to each entry of $\delta$ gives the normal equations.
> J^\top J\,\hat\delta=J^\top\boldsymbol\varepsilon
When the columns are independent, put $B=(J^\top J)^{-1}J^\top$. Then $\hat\delta=B\boldsymbol\varepsilon$. Covariance transforms by multiplying on the left by $B$ and on the right by its transpose.
> \operatorname{Cov}(\hat\delta)=B(\sigma_n^2 I)B^\top
> =\sigma_n^2(J^\top J)^{-1}
An eigenvector $\mathbf v$ with eigenvalue $\lambda$ satisfies $J^\top J\mathbf v=\lambda\mathbf v$. For a unit vector this means $\|J\mathbf v\|^2=\lambda$. A small eigenvalue means a large parameter displacement causes only a tiny change in readings. The corresponding variance is $\sigma_n^2/\lambda$.
# Connect instability to the plume
At a single cross-section the Gaussian shape depends on travel distance through its variance. Increasing distance widens the profile and lowers the peak. Increasing rate can compensate for some of the peak change. A sideways shift, by contrast, raises readings on one flank and lowers them on the other. Rate alone cannot imitate that pattern.
This explains the long, shallow valley along the wind in a position search. Exact nonuniqueness corresponds to indistinguishable predictions. Instability occurs when the predictions differ by less than typical noise. With more readings than parameters, random errors also make an exact fit unlikely.
~The covariance formula is local. It can fail near a hard bound, at a rank deficiency, or when the valley bends. Assess the full set of plausible sources before interpreting a narrow error bar.
# Design a credible synthetic test
Generate clean data on the refined $401\times201$ grid, add independent noise and keep the true source hidden. Use the $201\times101$ model for inversion. Using exactly the same numerical approximation on both sides can hide shared numerical errors, a pitfall called the inverse crime.
Separate grids still share the same governing physics. Chapter 15 changes the physics as a stronger test. The uniform box restricts possible locations and rates. A tighter box can reduce variance but can also exclude the truth entirely.
!In the two-sensor plot set the readings to 1 and 2, then to 2 and 4. Both have zero minimum error. Raise only the second reading to 5. Explain why the optimum now sits on the rate bound.
?At $\mathbf d=(2,5)$ and $\mathbf g=(1,2)$, compute both rate estimates and the constrained squared residual.
The unconstrained rate is $(2+10)/5=2.4$. Clipping gives 2, with prediction $(2,4)$ and residual $(0,1)$. The squared residual is 1. Its dot product with $\mathbf g$ is 2. At a constrained boundary we need not have perpendicularity.
?Two eigenvalues of $J^\top J$ are 100 and 4. If $\sigma_n=0.2$, what are the corresponding standard deviations?
Divide the noise standard deviation by the square root of each eigenvalue. The results are $0.02$ and $0.10$. Five times more uncertainty persists in the second direction even though both use the same observations.
`;

chapters[6]=String.raw`
# Reverse the conditioning
A likelihood asks how compatible a particular observation is with a specified source. A posterior asks how plausible each source is after the observation. To exchange the roles of the known and unknown quantities, write the joint density of parameters and data in two orders.
> p(\theta,\mathbf d)=p(\mathbf d\mid\theta)p(\theta)
> p(\theta,\mathbf d)=p(\theta\mid\mathbf d)p(\mathbf d)
Equate the two expressions and divide by the marginal density of the data. This denominator adds the contributions of all possible sources, weighted by their prior density.
> p(\theta\mid\mathbf d)=\frac{p(\mathbf d\mid\theta)p(\theta)}{\int p(\mathbf d\mid t)p(t)\,dt}
The prior $p(\theta)$ is uniform inside the rectangular search box and zero outside it. With the Gaussian noise model, the likelihood is proportional to $e^{-\Phi}$, where $\Phi$ is half the sum of squared residuals measured in noise units. Thus every point inside the box is weighted by $e^{-\Phi}$ and every point outside receives zero weight.
# Normalise probabilities without underflow
Take two possible sources with equal prior probabilities. Their misfits are 1 and 3. The common denominator cancels in a ratio.
> \frac{p(A\mid\mathbf d)}{p(B\mid\mathbf d)}=\frac{e^{-1}}{e^{-3}}=e^2
The two probabilities must sum to one. Hence $p(A\mid\mathbf d)=1/(1+e^{-2})\approx0.881$. A prior favouring B by a factor of three would change the posterior odds to $e^2/3$.
For hundreds of grid cells, very small exponentials can round to zero. Subtract the smallest misfit before exponentiating. This multiplies all unnormalised probabilities by the same number, so it leaves the final result unchanged.
> w_j=\exp[-(\Phi_j-\Phi_{\min})]
> P_j=\frac{w_j}{\sum_k w_k}
This simple rule assumes equal cell volumes and equal prior density. For a nonuniform grid, multiply each weight by its cell volume. A density at a single point is not itself a probability.
# Derive a posterior you can check by hand
Suppose position is known and the only unknown is $q$. Two sensors have unit responses 1 and 2, measurements 1 and 3, and noise standard deviation 0.2. Complete the square.
> (1-q)^2+(3-2q)^2=5q^2-14q+10
> =5(q-1.4)^2+0.2
The final term does not depend on $q$ and cancels in normalisation. Compare the remaining exponential with a Gaussian density of variance $s_q^2$.
> p(q\mid\mathbf d)\propto\exp\!\left[-\frac{(q-1.4)^2}{2(0.2^2/5)}\right]
The box truncates this Gaussian at 0.5 and 2. Its untruncated standard deviation is $0.2/\sqrt5\approx0.0894$. The limits are many standard deviations away, so a central 95% interval is approximately $1.4\pm1.96(0.0894)$, or $[1.225,1.575]$. If the peak sat at 2, the missing half of the Gaussian would matter enormously.
# Approximate a general peak
The maximum a posteriori estimate, abbreviated MAP, maximises posterior density. For our uniform prior this minimises $\Phi$ inside the box. The posterior mean instead averages parameters over the entire distribution. A skewed distribution can put the two far apart.
At a smooth interior MAP $\hat\theta$, the first derivative of the negative log posterior $L$ vanishes. Taylor expansion gives a local quadratic with Hessian $H$, the matrix of second derivatives.
> L(\hat\theta+\delta)\approx L(\hat\theta)+\tfrac12\delta^\top H\delta
Exponentiating its negative yields the shape of a multivariate normal distribution. Comparing the quadratic with a Gaussian exponent identifies its covariance.
> \theta\mid\mathbf d\ \approx\ \mathcal N(\hat\theta,H^{-1})
For example, consider the two-dimensional local loss $L=2x^2+xy+y^2$. The gradient is $(4x+y,x+2y)$, so the peak of $e^{-L}$ is at the origin. Differentiating once more and inverting gives
> H=\begin{pmatrix}4&1\\1&2\end{pmatrix},\qquad H^{-1}=\frac17\begin{pmatrix}2&-1\\-1&4\end{pmatrix}.
The second coordinate has twice the variance of the first. The negative covariance means that positive shifts in one coordinate tend to accompany negative shifts in the other.
This Laplace approximation needs positive curvature in all directions. It can miss a second peak or put mass outside the box. At a constrained boundary the gradient need not vanish, so the very first simplification may fail.
# Sample a posterior with Metropolis
Start at a feasible source. Propose a small random displacement from a symmetric distribution. Reject points outside the prior box. For an interior proposal $\theta'$ draw $u$ uniformly from zero to one and accept when
> \log u<\min\{0,\Phi(\theta)-\Phi(\theta')\}.
Improving proposals always pass. A proposal increasing the misfit by two passes with probability $e^{-2}\approx0.135$. On rejection store the previous state again. Omitting repeats changes the distribution.
To see why it works, write $\pi$ for the target density and $Q$ for the symmetric proposal density. In equilibrium the probability flow between two different states is
> \pi(a)Q(a,b)\min(1,\pi(b)/\pi(a))
> =Q(a,b)\min(\pi(a),\pi(b)).
Swapping the states gives exactly the same flow. This detailed balance keeps the target distribution stationary. Reaching it in practice still requires exploration. Run chains from dispersed starts, discard warm-up, compare their traces and check the effective sample size. Many tiny accepted moves can give strongly correlated samples.
# Interpret intervals and check calibration
Sort the retained values of one coordinate. The 2.5th and 97.5th percentiles delimit a central 95% credible interval for that coordinate. The other coordinates have been integrated out by taking all the sampled states. Three separate 95% intervals do not automatically form a joint 95% region.
For calibration, generate many scenarios under the stated prior and noise model. Count the fraction for which the reported interval contains the true value. For independent cases the standard error of a proportion near $p$ is $\sqrt{p(1-p)/N}$. With 50 cases and $p=0.95$ this is about 0.031. Always compare widths alongside coverage.
!Set both misfits equal. Next add two to just one misfit. Finally raise both by the same amount. Identify which changes affect posterior odds and which leave them unchanged.
?Three equally weighted prior cells have misfits 1000, 1000 and 1002. Find the posterior probabilities without evaluating $e^{-1000}$.
Subtract 1000. The weights are $1,1,e^{-2}$. Divide by $2+e^{-2}$ to obtain approximately $0.4683,0.4683,0.0634$. The last cell is possible despite having a worse fit.
?A chain at misfit 5 proposes a feasible state with misfit 6.2. Would draws of 0.25 and 0.40 accept it?
The acceptance probability is $e^{-1.2}\approx0.301$. The first draw accepts, the second rejects. In the latter case the old state is recorded for another iteration.
`;

chapters[7]=String.raw`
# Choose a baseline and a reference
A baseline measures what a simple method can do. With no readings, the centre of the prior box $(0.5,0.45,1.25)$ is a sensible starting answer under squared error. A fitted Gaussian plume adds physics at very little cost. A reference is the best calculation we can afford under the assumed model. Here it uses the finite-difference solver and a dense grid of candidate sources.
These roles matter. Agreement with a reference tells us about computational accuracy. Agreement with the actual hidden source also depends on noise, model error and whether the sensors contain enough information.
# Derive a local least-squares step
Begin with a guess $\theta$. Let $\mathbf r=\mathbf d-F(\theta)$ and let $J$ contain the derivatives of the predicted readings with respect to the three parameters. Over a small displacement $\delta$, the new residual is approximately $\mathbf r-J\delta$.
Let $D=\mathbf r^\top\mathbf r$, $b=J^\top\mathbf r$ and $H=J^\top J$. Multiplication gives two identical cross terms because $\mathbf r^\top J\delta$ is a scalar equal to its transpose.
> \|\mathbf r-J\delta\|^2=D-2\delta^\top b+\delta^\top H\delta
The derivative of the last term is $(H+H^\top)\delta=2H\delta$ since $H$ is symmetric. Divide the squared norm by two to cancel these factors.
Differentiate with respect to the displacement and equate the result to zero.
> -J^\top\mathbf r+J^\top J\delta=0
> J^\top J\delta=J^\top\mathbf r
This is the Gauss–Newton step. Solve the linear least-squares problem using a stable factorisation such as QR. Explicitly forming the inverse can magnify numerical errors. Try a step inside the box and evaluate the actual nonlinear misfit. Shorten it if the local approximation predicted an improvement that did not occur.
# Differentiate a plume prediction
Let $v=\sigma^2+2K\xi/U$ and $c=q\exp(-\eta^2/(2v))/(U\sqrt{2\pi v})$. For positive $q$ and downwind sensors, differentiate the logarithm and then multiply by $c$.
> c_q=c/q,\qquad c_\eta=-\eta c/v
> c_\xi=\frac{Kc}{U}\left(\frac{\eta^2}{v^2}-\frac1v\right)
Moving the source changes both rotated distances. Apply the chain rule to the coordinate rotation in Chapter 3.
> c_{x_0}=-c_\xi\cos\alpha+c_\eta\sin\alpha
> c_{y_0}=-c_\xi\sin\alpha-c_\eta\cos\alpha
Each sensor supplies one row $(c_{x_0},c_{y_0},c_q)$. A sensor exactly on the axis has zero first derivative with respect to crosswind displacement. A flank sensor can therefore be more useful for locating the release despite its lower reading.
# Build a source–receptor table
Index candidate positions by $j$ and sensors by $i$. For a unit source at position $j$, let $\mathbf f_j$ be the discretised injection and $A$ the fixed transport matrix. A sampling vector $\mathbf h_i$ contains the interpolation weights for one sensor.
> A\mathbf c_j=\mathbf f_j,\qquad T_{ij}=\mathbf h_i^\top\mathbf c_j
One forward solve fills one column of $T$. After storing all columns, the predicted readings at position $j$ and rate $q$ are simply $qT_{:j}$. The table has eight rows and 9,801 columns, so it contains only 78,408 readings. Storing every full field would be much larger.
# Exchange columns for rows
What if we compute every position for one sensor at a time? Define $\mathbf z_i$ by solving $A^\top\mathbf z_i=\mathbf h_i$. Transpose the equation to obtain $\mathbf z_i^\top A=\mathbf h_i^\top$. Substitute this identity into the sampling rule.
> T_{ij}=\mathbf z_i^\top A\mathbf c_j
> T_{ij}=\mathbf z_i^\top\mathbf f_j
Each adjoint field $\mathbf z_i$ tells how strongly the sensor responds to injection throughout the grid. The transport matrix need not be symmetric. Transposing it is essential because wind distinguishes upstream from downstream.
Check a two-node example. Let $A=\left(\begin{smallmatrix}2&0\\-1&1\end{smallmatrix}\right)$, $\mathbf f=(2,0)^\top$ and $\mathbf h=(0,1)^\top$. Forward substitution gives $2c_1=2$ and $-c_1+c_2=0$, so the reading is one. Backwards, $z_2=1$ and $2z_1-z_2=0$, hence $\mathbf z=(0.5,1)^\top$. Its dot product with $\mathbf f$ is again one.
# Integrate the posterior on a grid
For every position use 301 equally spaced rates. That gives $9801\times301=2{,}950{,}101$ hypotheses. Precompute $a_j=T_{:j}^\top T_{:j}$, $b_j=T_{:j}^\top\mathbf d$ and $D=\mathbf d^\top\mathbf d$ to score each rate using three scalar terms.
> \Phi_{jk}=\frac{D-2q_kb_j+q_k^2a_j}{2\sigma_n^2}
Normalise the weights $e^{-\Phi_{jk}}$ over the whole grid, using the common minimum shift from Chapter 6. The largest cell gives the grid MAP. Summing a row over rates gives the mass at that position. Summing columns over positions gives the rate distribution.
> P_j=\sum_k P_{jk},\qquad \bar q=\sum_{j,k}q_kP_{jk}
Profiling takes the best rate at each position. Marginalisation rewards the entire range of plausible rates. A position with a slightly worse peak can win after integration.
~Exact here means the response of the chosen discrete solver evaluated at tabulated positions. Check grid refinement and local optimisation separately before treating a grid maximum as a continuous optimum.
!Set the number of positions below the number of sensors. The forward calculation now needs fewer solves. Explain why adding more candidate rates changes the posterior workload but neither solve count.
?Two position rows have unnormalised weights $(9,0,0)$ and $(4,4,4)$. Where is the MAP and which position has greater posterior probability?
The first row contains the largest individual cell, 9. Summing gives 9 and 12, so the second row has probability $12/21\approx0.571$. The most probable single pair and the most probable position differ.
?How many new adjoint solves are required for a ninth sensor and ten new source positions?
One solve for the new sensor if the operator is unchanged and old adjoint fields were retained. Evaluate extra dot products for the ten positions. Changing the wind would change $A$ and invalidate all nine fields.
`;

