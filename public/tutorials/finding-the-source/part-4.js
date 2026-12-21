chapters[10]=String.raw`
# Make the unknown field a function you can train
A physics-informed neural network (PINN) represents concentration by a differentiable function $c_w(x,y)$ with weights $w$. In a forward problem the source $\theta$ is known. In an inverse problem both the source and the field must be inferred. Either way, a physical solution should satisfy transport throughout the interior and the boundary conditions along the edges.
Define $\mathcal L=\mathbf u\cdot\nabla-K\Delta$. Move the forcing to the left. At an interior point the residual is
> r=\mathcal L c_w-qG_\sigma(\mathbf x-\mathbf x_0).
A collocation point is a location where we evaluate this residual. We need coordinates and the equation there, even when no concentration was measured. A sensor instead provides a noisy target for concentration itself.
# Differentiate with respect to the correct variable
Take a single smooth neuron $c_w=a\tanh(bx+dy+e)$. Write $h=\tanh(bx+dy+e)$. Hold the weights constant and differentiate in space.
> c_x=ab(1-h^2),\qquad c_y=ad(1-h^2)
> c_{xx}=-2ab^2h(1-h^2)
> c_{yy}=-2ad^2h(1-h^2)
Substitution gives the complete transport operator for this neuron.
> D=u_xb+u_yd,\qquad B=b^2+d^2
> \mathcal L c_w=a(1-h^2)(D+2KhB)
Automatic differentiation repeats this chain rule through a larger network. During training we then differentiate the squared residual with respect to the weights. These are two different operations. A piecewise linear activation such as ReLU has zero classical second derivative away from its corners, which makes this pointwise diffusion calculation problematic.
# Put the penalties on comparable scales
Concentration, normal slope and residual have different units. Take a typical positive concentration $C$, domain height $L_y$ and residual scale $R=UC/L_y$. Let angle brackets mean the average over the specified set of points. Build three dimensionless penalties.
> J_r=\left\langle(r/R)^2\right\rangle_{\rm interior}
> J_{\rm in}=\left\langle(c_w/C)^2\right\rangle_{\rm inflow}
> J_{\rm out}=\left\langle(L_y\partial_n c_w/C)^2\right\rangle_{\rm outflow}
Combine them as $J_{\rm phys}=\lambda_rJ_r+\lambda_b(J_{\rm in}+J_{\rm out})$. The weights decide how much training effort goes to each violation. For inversion, also compare predictions with the $m$ sensor values.
> J_d=\frac1m\sum_i\left(\frac{c_w(\mathbf x_i)-d_i}{\sigma_n}\right)^2
Minimise a weighted sum of physics and data penalties. These are soft constraints. A small average on the training points alone cannot certify the field between those points.
# Trace the source-position gradient
In the plain formulation, $c_w$ takes spatial coordinates as input. For fixed $w$, the sensor prediction does not depend explicitly on $x_0$. Consequently $\partial_{x_0}J_d=0$. The source can move only through the physics term and its interaction with the learned field.
Differentiate the Gaussian forcing. For $G_\sigma\propto\exp[-((x-x_0)^2+(y-y_0)^2)/(2\sigma^2)]$ the derivative with respect to the centre has a positive factor $x-x_0$.
> \partial_{x_0}r=-q\frac{x-x_0}{\sigma^2}G_\sigma
> \partial_{x_0}J_r=\frac{2}{R^2}\left\langle r\,\partial_{x_0}r\right\rangle
The derivative vanishes at the exact centre and decays rapidly far away. Along a horizontal cut its magnitude is proportional to $t e^{-t^2/2}$ with $t=|x-x_0|/\sigma$. Differentiating gives $(1-t^2)e^{-t^2/2}$, so the strongest direct signal occurs one width from the centre.
The explorer shows the forcing amplitude itself. Its value five widths away is only $e^{-12.5}$ of the peak. With $\sigma=0.03$, a one-width disk covers $\pi(0.03)^2/2\approx0.14\%$ of this domain. Uniformly sampling 1,000 points gives about 1.4 points there on average.
# Diagnose a plausible but wrong fit
A network that has already formed a peak near its starting source is penalised if the source moves away from that peak. It may instead bend the field near eight sensors. Changing the loss weights changes this compromise without giving the data loss a direct source derivative.
In one validation case the true source was $(0.233,0.392,1.71)$. The table distinguishes distance from the true release, sensor residual in noise units, and field error relative to a numerical solve for the reported release.
%Method|Position error|Sensor RMS|Field error
%Plain PINN|0.284|2.59|40%
%Hybrid PINN|0.137|1.09|0.11%
The hybrid field is accurate for its fitted source, yet that position still differs from truth by 0.137. Measurement uncertainty and field accuracy must be assessed separately. These runs concern one narrow-source formulation and a small sample of cases.
# Put the singular physics in the model
Let $c_{\rm free}(\mathbf x;\theta)$ be the whole-plane response to the same finite release. Chapter 2 obtained it by averaging point-source solutions. It already satisfies $\mathcal Lc_{\rm free}=qG_\sigma$ in the interior. Add a network correction $v_w$.
> c=c_{\rm free}+v_w
> \mathcal Lc-qG_\sigma=\mathcal Lv_w
The correction solves a homogeneous interior equation. At inflow it must cancel the free-space value, and at outflow it must cancel its normal derivative. It no longer needs to fit the narrow moving injection.
At a sensor, holding the correction fixed gives $\partial_\theta c=\partial_\theta c_{\rm free}$. This direct path carries information about the source from every sensor. A split update fits $\theta$ against sensor data with $w$ frozen, then trains $w$ on the physics and boundaries with $\theta$ frozen. This prevents a flexible correction from spending its capacity fitting the sensor noise.
~A trained inverse PINN produces a scenario-specific point estimate. To claim calibrated uncertainty you need a separate statistical treatment and repeated checks. The cost of fitting again for each release also belongs in any comparison.
!Set the distance to one, three and five widths. Multiply each displayed fraction by the distance to compare the relative shape of the position derivative with the forcing itself.
?A collocation point is exactly at the source. Which derivative is stronger there, the residual derivative with respect to rate or with respect to location?
At the centre, both position derivatives contain a zero displacement. In contrast $\partial_q r=-G_\sigma(0)=-1/(2\pi\sigma^2)$. The centre is useful for rate, while nearby off-centre points are needed for direct location sensitivity.
?Suppose the analytic part solves $\mathcal Lc_{\rm free}=qG_\sigma+e$. What equation must the correction satisfy?
Substitution gives $r=e+\mathcal Lv_w$. Vanishing residual requires $\mathcal Lv_w=-e$. The homogeneous simplification depends on using a particular solution for the same forcing and coefficients.
`;

chapters[11]=String.raw`
# Decide what the network should learn
A forward PINN typically learns one field for one release. Suppose instead we need readings for many thousands of hypothetical releases during inversion. We would like to pay for training once and evaluate new releases cheaply.
A function takes an input and returns a value. An operator can take an entire function as input and return another function. For fixed wind, diffusivity and boundaries, the solution operator $\mathcal G$ maps the injection field $S$ to the concentration field $c$.
> \mathcal L c=S,\qquad c=\mathcal G[S]
The value at a query point $\mathbf x$ is $\mathcal G[S](\mathbf x)$. In a general DeepONet one network can receive samples of the input function. Here the source shape is fixed and its position $\mathbf s$ specifies the entire unit injection. The model learns this two-parameter family of solutions. It has no evidence about arbitrary new source shapes.
# Separate the two inputs
Assume unit responses can be described by a collection of spatial patterns $t_1,\ldots,t_p$. Each release chooses a different mixture of these same patterns. This gives
> G(\mathbf x;\mathbf s)\approx\sum_{k=1}^p b_k(\mathbf s)t_k(\mathbf x).
The branch network computes the coefficients $\mathbf b$ from the source coordinates. The trunk network computes pattern values $\mathbf t$ at a query coordinate. Both outputs have length $p$, so their dot product is a scalar prediction.
For two modes, take $\mathbf b=(2,-1)$ and $\mathbf t=(0.6,0.2)$. The response is $2(0.6)-1(0.2)=1$. At a new sensor where $\mathbf t=(0.3,0.4)$ the same branch gives 0.2. Changing the rate to 1.5 gives readings 1.5 and 0.3. The physical linearity in rate is exact because we multiply outside the unit-response model.
# Derive the batch computation
Put the branch outputs for $B$ releases into rows of a matrix $B_s$ and the trunk outputs for $M$ query points into rows of $T$. The entry of their product in row $j$ and column $i$ is exactly the required dot product.
> (B_sT^\top)_{ji}=\sum_k (B_s)_{jk}T_{ik}
Thus $B$ branch evaluations and $M$ trunk evaluations supply $BM$ predictions. With 64 releases and 2,056 query points the output contains 131,584 values. At inference with eight fixed sensors, cache an $8\times128$ trunk matrix. Only the branch changes while searching for the release.
For a single pair with squared-error loss $L=(\mathbf b^\top\mathbf t-y)^2/2$, put $e=\mathbf b^\top\mathbf t-y$. Differentiation gives
> \nabla_{\mathbf b}L=e\mathbf t,\qquad \nabla_{\mathbf t}L=e\mathbf b.
Each network receives its learning signal through the other. The basis is not unique. Scaling one branch coefficient by two and halving its matching trunk output leaves the prediction unchanged.
# Ask whether a short basis can work
Form a matrix $X$ whose columns are numerical fields. If our proposed basis works, $X$ should be approximated well by a matrix of rank at most $p$. Compute a singular value decomposition $X=U\Sigma V^\top$. The columns of $U$ are orthonormal spatial patterns. The diagonal entries $\sigma_k$ of $\Sigma$ measure how strongly those patterns contribute.
Projecting onto the first $p$ patterns retains the largest possible sum of squared amplitudes among orthonormal bases of that size for the training matrix. The squared Frobenius norm is the sum of all squared entries.
> X_p=U_pU_p^\top X
> \frac{\|X-X_p\|_F^2}{\|X\|_F^2}=\frac{\sum_{k>p}\sigma_k^2}{\sum_k\sigma_k^2}
To see why the leading modes win, consider projecting onto just one unit vector $\mathbf u$. The captured energy is $\|\mathbf u^\top X\|^2$. Write $\mathbf u$ in the left singular basis with coefficients $a_k$. Orthogonality gives
> \|\mathbf u^\top X\|^2=\sum_k a_k^2\sigma_k^2\le\sigma_1^2,
because $\sum_k a_k^2=1$. Equality holds for the first singular vector. In the space perpendicular to that vector the next largest available energy is $\sigma_2^2$. More generally a rank-$p$ orthogonal projector gives each singular direction a weight between zero and one, with total weight $p$. Allocating that weight to the largest $p$ squared singular values maximises the captured energy.
Retaining 99% of squared energy leaves 10% relative norm error. A translating sharp peak needs many modes because peaks centred far apart have little overlap. Two varying coordinates do not imply two spatial patterns suffice.
%Modes|16|32|64|128|256
%Median test projection error|15%|8.5%|3.5%|0.91%|0.10%
Projection uses the true field to calculate the best coefficients in that basis. A deployed model must predict coefficients from the source alone. The table measures a capacity benchmark, not a trained network’s error.
# Reconstruct the course architecture
The training set contains 3,000 unit sources solved on a $201\times101$ grid. An additional 200 source positions are held out for error estimation. Source and query coordinates are rescaled to approximately $[-1,1]$. The trunk also receives 64 sine and 64 cosine features, for 130 inputs total.
Each network has three hidden layers of width 128 and a 128-component linear output. The smooth activation is $\operatorname{SiLU}(z)=z/(1+e^{-z})$. With $d$ inputs the parameter count per network is
> (d+1)128+3(128+1)128.
For the branch this gives 49,920 and for the trunk 66,304. A scalar bias $b_0$ makes 116,225 parameters. The implementation restores the training field scale $\varsigma$ and multiplies the entire unit response by rate.
> \hat c=q\varsigma\left(\mathbf b^\top\mathbf t+b_0\right)
# Match the loss to the intended use
A uniformly selected point is unlikely to coincide with any sensor. Add all eight sensors to every training batch and give their error a separate term. Define $e=(G_w-G)/\varsigma$ for each source and query.
> J=\operatorname{mean}_{\rm field}e^2+10\operatorname{mean}_{\rm sensors}e^2
The two means are calculated separately. Otherwise thousands of field points would dilute the sensor signal. After 12,000 Adam steps the median held-out relative error was 0.21% at sensors but 8.9% across fields. The peak near the source remains difficult. A low sensor error can justify inversion at these sites while leaving a map inaccurate elsewhere.
!Move one branch coefficient at a time. Find two different coefficient pairs producing the same total at the fixed trunk values. Then predict whether they will still agree at a second sensor.
?For trunk rows $(0.6,0.2)$ and $(0.3,0.4)$, can $(2,-1)$ and $(1,2)$ be distinguished?
At the first row both dot products equal one. At the second they give 0.2 and 1.1. The two rows point in distinct directions, so the second observation breaks the ambiguity.
?A discarded singular-value tail holds 4% of training energy. Does that imply 4% relative error at every sensor?
The global relative Frobenius error is $\sqrt{0.04}=0.2$, or 20%. A particular sensor may see more or less. Neither a per-sensor bound nor a held-out guarantee follows.
`;

chapters[12]=String.raw`
# Decide which output you actually need
A surrogate replaces repeated expensive evaluations. Before choosing one, specify the inputs, the outputs and where accuracy matters. A vector of eight readings for fixed stations, a field at 20,301 nodes and a value at an arbitrary new point are three different tasks.
We will approximate unit responses $\mathbf c(\mathbf s)$ for source positions $\mathbf s$. The rate remains a multiplier. Separate three questions. Can a short basis describe the fields? Can we predict its coefficients cheaply? If only sensors matter, can we skip field reconstruction altogether?
# Derive the projection onto a basis
Let $U_p$ contain $p$ orthonormal columns obtained from the singular value decomposition of training fields. Orthonormality gives $U_p^\top U_p=I$. Proper orthogonal decomposition (POD) uses the leading columns as spatial modes.
For a known field minimise the squared reconstruction error over coefficients $\mathbf a$.
> E(\mathbf a)=\|\mathbf c-U_p\mathbf a\|^2
> \nabla_{\mathbf a} E=-2U_p^\top\mathbf c+2U_p^\top U_p\mathbf a
Set the gradient to zero. The best coefficients are $\mathbf a_*=U_p^\top\mathbf c$. The projection $U_pU_p^\top\mathbf c$ removes the component perpendicular to the retained modes.
For any predicted coefficients $\hat{\mathbf a}$, the projection error is perpendicular to the coefficient error mapped back into the basis. By Pythagoras,
> \mathbf e_\perp=\mathbf c-U_p\mathbf a_*
> \mathbf e_\parallel=U_p(\mathbf a_*-\hat{\mathbf a})
> \|\mathbf e_\perp+\mathbf e_\parallel\|^2=\|\mathbf e_\perp\|^2+\|\mathbf a_*-\hat{\mathbf a}\|^2
In the last line the cross term vanishes because $U_p^\top\mathbf e_\perp=0$. Orthonormal columns preserve the length of the coefficient difference.
This decomposes the total error into a basis limitation and a prediction limitation. If projection already fails, improving a coefficient regressor cannot fix the missing patterns.
# Obtain coefficients without a full solve
The first option is non-intrusive. Compute exact projection coefficients for all training snapshots. For a new source, interpolate the coefficient vectors at nearby positions. In a triangle containing the new position, choose weights summing to one that reconstruct the position from the three vertices. Apply the same weights to the three coefficient vectors.
For example, the midpoint between two sources with coefficients $(2,0)$ and $(0,4)$ has a linear interpolant $(1,2)$. This assumes local smoothness. Outside the sampled region the calculation becomes extrapolation and can be unreliable.
The second option requires access to the discrete equation $A\mathbf c=\mathbf f$. Substitute $U_p\mathbf a$ and demand that the residual be orthogonal to every retained mode. This is Galerkin projection.
> U_p^\top(AU_p\mathbf a-\mathbf f)=0
> (U_p^\top AU_p)\mathbf a=U_p^\top\mathbf f
The reduced matrix is $p\times p$. For a fixed operator it can be assembled and factorised once. Evaluation of the projected forcing still costs work. If $H$ samples sensors, store $HU_p$ to predict the readings without reconstructing the field. For an asymmetric transport operator the reduced solution need not be the best Euclidean projection.
# Predict readings with a Gaussian process
For one station, treat the unit response $g(\mathbf s)$ as an unknown function. A Gaussian process specifies a joint Gaussian distribution for the values at any finite set of positions. After subtracting a mean, the kernel $k(\mathbf s,\mathbf s')$ states how strongly the two outputs vary together.
Begin with a single centred observation $y$ and a desired value $g_*$. Let their variances be $v_y,v_*$ and covariance $c$. Seek a predictor $ay$ minimising expected squared error.
> E[(g_*-ay)^2]=v_*-2ac+a^2v_y
> a=c/v_y,\qquad v_{\rm residual}=v_*-c^2/v_y
The residual has zero covariance with $y$. For jointly Gaussian variables this also implies independence, giving the conditional mean and variance. For many observations, form the kernel matrix $K$ and vector $\mathbf k_*$ of covariances with the query. Add a small diagonal term for observation noise or numerical stability, $C=K+\tau^2I$.
> \mu_*=\mathbf k_*^\top C^{-1}\mathbf y
> s_*^2=k(\mathbf s_*,\mathbf s_*)-\mathbf k_*^\top C^{-1}\mathbf k_*
Solve linear systems with $C$ in practice. A common Matérn kernel uses a distance $r$ scaled by length scales $\ell_j$ in each input direction.
> r^2=\sum_j\frac{(s_j-s'_j)^2}{\ell_j^2}
> k=\sigma_f^2(1+\sqrt5r+5r^2/3)e^{-\sqrt5r}
Nearby locations have high covariance. Far from training points the prediction approaches the prior mean and the variance returns toward its prior value. This uncertainty concerns the learned response. Source uncertainty given noisy data is a separate calculation.
# Compare alternatives on the same held-out cases
A direct multilayer perceptron maps two coordinates to eight readings. It avoids the trunk and the need to predict thousands of unobserved values. Moving sensors later would change its output specification.
%Model with 3,000 solves|Sensor error|Field error
%DeepONet|0.21%|8.9%
%Direct network|0.10%|Unavailable
%Gaussian process|0.042%|Unavailable
%POD interpolation|0.082%|0.91%
%POD Galerkin|0.67%|1.33%
These are median relative errors. The interpolated POD model is close to the projection limit, while the Gaussian process is strongest here at the fixed sensors. The latter already approached its training-data accuracy with 300 solves. The ranking can change with input dimension, sharpness and data volume.
# When the input is a whole field
A Fourier neural operator represents intermediate features on a grid. In a layer, transform features into spatial frequencies, multiply retained modes by learned matrices, transform back, add a local linear map and apply a nonlinearity.
> v_{\ell+1}=\rho\left(Wv_\ell+\mathcal F^{-1}(R_\ell\mathcal Fv_\ell)\right)
The frequency term couples distant positions, while the local term keeps pointwise information. Grid structure, boundary treatment and truncation of high frequencies matter. This is a candidate for spatially varying inputs, beyond the fixed two-coordinate study.
!Retain two modes in the four-mode exercise. Convert the 89% energy fraction to relative norm error. Then add a third mode and repeat. Watch how squared energy can hide a substantial error in amplitude.
?A projection error is 0.1 and the coefficient error has norm 0.2. What is the reconstruction error?
Orthogonality gives a squared error of $0.1^2+0.2^2=0.05$, so the norm is about 0.224. The errors combine in quadrature.
?One centred observation has value 3 and variance 4. A new point has variance 1 and covariance 1 with it. What is the conditional prediction?
The mean is $(1/4)3=0.75$. The remaining variance is $1-1^2/4=0.75$. The standard deviation is $\sqrt{0.75}\approx0.866$. Equal numerical values for mean and variance here are coincidental.
`;

