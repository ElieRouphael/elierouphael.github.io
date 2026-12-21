chapters[1]=String.raw`
# What would a sensor actually measure?
Imagine standing at the third sampler in a steady wind. You can measure the concentration of a tracer passing you. You cannot see the point of release. Even a perfectly calibrated sensor cannot tell you immediately whether the high reading came from a large distant source or a smaller nearby one.
Our first task is to write a mathematical description of an experiment that could produce the readings. Once that description exists, we can ask which parts of it the data determine.
Draw a rectangle two units wide and one high. Measure $x$ from the left edge and $y$ from the bottom. A point in this rectangle is a two-component vector $\mathbf x=(x,y)$. Use the subscript zero to distinguish the release point $\mathbf x_0$ from an arbitrary point where you might measure concentration.
%Quantity|Meaning|Allowed values
%$x_0$|Horizontal source coordinate|$0.20$ to $0.80$
%$y_0$|Vertical source coordinate|$0.25$ to $0.65$
%$q$|Amount emitted per unit time|$0.50$ to $2.00$
Collect those unknowns into a parameter vector $\theta=(x_0,y_0,q)$. The three intervals form a box in parameter space. Only two of its dimensions appear as the dashed rectangle in the map.
# Distinguish rate, concentration and amount
The release is continuous. If it emits at a constant rate $q$ for an interval $\Delta t$, the added amount is $q\Delta t$. The concentration $c$ describes how much material is present per unit area in this two-dimensional model. A small patch of area $\Delta A$ contains approximately $c\,\Delta A$.
If there were no transport, that amount would keep growing. Here wind removes tracer and mixing spreads it. For any patch, the inflow plus local production equals the outflow plus the rate of accumulation. At steady state the accumulation is zero, even though air still moves.
The wind has speed $U=1$ and angle $\alpha=10^\circ$ measured anticlockwise from the positive horizontal axis. Resolving it into components gives
> \mathbf u=U(\cos\alpha,\sin\alpha)
> \mathbf u\approx(0.985,0.174).
For each unit of horizontal travel the plume centre rises approximately $\tan 10^\circ=0.176$ units. Turbulent mixing, represented by diffusivity $K=0.02$, widens the streak as it moves.
# Turn a field into eight numbers
A field assigns one value to every point. A sensor samples that field at a specified point $\mathbf x_i$. Write $c(\mathbf x;\theta)$ with a semicolon to separate where we look from which release we are simulating.
%Line|Horizontal coordinate|Vertical coordinates, bottom to top
%S1–S4|1.0|0.20, 0.40, 0.60, 0.80
%S5–S8|1.6|0.25, 0.45, 0.65, 0.85
A forward calculation takes three numbers in and returns eight numbers in a fixed order. The subscript $i$ denotes one entry.
> F_i(\theta)=c(\mathbf x_i;\theta)
> F(\theta)=(F_1,\ldots,F_8)^\top.
The superscript $\top$ turns a row into a column. If you change the ordering of the measured readings, apply the same change to the predicted vector before comparing them.
For the release $(0.42,0.43,1.25)$, the plume approximation in the explorer gives the following noiseless values. Chapter 3 derives this formula. Later numerical experiments use a more complete transport solver.
%Line|First|Second|Third|Fourth
%Near|0.299|2.267|2.889|0.821
%Far|0.477|1.595|2.252|1.442
Check the geometry before trusting any calculation. At $x=1$ the centreline is near $0.43+0.58\tan 10^\circ=0.532$. Of the four near sensors, S3 at $0.60$ is closest. The location of the largest reading makes physical sense.
# Add measurement uncertainty
Write each observed reading as the prediction plus an additive error. In the synthetic experiment errors are independent Gaussian draws with mean zero. A standard normal draw $z_i$ has mean zero and variance one. Multiplying it by a scale $\sigma_n$ gives variance $\sigma_n^2$.
> \sigma_n=0.05\max_j F_j(\theta_{\rm true})
> d_i=F_i(\theta_{\rm true})+\sigma_n z_i.
For the example above, $\sigma_n=0.14444$. If the draw at S3 is $-0.5$, the recorded value is $2.889-0.072=2.817$. The same error scale applies to S1, where it is almost half the predicted signal. Five percent here refers to the largest clean reading in the entire case.
~In a synthetic test the person generating the data knows the true parameters. The inversion receives only sensor locations, noisy readings, the stated noise scale and model assumptions. Using the hidden clean readings to adjust a fit would invalidate the test.
# Work backwards from a candidate
To judge a proposed release, subtract its predictions from the observations to form the residual vector $\mathbf r$. Divide by the noise scale to express each error in standard deviations. Square to stop positive and negative discrepancies cancelling.
> r_i=d_i-F_i(\theta)
> \Phi(\theta)=\frac12\sum_{i=1}^{8}\left(\frac{r_i}{\sigma_n}\right)^2.
For two residuals of $+1$ and $-2$ standard deviations the contribution is $(1^2+2^2)/2=2.5$. The factor one half will cancel the factor two when we differentiate. Chapter 6 shows why this same expression controls probability.
Consider the simplifying case in which the position is known. Doubling a release doubles the field in this linear model. Let $g_i$ be the response to a unit release at that position. Then $F_i=qg_i$. One noiseless reading with $g_i\ne0$ determines $q=d_i/g_i$. With error, the inferred rate changes by $\varepsilon_i/g_i$. A weak response amplifies uncertainty.
# Why the inverse problem takes many solves
A single forward solve tests one source. Trying 100 horizontal positions, 100 vertical positions and 30 rates independently would cost 300,000 evaluations. Linearity lets us compute 10,000 unit responses once and rescale each for all 30 rates. In Chapter 5 we will remove the rate grid altogether for a best fit.
The real difficulty is that several positions can produce very similar patterns after adjusting the rate. More precise computation cannot remove information lost in the measurement process. We will therefore seek both a good estimate and a description of its uncertainty.
!Reset the map and open Sensor readings. Increase the rate from 1.25 to 2.00. Every clean value should grow by a factor of 1.6. Next move only the vertical coordinate. Identify which sensor becomes strongest and explain why the ratios now change.
?A unit source gives 0.2 at one sensor and 2 at another. What rate errors follow from a measurement error of +0.1 at each?
Divide the same error by each unit response. The first rate estimate shifts by $0.1/0.2=0.5$, the second by $0.1/2=0.05$. The second sensor is ten times as sensitive to the rate. For equal noise variance its rate estimate has one hundredth of the variance.
?Can eight readings always determine three unknowns? Construct a counterexample.
Imagine all eight sensors at exactly the same location. Their clean predictions are eight copies of $qg_1(x_0,y_0)$. For any position where the required rate $d_1/g_1$ is allowed, the same clean reading is possible. Independent repetitions reduce noise but supply only one distinct spatial constraint.
`;

chapters[2]=String.raw`
# Count mass inside a fixed region
Let $V$ be any patch of the plane with boundary $\partial V$ and outward unit normal $\mathbf n$. Integrating the concentration $c$ over the patch gives the amount inside. A flux $\mathbf j$ measures the amount crossing a unit length of boundary per unit time. Its component $\mathbf j\cdot\mathbf n$ is positive when material leaves.
Write $S$ for the rate of production per unit area. Over a short time, the change in amount must equal production minus outward transport. Dividing by the elapsed time and taking the limit gives
> \frac{d}{dt}\int_V c\,dA=\int_V S\,dA-\oint_{\partial V}\mathbf j\cdot\mathbf n\,ds.
To see the minus sign, imagine a patch with no source and tracer flowing out through its right edge. The amount inside must decrease.
The divergence theorem replaces the net outward flux by the integral of the divergence. In two dimensions the divergence is $\partial_x j_x+\partial_y j_y$. It measures local net outflow per unit area. Since the patch is fixed, the time derivative can move inside the integral.
> \int_V\left(\partial_t c+\nabla\cdot\mathbf j-S\right)dA=0.
This holds for every patch. If the integrand were positive throughout even one small patch, its integral there would be positive. For a smooth field we conclude that the integrand vanishes point by point.
# Describe how tracer crosses an edge
Air moving at velocity $\mathbf u$ carries the tracer already in it. The resulting advective flux is $\mathbf u c$. Diffusion smooths concentration differences. The gradient $\nabla c=(\partial_x c,\partial_y c)$ points uphill, so diffusive flux points in the opposite direction.
> \mathbf j=\mathbf u c-K\nabla c
Substitute this into the local balance and apply the product rule. For constant $K$, the divergence of $K\nabla c$ is $K$ times the sum of the second derivatives, called the Laplacian.
> \nabla\cdot(\mathbf u c)=\mathbf u\cdot\nabla c+c\,\nabla\cdot\mathbf u
> \Delta c=\partial_{xx}c+\partial_{yy}c
A uniform wind has zero divergence. Setting the time derivative to zero for a steady release now gives
> u_x c_x+u_y c_y-K(c_{xx}+c_{yy})=S.
Here $c_x$ means the partial derivative with respect to $x$ while holding $y$ fixed. A dimensional check catches mistakes. Speed has units of length per time, diffusivity of length squared per time. Both transport terms have units of concentration per time.
# Close the problem at the boundaries
A differential equation inside a rectangle leaves the behaviour at the edges unspecified. With both wind components positive, $\mathbf u\cdot\mathbf n$ is negative on the left and bottom. The model prescribes clean incoming air there. On the right and top the normal concentration gradient vanishes.
> c=0\quad\text{on inflow}
> \partial_n c=\mathbf n\cdot\nabla c=0\quad\text{on outflow}
The second condition removes the diffusive part of the outward flux. Material can still leave by advection. At an inflow edge the concentration is fixed, but its derivative can be nonzero, so tracer can diffuse out there.
Integrate the steady equation over the full domain. If the discrete solution is accurate, its total outward flux should nearly equal the integrated source. This checks all four sides together.
# Replace a point by a narrow source
A mathematical point source deposits a finite amount in zero area. Its density is a Dirac delta, defined by how it integrates. To evaluate the source on a grid, use a smooth circular Gaussian of width $\sigma=0.03$ and multiply by the desired rate.
> r^2=(x-x_0)^2+(y-y_0)^2
> G_\sigma(r)=\frac{1}{2\pi\sigma^2}e^{-r^2/(2\sigma^2)},\qquad S=qG_\sigma
Check the normalisation using concentric rings of area $2\pi r\,dr$. Put $z=r^2/(2\sigma^2)$ so $dz=r\,dr/\sigma^2$.
> \int_{\mathbb R^2}S\,dA=q\int_0^\infty e^{-z}\,dz=q.
A finite rectangle clips the tails. In this experiment the source stays many widths from an edge, so the difference is tiny. Halving the width at fixed rate makes the peak four times higher. It also makes the source harder to resolve.
# Exploit linearity
Define the transport operator $\mathcal L c=\mathbf u\cdot\nabla c-K\Delta c$. Differentiation distributes over sums and constant factors. If $\mathcal L c_1=S_1$ and $\mathcal L c_2=S_2$, then
> \mathcal L(ac_1+bc_2)=aS_1+bS_2.
The same combination satisfies the homogeneous boundary conditions. Consequently a unit response $G(\mathbf x;\mathbf x_0)$ to the chosen finite source produces $c=qG$ at rate $q$. The response to a spatially distributed source can also be formed by adding point responses weighted by the local source strength. This is the idea behind a Green’s function.
~The symbol $G_\sigma$ describes where material is injected. The transported response $G$ describes where it ends up. Wind makes the response asymmetric even when the injection is perfectly circular.
# Derive the free-space reference
Remove the walls, centre a point release at the origin and use coordinates $\xi$ along the wind and $\eta$ across it. The equation is $Uc_\xi-K\Delta c=q\delta$. We can eliminate the first derivative by writing $c=e^{\kappa\xi}w$.
> c_\xi=e^{\kappa\xi}(w_\xi+\kappa w)
> \Delta c=e^{\kappa\xi}(\Delta w+2\kappa w_\xi+\kappa^2w)
The coefficient of $w_\xi$ becomes $U-2K\kappa$. Choose $\kappa=U/(2K)$. The exponential equals one at the delta source. The remaining equation is radially symmetric.
> \Delta w-\kappa^2w=-\frac qK\delta
Away from the origin, $w''+w'/r-\kappa^2w=0$. Its decaying solution is proportional to the modified Bessel function $K_0(\kappa r)$. Near zero it behaves as $-\log r$ plus a constant. For $w\sim-A\log r$, the outward diffusive flux around a tiny circle is $-2\pi r K w'=2\pi KA$. Equate it to $q$ to fix the multiplier.
> c_{\rm point}=\frac{q}{2\pi K}e^{\kappa\xi}K_0(\kappa r)
This expression applies to a point on an unbounded plane. Averaging translated copies over the finite Gaussian source removes its singular peak. A further correction is needed to satisfy the walls, which motivates the hybrid network in Chapter 10.
!Compare the map at two diffusivities with wind speed and rate fixed. Then switch to Cross-section. Explain why a lower centreline value can accompany a wider plume without any tracer being destroyed.
?What is the outward flux density at a right boundary with $c=2$, $u_x=0.8$ and $\partial_xc=0$?
The unit normal is $(1,0)$. Thus $\mathbf j\cdot\mathbf n=u_xc-Kc_x=0.8(2)-0=1.6$. A zero gradient allows outward mass transport.
?Would a unit-source solution still scale exactly with rate if the equation included a loss $\lambda c^2$?
Substitution of $qc_1$ multiplies the linear terms by $q$ but the loss by $q^2$. Except in special cases these cannot balance $qS_1$. A first-order loss $\lambda c$ would preserve linearity.
`;

chapters[3]=String.raw`
# Align the axes with the wind
A plume is easiest to analyse in coordinates attached to the wind. Subtract the source position from the measurement point, giving $a=x-x_0$ and $b=y-y_0$. Project this displacement onto the unit wind vector and a perpendicular vector.
> \xi=a\cos\alpha+b\sin\alpha
> \eta=-a\sin\alpha+b\cos\alpha
Positive $\xi$ is downwind. Positive $\eta$ lies to the left when looking downwind. A rotation preserves distances and the Laplacian. The chain rule gives $\partial_x=\cos\alpha\,\partial_\xi-\sin\alpha\,\partial_\eta$ and $\partial_y=\sin\alpha\,\partial_\xi+\cos\alpha\,\partial_\eta$. In the sum of their squares the mixed terms cancel.
For a steady plume away from the release, transport therefore reduces to
> Uc_\xi=Kc_{\xi\xi}+Kc_{\eta\eta}.
# Decide which term is small
If the field varies over a long distance $L$ downwind and a short distance $s$ across the plume, the two second derivatives have sizes $c/L^2$ and $c/s^2$. The ratio of along-wind diffusion to advection is approximately
> \frac{Kc/L^2}{Uc/L}=\frac{K}{UL}.
At $L=1$ the running parameters give $0.02$. At $L=0.02$ they give one. Dropping along-wind diffusion is plausible well downstream and questionable very near the release. The resulting equation is first order in $\xi$.
> Uc_\xi=Kc_{\eta\eta}
Define travel time $t=\xi/U$. Because $c_\xi=c_t/U$, we obtain $c_t=Kc_{\eta\eta}$, the one-dimensional heat equation. Here time is a way of measuring distance in a steady solution.
# Find the width of the bell curve
Try a Gaussian profile with unknown variance $v(t)$ and conserved area $A$. The constant area follows by integrating the heat equation across the wind. The derivative of the area equals $K[c_\eta]_{-\infty}^{\infty}=0$ for a decaying profile.
> c(\eta,t)=\frac{A}{\sqrt{2\pi v(t)}}e^{-\eta^2/(2v(t))}
Differentiate once with respect to $\eta$. The exponential contributes the factor $-\eta/v$. Differentiate again using the product rule.
> c_\eta=-\frac{\eta}{v}c
> c_{\eta\eta}=\left(\frac{\eta^2}{v^2}-\frac1v\right)c
The time derivative changes both the prefactor and the exponential. Taking a logarithm makes the two contributions easy to separate.
> \log c=\log A-\tfrac12\log(2\pi v)-\frac{\eta^2}{2v}
> c_t=\frac{v'}2\left(\frac{\eta^2}{v^2}-\frac1v\right)c
Comparing with $Kc_{\eta\eta}$ gives $v'=2K$. Integrate from the release to travel time $t$. An initially Gaussian cross-section of width $\sigma$ has $v(0)=\sigma^2$.
> s^2=v(t)=\sigma^2+2Kt=\sigma^2+\frac{2K\xi}{U}
# Set the amplitude using mass conservation
In this approximation all downwind flux is advective. Each cross-section transports $U\int c\,d\eta=UA$ units of mass per time. Set this equal to the emission rate $q$. Substituting $A=q/U$ gives the formula used in the map.
> c=\frac{q}{Us\sqrt{2\pi}}\exp\!\left(-\frac{\eta^2}{2s^2}\right)
For a point release put $\sigma=0$. Far downstream $s$ grows as $\sqrt{\xi}$, and the centreline concentration falls as $1/\sqrt{\xi}$. Four times farther away gives approximately twice the width and half the peak.
A circular source also has finite extent along the wind. The formula treats it as an initial transverse profile at one plane. This is a downstream approximation. Its extra variance is equivalent to moving a point source upstream by the distance $U\sigma^2/(2K)=0.0225$.
~The map sets concentrations to zero for $\xi\leq0$. The full equation retains a small upwind tail. The map also ignores reflections and losses at walls.
# Calculate one reading by hand
Take S3 at $(1,0.6)$ and the source $(0.42,0.43,1.25)$. The displacement is $(0.58,0.17)$. With the wind at $10^\circ$ the projections are
> \xi\approx0.6007,\qquad \eta\approx0.0667.
Use $K=0.02$, $\sigma=0.03$ and $U=1$. The variance is about $0.02493$ and the width is $0.1579$. First compute the centreline height, then reduce it by the crosswind factor.
> \frac{1.25}{0.1579\sqrt{2\pi}}\approx3.16
> \exp\!\left(-\frac{0.0667^2}{2(0.1579)^2}\right)\approx0.915
Multiplying gives about $2.89$, the S3 reading in Chapter 1. Rounding the position before rotation can change the last digits.
# Add height and a reflecting ground
For a three-dimensional plume, multiply the crosswind density by a vertical Gaussian density with standard deviation $s_z$ and centre at release height $h$. Write $\phi_s(a)=e^{-a^2/(2s^2)}/(s\sqrt{2\pi})$. A ground surface at $z=0$ requires zero normal flux. Add an equal image source centred at $-h$.
> c=\frac qU\phi_{s_y}(\eta)\big[\phi_{s_z}(z-h)+\phi_{s_z}(z+h)\big]
The two vertical derivatives cancel at zero because the derivative of an even Gaussian is odd. Over $z\ge0$ their areas add to one. The reflected field conserves the original release rate. Chapter 17 replaces idealised widths with empirical ones.
!In Cross-section, compare the curves at distances 0.5 and 1.0. Increase wind speed and explain both effects. The tracer has less time to spread and the area under each curve falls as the reciprocal of speed.
?At what distance has the initial variance doubled?
Solve $2\sigma^2=\sigma^2+2K\xi/U$. This gives $\xi=U\sigma^2/(2K)=0.0225$. Here $K/(U\xi)\approx0.89$, so the simplified model is particularly uncertain at the very location it predicts.
?How far from the centreline is concentration half its peak?
Divide by the peak and take logarithms. Then $-\eta^2/(2s^2)=-\log 2$, giving $|\eta|=s\sqrt{2\log 2}\approx1.177s$. The full width at half maximum is approximately $2.355s$.
`;

chapters[4]=String.raw`
# Turn the rectangle into unknown numbers
The plume formula neglects walls and along-wind diffusion. To retain both, solve the full steady equation on a grid. Use $N_x$ nodes across length 2 and $N_y$ across height 1. Endpoints count as nodes, so there is one fewer interval than nodes.
> h_x=\frac{2}{N_x-1},\qquad h_y=\frac{1}{N_y-1}
The default $201\times101$ grid has spacing $0.01$ in both directions and 20,301 unknown concentrations $c_{ij}$. The refined $401\times201$ grid halves each spacing. A source width of 0.03 spans three default spacings and six refined spacings.
# Derive central differences
Hold $y$ fixed. Expand a smooth function $c$ about $x_i$, writing $h=h_x$ and evaluating all derivatives at the centre.
> c_{i\pm1}=c_i\pm hc'_i+\frac{h^2}2c''_i\pm\frac{h^3}6c'''_i+O(h^4)
The symbol $O(h^p)$ means that for sufficiently small spacings the omitted term is bounded in size by a constant times $h^p$. Subtract the left expansion from the right and divide by $2h$. Even powers cancel.
> \frac{c_{i+1}-c_{i-1}}{2h}=c'_i+\frac{h^2}{6}c'''_i+O(h^4)
For the second derivative add the two expansions, remove twice the centre value, and divide by $h^2$. Keeping the fourth-order Taylor term reveals the leading error.
> D_{xx}c_i=\frac{c_{i+1}-2c_i+c_{i-1}}{h^2}
> D_{xx}c_i-c''_i=\frac{h^2}{12}c_i^{(4)}+O(h^4)
Both approximations have leading error proportional to $h^2$ for a sufficiently smooth field. This describes the behaviour as the mesh is refined, with the physical source width fixed.
# Assemble a five-point stencil
Denote centre, east, west, north and south values by $C,E,W,N,S_b$. Write $f$ for the source density at the centre. Substitute the difference formulas into $\mathbf u\cdot\nabla c-K\Delta c=f$ and collect terms.
> a_CC+a_EE+a_WW=f-a_NN-a_SS_b
> a_C=2K(h_x^{-2}+h_y^{-2})
> a_E=\frac{u_x}{2h_x}-\frac K{h_x^2}
> a_W=-\frac{u_x}{2h_x}-\frac K{h_x^2}
> a_N=\frac{u_y}{2h_y}-\frac K{h_y^2}
> a_S=-\frac{u_y}{2h_y}-\frac K{h_y^2}
The five coefficients sum to zero. A constant field must have zero derivatives, so this is a useful check on signs. For horizontal speed one, zero vertical speed, spacing $0.01$ and $K=0.02$, the row becomes
> 800C=f+150E+250W+200(N+S_b)
Divide by 800 and set $f=0$. The weights are 0.1875, 0.3125, 0.25 and 0.25. For neighbour values $E=1$, $W=3$, $N=S_b=2$, the new centre value is $0.1875+0.9375+1=2.125$.
The upwind neighbour has more weight because information travels with the wind.
# Locate the threshold for oscillations
Move the neighbour terms to the right and divide by $a_C$. With zero source, the centre is a weighted average if all neighbour coefficients on the left are nonpositive. Inspect the downwind coefficient in each direction.
> \frac{|u_x|}{2h_x}\le\frac K{h_x^2}\quad\Longleftrightarrow\quad \mathrm{Pe}_x=\frac{|u_x|h_x}{K}\le2
Apply the same test to $y$. Above the threshold, a negative weight allows overshoots or negative concentration even with nonnegative data. Refinement reduces the cell Péclet number. An upwind difference can also restore monotonicity at the cost of extra numerical spreading.
~Small cell Péclet numbers address oscillations. A grid can still miss a very narrow release. Check both the transport threshold and the number of cells resolving the source.
# Apply boundary rows and solve
For clean inflow use a row with one on the diagonal and right-hand side zero. At the right wall the central approximation to zero normal slope reads $(E-W)/(2h_x)=0$. Replace the missing outside value $E$ by $W$. Their combined coefficient is $-2K/h_x^2$. Mirror north into south at the upper boundary.
Assign one index $k=i+N_xj$ to each node, starting at zero. The offsets for horizontal neighbours are $\pm1$ and for vertical neighbours $\pm N_x$. Each row has at most five nonzero entries, so store a sparse matrix.
> A\mathbf c=\mathbf f(\theta)
For fixed grid, wind, diffusivity and walls, only the right-hand side changes with the release. Factor the matrix once. Ignoring permutations for clarity, $A=LU$ with triangular factors. The lower triangular factor $L$ allows the first row to be solved before the second. The upper triangular factor has the opposite ordering. For each new source solve $L\mathbf z=\mathbf f$ by forward substitution, then $U\mathbf c=\mathbf z$ backwards. Here $U$ is a matrix.
# Sample and verify the field
If a sensor is fractions $a,b$ of the way across a cell, first interpolate along the lower and upper edges, then interpolate those results vertically.
> L_0=(1-a)c_{ij}+ac_{i+1,j}
> L_1=(1-a)c_{i,j+1}+ac_{i+1,j+1}
> F_i=(1-b)L_0+bL_1
To verify a solver independently, choose a field whose solution you already know. For example $c_*=\sin(\pi x/4)\sin(\pi y/2)$ vanishes on the inflow edges and has zero normal derivative on the two outflow edges. Differentiate it analytically to set $f_*=\mathbf u\cdot\nabla c_*-K\Delta c_*$. Solve for this constructed source and measure $E_h=\max|c_h-c_*|$ at grid points.
> p_{\rm obs}=\frac{\log(E_h/E_{h/2})}{\log 2}
An error ratio near four gives order two. A tiny algebraic residual $A\mathbf c-\mathbf f$ alone only confirms that the assembled linear system was solved. A sign error in the matrix can pass that check.
!Hold diffusivity at 0.02 and move the spacing through 0.04. Predict the sign of the downwind coefficient at each side of the threshold. Compare the result with a grid fine enough to resolve the source.
?At $h=0.05$, $K=0.02$ and $u_x=1$, compute the east coefficient and explain its sign.
The advective part is $1/(2h)=10$ and the diffusive part is $-K/h^2=-8$. The sum is $+2$. Its weight after moving to the right is negative because $\mathrm{Pe}_x=2.5$.
?Four corners have values 1, 3 along the bottom and 5, 7 along the top. Find the reading at $a=0.25$, $b=0.5$.
The bottom edge gives $1.5$ and the top gives $5.5$. Averaging these gives $3.5$. The four corner weights sum to one, so a constant field would be reproduced exactly.
`;

