chapters[8]=String.raw`
# Start with one neuron
A neural network is a function with adjustable numbers. To predict a concentration from one coordinate $x$, start with a weighted sum $a=wx+b$. The weight $w$ controls slope and the bias $b$ shifts the output. Passing $a$ through a nonlinear activation gives a neuron.
> h=\tanh a=\frac{e^a-e^{-a}}{e^a+e^{-a}}
The output lies between $-1$ and 1. Its centre occurs where $wx+b=0$. Increasing the magnitude of $w$ sharpens the transition. A single such transition cannot reproduce a plume that rises and then falls. Subtract two transitions at different locations to make a bump.
> h_a(x)=\tanh(s(x-a))
> h_b(x)=\tanh(s(x-b))
> f(x)=\tfrac12[h_a(x)-h_b(x)]
For $a<b$ and positive large $s$, both terms agree far outside the interval. Inside, one is near one and the other near minus one. Their scaled difference is near one. Combining many bumps of different heights and widths approximates a smooth curve.
# Organise neurons into layers
For $d$ inputs and $p$ hidden neurons, store the weights in a $p\times d$ matrix $W$. Each row defines one neuron. Apply the activation separately to each component. A final affine map combines the hidden signals into $m$ outputs.
> \mathbf a=W\mathbf x+\mathbf b,\quad \mathbf h=\tanh(\mathbf a)
> \hat{\mathbf y}=V\mathbf h+\mathbf c
The parameter count is $pd+p+mp+m$. For two input coordinates, 16 hidden units and eight outputs the count is $32+16+128+8=184$. A linear output can produce negative readings. If positivity is essential it must be handled explicitly.
Why insert an activation? Without one, substituting the hidden layer into the output gives $VW\mathbf x+V\mathbf b+\mathbf c$, just another affine map. More linear layers cannot bend the graph.
~A sufficiently wide nonlinear network can approximate continuous functions on a bounded closed box under standard activation assumptions. The existence of good weights does not say how many examples are needed or how to find the weights.
# Choose a loss and a direction
For one scalar target $y$ take $L=\tfrac12(\hat y-y)^2$. The loss is zero at the desired output. Its derivative with respect to the prediction is $\hat y-y$, which tells us which direction the output should move. For many examples use their average loss.
The gradient collects partial derivatives with respect to the parameters. A first-order expansion predicts the change produced by a step $\Delta w$.
> L(w+\Delta w)\approx L(w)+\nabla L(w)^\top\Delta w
Choose $\Delta w=-\alpha\nabla L$ with $\alpha>0$. The predicted change is $-\alpha\|\nabla L\|^2$. A sufficiently small step reduces a smooth loss at a point with nonzero gradient. A large step can overshoot.
# Differentiate a complete example
Take $\hat y=v\tanh(wx+b)+c$. Work in the same order as the computation. For $x=1$, $w=0.5$, $b=0$, $v=2$, $c=0$ and target $y=1$, store the intermediate values.
> a=0.5,\quad h=\tanh(0.5)\approx0.46212
> \hat y\approx0.92423,\quad e=\hat y-y\approx-0.07577
> L=e^2/2\approx0.00287
Work backwards. Since $\partial\hat y/\partial v=h$ and $\partial\hat y/\partial h=v$, the error signal splits into an output-weight derivative and a signal to pass to the hidden layer.
> L_v=eh,\quad L_c=e,\quad L_h=ev
To differentiate $\tanh a$, write it as $\sinh a/\cosh a$ and use the quotient rule. The numerator becomes $\cosh^2a-\sinh^2a=1$, so $\tanh'(a)=1-\tanh^2a$.
> L_a=ev(1-h^2)
> L_w=L_ax,\quad L_b=L_a
This gives $L_v\approx-0.0350$, $L_c\approx-0.0758$ and $L_w=L_b\approx-0.1192$. All derivatives must be computed with the same original parameters before updating any of them.
Now update all four parameters using a learning rate of 0.1. For example $w'=0.5-0.1(-0.1192)=0.51192$. The other updates give $b'=0.01192$, $v'=2.00350$ and $c'=0.00758$. Run the forward calculation again.
> h'=\tanh(0.51192+0.01192)\approx0.48066
> \hat y'=2.00350h'+0.00758\approx0.9706
The loss is now about $0.00043$. One step reduced the error but left room for another update.
# Generalise the backward pass
Let $\boldsymbol\delta=\hat{\mathbf y}-\mathbf y$ for the half squared vector error. Every output weight multiplies one hidden activation, so its derivative is an error component times a hidden value. Arrange those products into an outer product.
> \nabla_V L=\boldsymbol\delta\mathbf h^\top,\qquad \nabla_{\mathbf c}L=\boldsymbol\delta
Each hidden unit affects all outputs. Sum those contributions with $V^\top$, then multiply component by component, denoted $\odot$, by the activation derivatives.
> \boldsymbol\delta_h=(V^\top\boldsymbol\delta)\odot(1-\mathbf h^2)
> \nabla_W L=\boldsymbol\delta_h\mathbf x^\top,\qquad \nabla_{\mathbf b}L=\boldsymbol\delta_h
The same rule repeats for deeper layers. Reverse-mode automatic differentiation records the operations and applies these local chain rules in reverse. One scalar loss supplies derivatives for all weights in one reverse pass.
# Check the derivatives independently
For one parameter $w_j$, perturb it up and down by a small number $\epsilon$ while keeping all other parameters fixed. Compare the analytic result with the centred difference.
> \frac{\partial L}{\partial w_j}\approx\frac{L(w+\epsilon e_j)-L(w-\epsilon e_j)}{2\epsilon}
Use several perturbation sizes. Truncation error dominates for large steps and floating-point cancellation for tiny ones. Test a smooth point using double precision. This is a debugging tool, since repeating it for thousands of weights is expensive.
The same graph also supplies input derivatives. For the scalar example $\partial\hat y/\partial x=vw(1-h^2)$. In Chapter 10 we will differentiate with respect to coordinates twice to build a differential-equation residual, then differentiate that loss with respect to weights.
!Start the one-neuron exercise at zero weight, then at −2. The second starting prediction is further from the target yet changes very little. Compute the factor $1-\hat y^2$ to explain why.
?How many parameters are in a fully connected $2\to8\to8\to1$ network with biases in every layer?
Count each affine map separately. The first has $2(8)+8=24$, the second $8(8)+8=72$, and the output $8+1=9$. The total is 105. The fixed activations add no adjustable parameters.
?For $x=2$, $w=b=0$, $v=3$, $c=0$ and $y=1$, which weight has zero derivative?
The hidden value is zero and the error is $-1$. Thus $L_v=eh=0$, but $L_w=ev(1-h^2)x=-6$. A zero gradient for one parameter does not imply the whole network is stationary.
`;

chapters[9]=String.raw`
# Find the learning-rate limit exactly
Begin with the one-parameter loss $L(w)=5w^2$. The best weight is zero. Its derivative is $10w$ and its second derivative is 10. Gradient descent subtracts a fraction $\alpha$ of the derivative at every step.
> w_{k+1}=w_k-10\alpha w_k=(1-10\alpha)w_k
Apply the same recurrence repeatedly. Starting at $w_0=1$, the first three weights are $r,r^2,r^3$ with $r=1-10\alpha$. After $k$ steps the error is multiplied by $r^k$.
> |1-10\alpha|<1\quad\Longleftrightarrow\quad 0<\alpha<0.2
At $\alpha=0.08$ the weight shrinks by a factor of five each step. At 0.15 it changes sign while shrinking. At 0.2 it alternates between equal magnitudes. At 0.25 it grows by a factor of 1.5 each step. This distinction between oscillation and divergence is visible in the graph.
# Why different directions learn at different rates
Near a smooth minimum, write the loss as a quadratic with curvature matrix $H$. Along an eigenvector with positive eigenvalue $\lambda_i$, the preceding argument gives a multiplier $1-\alpha\lambda_i$. The largest eigenvalue limits the stable step.
> 0<\alpha<\frac{2}{\lambda_{\max}}
For curvatures 100 and 1 choose $\alpha=0.01$. The steep component vanishes in one step but the shallow one is multiplied by 0.99. After 100 steps it still retains about 37% of its initial error. Poorly scaled inputs can create precisely this imbalance.
Rescale a coordinate $x$ with training range $[a,b]$ to $\hat x=2(x-a)/(b-a)-1$. Centre and scale the targets using training statistics. Store the transformations so validation and deployment use the same units. If derivatives of physical fields are required, transform those too.
> \frac{\partial c}{\partial x}=\frac{2s_c}{b-a}\frac{\partial\hat c}{\partial\hat x}
Here $c=\bar c+s_c\hat c$. A second derivative gains the coordinate conversion factor twice.
# Compare update rules on equal budgets
Momentum retains a moving direction. If gradients repeatedly point the same way, their contributions accumulate. If they alternate, partial cancellation reduces zigzagging. One convention is
> v_k=\beta v_{k-1}+g_k,\qquad w_{k+1}=w_k-\alpha v_k
Adam combines a moving average of gradients $m_k$ with a moving average of squared gradients $v_k$. All squares and divisions below act component by component. Begin with zero averages and step number $k=1$.
> m_k=\beta_1m_{k-1}+(1-\beta_1)g_k
> v_k=\beta_2v_{k-1}+(1-\beta_2)g_k^2
For a constant gradient $g$, the first average is $(1-\beta_1^k)g$. This explains the bias correction. Put $\hat m_k=m_k/(1-\beta_1^k)$ and use the analogous correction for $\hat v_k$.
> w_{k+1}=w_k-\alpha\frac{\hat m_k}{\sqrt{\hat v_k}+\epsilon}
The positive $\epsilon$ avoids division by zero. A large persistent gradient now increases both numerator and denominator. Adam adapts units across parameters but still needs a sensible global step.
For example, start with gradient $g_1=-2$, $\beta_1=0.9$ and $\beta_2=0.999$. Then $m_1=-0.2$ and $v_1=0.004$. Correcting gives $-2$ and 4. Ignoring the tiny denominator offset, the first update is $+\alpha$. Ordinary gradient descent would move by $+2\alpha$. The difference becomes especially useful when two parameters have very different gradient scales.
L-BFGS approximates inverse curvature from recent changes in weights and gradients. A line search can evaluate several gradients in one iteration. Compare methods by gradient evaluations or actual time. For the wide profile in the course experiment, 2,000 evaluations gave errors of 1.51% for plain descent, 0.24% with momentum and 0.10% for Adam. A subsequent L-BFGS stage is useful when the objective is smooth and reproducible across evaluations.
# Keep signals alive at initialisation
A neuron sums $d$ terms $w_ix_i$. For independent centred weights and independent inputs of common variance, the variance of the sum is approximately $d\,\operatorname{Var}(w)\operatorname{Var}(x)$. To maintain scale choose a weight standard deviation proportional to $1/\sqrt d$.
If each layer shrinks a signal by half, after ten layers only $2^{-10}$ remains. If the weights are too large, many tanh values saturate and a layer's output says little about its input. The gradients do not vanish in that case. They tend to grow from layer to layer and become erratic. Inspect activation and gradient magnitudes layer by layer before spending a longer training budget.
# Separate optimisation from generalisation
The full gradient of the average loss is the average of all example gradients. A uniformly sampled mini-batch gives an unbiased estimate of that gradient. For independent draws the variance of the mean falls as $1/B$ with batch size $B$. Small batches reduce work per step but make the trajectory noisier.
Split the data by independent sources. Randomly splitting spatial nodes from the same fields can test interpolation within familiar cases while overstating performance on new sources. Fit parameters on training data, choose settings and stopping time on validation data, then evaluate once on the test cases.
# Learn sharp features without fitting noise
Networks often learn smooth variation first. A sinusoidal input map exposes rapid variation directly. For a coordinate $x$ and selected frequency $b$ include
> \gamma_b(x)=(\sin(2\pi bx),\cos(2\pi bx)).
Differentiating a sine multiplies it by $2\pi b$. Its second derivative carries a factor $(2\pi b)^2$. High frequencies can therefore affect equation-based losses dramatically. Frequency scale is a choice to validate.
%Frequency scale|Dense clean error|Sparse training error|Sparse truth error
%0.3|3.9%|2.8%|31%
%3|0.79%|0.012%|70%
%30|0.08%|0.003%|175%
In the course experiment the dense target contained three clean waves. The sparse target had only 30 noisy observations of a narrow profile. Training errors there were normalised by peak height and truth errors by the norm of the true profile. The trend within each column is the lesson. More expressive features can fit every observation and still produce a poor curve between them.
~Repeat important comparisons from multiple initialisations and record data splits, random seeds, scaling, stopping rule and software settings. A single favourable run is weak evidence of a reliable improvement.
!Set ten steps and compare learning rates 0.08, 0.15, 0.20 and 0.25. Predict the sign at step 9 and the magnitude at step 10 before checking the graph.
?For $L=2w^2$, which positive learning rates converge? Which reaches the minimum in one step?
The derivative is $4w$, so the multiplier is $1-4\alpha$. Convergence requires $0<\alpha<0.5$. At $\alpha=0.25$ the multiplier vanishes.
?A network uses $\hat x=2x/5-1$ and $c=3+4\hat c$. If $\partial^2_{\hat x}\hat c=10$, what is the physical second derivative?
Multiply by the output scale and the square of the coordinate scale. The result is $4(2/5)^2(10)=6.4$. The additive offset disappears on differentiation.
`;

