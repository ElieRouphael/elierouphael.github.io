/* The math refresher shared by the tutorials. bar.js loads this file when a reader opens the refresher
   and shows the topics listed for that tutorial. In each text, a line that starts with ">" is a displayed
   equation, every other line is a paragraph, and $...$ is inline math. */
window.TutorialRefresher = {
  vectors: {
    title: "Vectors, dot products and norms",
    text: String.raw`
A vector is an ordered list of numbers: a position, a row of sensor readings, the weights of a model. We write it as a column, and the transpose $\top$ turns the column into a row. The dot product multiplies matching entries and adds the results.
> \mathbf a^\top\mathbf b=\sum_{i=1}^{n}a_ib_i
For $\mathbf a=(1,2)^\top$ and $\mathbf b=(3,4)^\top$ it is $1\cdot3+2\cdot4=11$. The length, or norm, of $\mathbf a$ is $\lVert\mathbf a\rVert=\sqrt{\mathbf a^\top\mathbf a}=\sqrt5$. The distance between the two vectors is the length of their difference, $\sqrt{2^2+2^2}\approx2.83$.
Two nonzero vectors are perpendicular when their dot product is zero. Along a direction $\mathbf v$ of length 1, the vector $\mathbf a$ has the signed component $\mathbf v^\top\mathbf a$.
For errors $e_1,\dots,e_n$, the root mean square (RMS) is $\sqrt{\tfrac1n\sum_ie_i^2}$, in the same units as the errors. Errors of 3 and 4 have an RMS of about 3.54. A relative error divides the length of the error by the length of the reference, as long as the reference is not zero.`,
  },
  matrices: {
    title: "Matrices and linear systems",
    text: String.raw`
An $m\times n$ matrix turns a vector with $n$ entries into a vector with $m$ entries. Entry $i$ of the result is the dot product of row $i$ with the input.
> \begin{pmatrix}1&2\\0&3\end{pmatrix}\begin{pmatrix}4\\5\end{pmatrix}=\begin{pmatrix}1\cdot4+2\cdot5\\0\cdot4+3\cdot5\end{pmatrix}=\begin{pmatrix}14\\15\end{pmatrix}
A product of matrices applies them one after the other: $BA\mathbf x$ means first $A$, then $B$. The order matters, so $AB$ and $BA$ usually differ. Transposing reverses the order, $(BA)^\top=A^\top B^\top$.
The equation $A\mathbf x=\mathbf b$ asks which input gives the output $\mathbf b$. When $A$ is square and its columns are independent, there is exactly one answer, written $A^{-1}\mathbf b$. On a computer, solve the system directly instead of computing the inverse, and reuse a factorisation when there are many right-hand sides.
The rank counts the independent columns. A $2\times2$ matrix with rows $(a,b)$ and $(c,d)$ has determinant $ad-bc$, and it has no inverse when that number is zero.`,
  },
  eigen: {
    title: "Eigenvalues, positive definite matrices and the SVD",
    text: String.raw`
An eigenvector of a square matrix stays on its own line when the matrix is applied: $A\mathbf v=\lambda\mathbf v$. The number $\lambda$ is its eigenvalue. Each time $A$ is applied, the part along $\mathbf v$ is multiplied by $\lambda$, so it dies out when $|\lambda|<1$ and grows when $|\lambda|>1$.
> \begin{pmatrix}2&1\\1&2\end{pmatrix}\begin{pmatrix}1\\1\end{pmatrix}=3\begin{pmatrix}1\\1\end{pmatrix},\qquad\begin{pmatrix}2&1\\1&2\end{pmatrix}\begin{pmatrix}1\\-1\end{pmatrix}=1\begin{pmatrix}1\\-1\end{pmatrix}
A symmetric matrix has real eigenvalues, and its eigenvectors can be chosen perpendicular. It is positive definite when $\mathbf x^\top A\mathbf x>0$ for every nonzero $\mathbf x$, which is the same as all its eigenvalues being positive. Its inverse then has the same eigenvectors, with eigenvalues $1/\lambda$. The determinant is the product of the eigenvalues, here 3.
Every matrix, even a rectangular one, has a singular value decomposition (SVD).
> X=U\Sigma V^\top
Read it from right to left: $V^\top$ splits the input along perpendicular directions, $\Sigma$ stretches each of them, and $U$ gives the matching output directions. The squares of the nonzero singular values are the nonzero eigenvalues of $X^\top X$.`,
  },
  derivatives: {
    title: "Derivatives, gradients and curvature",
    text: String.raw`
A derivative is a rate of change. For $f(x)=x^2$, a step $h$ changes $f$ by $[(x+h)^2-x^2]/h=2x+h$ per unit of $x$, which tends to $f'(x)=2x$ as the step shrinks. A partial derivative $\partial f/\partial x$ changes one input and holds the others fixed.
The chain rule handles one function inside another.
> \frac{d}{dx}\,f(g(x))=f'(g(x))\,g'(x)
For example, the derivative of $e^{-x^2/2}$ is $-x\,e^{-x^2/2}$. For a product, $(fg)'=f'g+fg'$.
The gradient $\nabla f$ collects the partial derivatives of a function with one output. It points in the direction of steepest increase, so a small enough step against it lowers $f$. When there are several outputs, the Jacobian has one row of partial derivatives per output. The Hessian collects the second derivatives, which describe curvature.
> f(x+h)\approx f(x)+h\,f'(x)+\tfrac12h^2f''(x)
This Taylor expansion predicts nearby values from the slope and the curvature. At a smooth minimum the slope is zero, and where the curvature is also positive, the function rises on both sides.`,
  },
  integrals: {
    title: "Sums and integrals",
    text: String.raw`
An integral adds up many small pieces. For a positive function, $\int_a^bf(x)\,dx$ is the area under the curve between $a$ and $b$. The area under $f(x)=x$ from 0 to 2 is 2. Integration undoes differentiation.
> \int_a^bf'(x)\,dx=f(b)-f(a)
On a computer, an integral often becomes a sum over a grid: take the value in the middle of each cell, multiply by the width of the cell, and add. With four cells between 0 and 2, the example gives $0.5\,(0.25+0.75+1.25+1.75)=2$. It is exact here because $f$ is a straight line. For a curve, a finer grid brings the sum closer to the integral.`,
  },
  fields: {
    title: "Fields, divergence and flux",
    text: String.raw`
A scalar field $c(x,y)$ gives a number at every point, such as a concentration or a temperature. Its gradient points towards the steepest increase. A vector field $\mathbf j(x,y)$ gives an arrow at every point, such as a flow.
> \nabla\cdot\mathbf j=\frac{\partial j_x}{\partial x}+\frac{\partial j_y}{\partial y}
This divergence is the net flow out of a small region, per unit of area. The divergence of a gradient is the Laplacian, $\Delta c=\partial^2c/\partial x^2+\partial^2c/\partial y^2$.
Cut a region into small rectangles and add their outflows. What leaves one rectangle enters its neighbour, so the shared edges cancel and only the flow through the outer boundary remains. This is the divergence theorem.
When a field depends only on the distance $r$ from a centre, add it up over thin rings. A ring of thickness $dr$ has area $2\pi r\,dr$.`,
  },
  probability: {
    title: "Probability, mean and variance",
    text: String.raw`
A random variable takes its value by chance. If it has separate values, their probabilities add up to 1. If it is continuous, it has a density: the total area under the density is 1, and the probability of an interval is the area over that interval.
The mean, or expectation, is the average weighted by probability. The variance is the mean squared distance from the mean, and its square root is the standard deviation.
> \mathbb E[X]=\sum_xx\,p(x),\qquad\operatorname{Var}(X)=\mathbb E\big[(X-\mathbb E[X])^2\big]
A fair die has mean 3.5, variance $35/12\approx2.92$ and standard deviation about 1.71.
A conditional probability describes $a$ once $b$ is known: $p(a\mid b)=p(a,b)/p(b)$. When $a$ and $b$ are independent, their probabilities multiply, $p(a,b)=p(a)\,p(b)$, and the variance of their sum is the sum of their variances. The average of $n$ independent measurements, each with standard deviation $\sigma$, has standard deviation $\sigma/\sqrt n$.`,
  },
  normal: {
    title: "The normal distribution and covariance",
    text: String.raw`
The normal, or Gaussian, distribution is the bell curve with mean $\mu$ and standard deviation $\sigma$.
> p(x)=\frac1{\sigma\sqrt{2\pi}}\,e^{-(x-\mu)^2/(2\sigma^2)}
About 68% of the values fall within $\sigma$ of the mean, and 95% within $1.96\,\sigma$.
For a random vector $X$ with mean $\mathbf m$, the covariance matrix is $\mathbb E[(X-\mathbf m)(X-\mathbf m)^\top]$. Its diagonal holds the variances. An entry off the diagonal is positive when two components tend to rise together, and negative when one tends to rise as the other falls.
> \operatorname{Cov}(BX)=B\,\operatorname{Cov}(X)\,B^\top
This is how uncertainty passes through a fixed matrix $B$. With a single number $b$, it says that multiplying by $b$ multiplies the variance by $b^2$.`,
  },
  logs: {
    title: "Logarithms and exponentials",
    text: String.raw`
The natural logarithm undoes the exponential, $\log(e^x)=x$. For positive numbers, it turns products into sums.
> \log(ab)=\log a+\log b,\qquad\log\frac ab=\log a-\log b,\qquad\log a^k=k\log a
This is why probabilities are often handled through their logarithms: a long product of small numbers becomes a sum that a computer can store. The logarithm always increases, so the value that maximises a positive function also maximises its logarithm.
Doubling a number adds 0.693 to its logarithm, and halving it subtracts 0.693. For small $x$, $\log(1+x)\approx x$, so an increase of 1% changes the logarithm by about 0.01.`,
  },
};
