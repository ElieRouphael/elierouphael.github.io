export interface Tutorial {
  title: string;
  description: string;
  /** Short topic labels shown under the description. */
  topics: string[];
  /** Assumed background, e.g. "Python, PyTorch". */
  prerequisites?: string;
  level: 'Beginner' | 'Intermediate' | 'Advanced';
  /** When the tutorial was added (ISO date-time). Used only to sort the list; never displayed. */
  added: string;
  /** URL of the tutorial. Static tutorials live in public/tutorials/<slug>/. */
  href: string;
  /** Optional preview image shown next to the card. */
  cover?: {
    src: string;
    alt: string;
  };
  /**
   * Set to true to hide this tutorial from the public site.
   * Draft tutorials are excluded from `npm run build` output entirely,
   * but still show up while running `npm run dev` so you can preview them.
   */
  draft?: boolean;
}

export const tutorials: Tutorial[] = [
  {
    title: 'Teaching a Network to Balance a Pole',
    description:
      'Reinforcement learning from scratch: what RL is, the Gymnasium API, the mathematics from Markov decision processes to Double DQN, a line-by-line PyTorch implementation, and what training really looks like across 70 runs. The trained network runs live in the browser.',
    topics: ['Reinforcement Learning', 'Deep Q-Networks', 'PyTorch', 'Gymnasium'],
    prerequisites: 'Python and PyTorch',
    level: 'Intermediate',
    added: '2026-09-27T12:00',
    href: '/tutorials/dqn-cartpole/index.html',
    cover: {
      src: '/tutorials/dqn-cartpole/cover.gif',
      alt: 'A trained DQN agent balancing a pole on a cart',
    },
  },
  {
    title: 'Trustworthy AI Perception in a Control Loop',
    description:
      'A ten-chapter course that builds a small lane-keeping system which stays safe when its AI perception fails: the vehicle model, LQR control, a synthetic camera, deep ensembles, the Kalman filter and the NIS consistency test, integrity monitoring and shared control with a human driver, all tested in a closed-loop capstone. Every chapter is a runnable notebook.',
    topics: ['Control', 'Kalman Filtering', 'Uncertainty', 'Shared Control', 'NumPy'],
    prerequisites: 'Linear algebra, probability and Python',
    level: 'Advanced',
    added: '2026-09-28T16:15',
    href: '/tutorials/trustdrive/index.html',
    cover: {
      src: '/tutorials/trustdrive/cover.png',
      alt: 'The network reports flat uncertainty while a model-based consistency check spikes once the perception goes wrong',
    },
  },
  {
    title: 'Bayesian Statistics from Scratch',
    description:
      "A ten-chapter course from Bayes' theorem to Markov chain Monte Carlo: probability and distributions, likelihood and confidence intervals, priors and posteriors, conjugate models, choosing priors, Bayesian linear regression and a Metropolis sampler written from scratch. Every chapter has live demos to play with; every formula is derived by hand and checked in a runnable notebook.",
    topics: ['Bayesian Inference', 'Probability', 'Conjugate Priors', 'MCMC', 'SciPy'],
    prerequisites: 'Algebra, a little calculus and Python',
    level: 'Beginner',
    added: '2026-09-28T16:52',
    href: '/tutorials/bayesian-statistics/index.html',
    cover: {
      src: '/tutorials/bayesian-statistics/cover.png',
      alt: 'A grey prior and an orange likelihood combine into a narrower blue posterior between them',
    },
  },
  {
    title: 'Understanding Time Series',
    description:
      'An eleven-chapter course in time-series analysis and forecasting on one real dataset, six years of hourly air pollution in Beijing: time in pandas, decomposition, stationarity, honest evaluation against baselines, exponential smoothing, ARMA and SARIMAX with weather inputs, Prophet, machine learning and deep learning, ending with a final test on a year kept locked until the last chapter. Every chapter is a runnable notebook.',
    topics: ['Forecasting', 'ARIMA', 'Prophet', 'Machine Learning', 'pandas'],
    prerequisites: 'Python and a little pandas',
    level: 'Intermediate',
    added: '2026-09-29T18:43',
    href: '/tutorials/time-series/index.html',
    cover: {
      src: '/tutorials/time-series/cover.png',
      alt: 'Daily PM2.5 in Beijing through the end of 2015, repeatedly climbing above the dashed heavy-pollution line',
    },
  },
  {
    title: 'A Tour of Machine Learning',
    description:
      'An overview of how models learn and why they overfit, then eleven standalone notebooks, one machine-learning idea each, every one on real or, where needed, synthetic data, judged by its own honest result: linear regression, the calculus behind training, an SVM decision boundary on iris flowers, a random forest against a single tree on heart-disease data, K-means vs. k-means++ on mall customers, a neural network written in plain NumPy, transfer learning on shifted digits, an LSTM against a naive baseline, an autoencoder that catches an anomaly it was never shown, attention worked out by hand, and federated learning simulated from scratch.',
    topics: ['Machine Learning', 'Deep Learning', 'scikit-learn', 'NumPy', 'TensorFlow/Keras'],
    prerequisites: 'Python and a little numpy/pandas; no prior ML background needed',
    level: 'Beginner',
    added: '2026-09-29T20:47',
    href: '/tutorials/ml-tour/index.html',
    cover: {
      src: '/tutorials/ml-tour/cover.png',
      alt: 'Five customer segments found by K-means, coloured by cluster, with an X marking each centroid',
    },
    draft: false,
  },
  {
    title: 'Learning to Identify New Dynamical Systems from a Few Experiments',
    description:
      "A nine-chapter research tutorial built from the author's own work on few-shot system identification: a family of nonlinear oscillators, output-error identification from scratch, pretraining a two-number shared context from 20 systems, few-shot Bayesian adaptation, a data-budget study, Bayesian-optimal experiment design, detecting when the shared knowledge no longer applies, and model-based control, closing with a map onto real foundation models for dynamical systems.",
    topics: ['System Identification', 'Dynamical Systems', 'Bayesian Inference', 'Experiment Design', 'NumPy'],
    prerequisites: 'Python, a little linear algebra and probability',
    level: 'Advanced',
    added: '2026-09-30T09:57',
    href: '/tutorials/few-shot-dynamical-systems/index.html',
    cover: {
      src: '/tutorials/few-shot-dynamical-systems/cover.png',
      alt: 'A cluster of training-system contexts with a posterior ellipse around a new system, estimated from two seconds of data, containing the true system',
    },
    draft: false,
  },
  {
    title: 'Advanced MPC and Learning MPC',
    description:
      'A three-part interactive course on constrained optimal control that never treats the optimizer as a black box. Part A teaches fifteen concepts one chapter each, all on the same double integrator: state-space models, prediction matrices, convexity and KKT, a QP solver you can read, the finite-horizon problem, the receding horizon, Lyapunov stability and LQR, polytopes, reachability, invariance, the terminal-ingredient stability theorem, safe sets and the learned terminal value of Learning MPC, Bellman and dynamic programming, and disjunctive constraints; each with a live demo, the package function read line by line, and exercises whose solutions run. Part B assembles them in six labs: collision avoidance, Learning MPC on a repeated task, minimum-time racing, learned vehicle models, the bridge to reinforcement learning, and one design checked end to end. Part C goes beyond the nominal case: tube MPC for a bounded disturbance, offset-free tracking, nonlinear MPC by successive linearisation, and a Learning MPC racing controller that drives the RC car lap after lap. Every number is reproduced by a script.',
    topics: ['MPC', 'Learning MPC', 'Invariant Sets', 'Optimization', 'Robust MPC', 'Dynamic Programming', 'NumPy'],
    prerequisites: 'Linear algebra, basic control (state-space models, stability) and Python',
    level: 'Advanced',
    added: '2026-10-02T10:16',
    href: '/tutorials/mpc-lmpc-lab/index.html',
    cover: {
      src: '/tutorials/mpc-lmpc-lab/cover.png',
      alt: 'A constraint box containing the maximal control-invariant set and the smaller LQR terminal set, with an MPC trajectory converging to the origin',
    },
    draft: false,
  },
  {
    title: 'Finding a Lost Robot with a Particle Filter',
    description:
      'A beginner\'s tutorial on Monte Carlo localization: a robot with no GPS finds itself on a hilly map using only its wheels, a compass and an altimeter. A warm-up on a loop track, noisy motion, the bell curve, resampling with a comb, jitter and the kidnapped robot, one full step worked out by hand, then the whole filter as four short Python functions, experiments that show when it fails, a comparison with the Kalman filter and exercises with solutions. Every idea comes with a live demo in the browser, and optional boxes give the math behind it.',
    topics: ['Particle Filters', 'Localization', 'Robotics', 'Probability', 'NumPy'],
    prerequisites: 'None: no robotics, probability or programming background needed',
    level: 'Beginner',
    added: '2026-10-09T12:00',
    href: '/tutorials/particle-filter/index.html',
    cover: {
      src: '/tutorials/particle-filter/cover.jpg',
      alt: 'A hilly map with the robot in orange and its guesses in blue, gathered into several clumps that all fit the readings so far',
    },
    draft: false,
  },
  {
    title: 'Kalman Filters with JAX',
    description:
      "An eleven-chapter interactive course in two parts, built from three of the author's filtering repositories. Part I teaches JAX as computer science before any filter: what a float32 stores, how jit traces and compiles a pure function, automatic differentiation written from scratch in both modes, vmap's batching rules, loops as compiled scans, and random keys, pytrees and Optax, each idea tied to the line of Kalman code it explains. Part II is five Kalman chapters: a first filter in NumPy on a simulated vehicle, the linear, extended and unscented filters in JAX, a neural network that learns the unmodelled dynamics from inside the filter, the same forecaster on a year of real air-quality data, and a first-order filter in C. Every demo runs in the browser, every number is checked against JAX or the original code, and the pitfalls found on the way, from the unscented filter's float32 failure to a function that recompiles on every call, are explained.",
    topics: ['Kalman Filtering', 'JAX', 'Automatic Differentiation', 'Compilers', 'Numerics', 'C'],
    prerequisites: 'Python and a little NumPy for Part I (no JAX assumed); linear algebra and basic probability for Part II',
    level: 'Intermediate',
    added: '2026-10-27T12:00',
    href: '/tutorials/kalman-jax/index.html',
    cover: {
      src: '/tutorials/kalman-jax/cover.png',
      alt: 'A noisy position track as grey dots, the true position in black and the Kalman filter estimate in blue following it closely through the noise',
    },
    draft: false,
  },
  {
    title: 'Satellite Pass Planning from Scratch',
    description:
      "A ten-chapter interactive course built from the author's satellite-pass-planning repository, one concept per chapter, from Newton's law to an optimality proof. Part one builds the physics: a circular orbit integrated step by step, the frames and rotations that place it in space, the rotating Earth and its ground tracks, and the geometry that decides when a satellite can see a target. Part two turns that into a planning problem for a small constellation listening to maritime targets: opportunities, reconfiguration times, power and memory budgets, and an independent checker. Part three solves it four ways, a greedy rule, constraint programming with CP-SAT, a big-M MILP with HiGHS and a rolling horizon, and reads the benchmark critically. The model runs live in the browser, ported line for line from the Python, and every number is checked against it.",
    topics: ['Orbital Mechanics', 'Scheduling', 'Constraint Programming', 'CP-SAT', 'Integer Programming', 'Python'],
    prerequisites: 'Python, high-school physics and a little linear algebra; no orbital mechanics or optimisation assumed',
    level: 'Intermediate',
    added: '2026-10-30T12:00',
    href: '/tutorials/satellite-pass-planning/index.html',
    cover: {
      src: '/tutorials/satellite-pass-planning/cover.png',
      alt: 'Ground tracks of four satellites over one revolution on a world map grid, crossing ten maritime areas whose targets are drawn as orange dots',
    },
    draft: false,
  },
  {
    title: 'Which Job Should the Machine Do Next?',
    description:
      'A ten-chapter course on dynamic scheduling, from the first definitions to a working system. What a schedule is and how to measure it; when a simple rule is provably optimal (exchange arguments) and why total tardiness with changeovers is NP-hard; the flexible job shop and its disjunctive graph; discrete-event simulation with Poisson arrivals, breakdowns and Little\'s law; dispatching rules as priority indices; a constraint-programming model solved with CP-SAT and how the solver proves optimality; re-planning on a rolling horizon; a reinforcement-learning dispatcher; and a fair benchmark with paired comparisons and the bootstrap. Each chapter derives its mathematics, has live demos and exercises with solutions, and every number is printed by a script you can run.',
    topics: ['Scheduling', 'Simulation', 'Constraint Programming', 'CP-SAT', 'Reinforcement Learning', 'Statistics', 'Python'],
    prerequisites: 'No background in scheduling needed; Python, basic probability and linear inequalities help',
    level: 'Intermediate',
    added: '2026-11-13T17:00',
    href: '/tutorials/jobshop-digital-twin/index.html',
    cover: {
      src: '/tutorials/jobshop-digital-twin/cover.png',
      alt: 'Four hours of a simulated workshop schedule: one lane per machine, orders coloured by product family, grey colour changes between them, and hatched breakdowns',
    },
    draft: false,
  },
  {
    title: 'Finding the Source',
    description:
      "An eighteen-chapter interactive course built from the author's book on source-term estimation: eight sensors detect a substance drifting downwind, and you work out where it was released and how much is being emitted. It starts with the transport equation, the Gaussian plume and a finite-difference solver, then turns to the inverse problem: least squares, Bayesian inference, adjoint solves and a posterior computed on a grid. Neural networks are introduced from a single neuron, followed by physics-informed networks, DeepONet, reduced bases and Gaussian processes, and a chapter that compares the main methods on the same test releases. The last chapters cover wrong physics, where to put the sensors, and the Project Prairie Grass field data. Every chapter has interactive figures, a worked example, practice problems with solutions and a quiz, and the full book is included as a PDF.",
    topics: ['Inverse Problems', 'Bayesian Inference', 'Atmospheric Dispersion', 'PINNs', 'DeepONet', 'Experiment Design'],
    prerequisites: 'Calculus in several variables, linear algebra, basic probability and a little Python; no PDEs, inverse problems or machine learning assumed',
    level: 'Intermediate',
    added: '2026-12-22T12:00',
    href: '/tutorials/finding-the-source/index.html',
    cover: {
      src: '/tutorials/finding-the-source/cover.png',
      alt: 'A plume drifting downwind past eight sensors, with an orange cloud of plausible release points stretched along the wind around the true source',
    },
    draft: false,
  },
];
