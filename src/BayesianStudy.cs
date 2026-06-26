namespace BayesOpt;

/// <summary>Tunables for a Bayesian optimization run. All have sensible defaults.</summary>
public sealed class BayesianOptimizerOptions
{
    /// <summary>Number of initial space-filling (Latin hypercube) samples before the model takes over.</summary>
    public int InitialSamples { get; set; } = 8;

    /// <summary>Random candidate points used to seed the acquisition search each iteration.</summary>
    public int AcquisitionRandomSamples { get; set; } = 2048;

    /// <summary>Local refinements (pattern-search restarts) from the best random candidates.</summary>
    public int AcquisitionRestarts { get; set; } = 8;

    /// <summary>Exploration offset added to the incumbent in Expected Improvement (objective units).</summary>
    public double ExplorationXi { get; set; } = 0.0;

    /// <summary>Observation noise variance (standardized scale). Raise if the objective is noisy.</summary>
    public double NoiseVariance { get; set; } = 1e-6;

    /// <summary>Fit kernel length scales / signal variance by maximizing marginal likelihood.</summary>
    public bool OptimizeHyperparameters { get; set; } = true;

    /// <summary>Length scale (normalized [0,1] space) used when hyperparameter fitting is disabled.</summary>
    public double DefaultLengthScale { get; set; } = 0.3;

    /// <summary>Optional RNG seed for reproducible runs.</summary>
    public int? Seed { get; set; }

    /// <summary>Optional callback invoked after every observation is recorded.</summary>
    public Action<Evaluation>? OnEvaluation { get; set; }
}

/// <summary>A point proposed by <see cref="BayesianStudy.Suggest"/>, awaiting its measured value.</summary>
public sealed class Trial
{
    public IReadOnlyDictionary<string, double> Parameters { get; }
    public double[] Values { get; }
    internal double[] Normalized { get; }
    internal long Id { get; }

    internal Trial(long id, double[] normalized, double[] values, IReadOnlyDictionary<string, double> parameters)
    {
        Id = id;
        Normalized = normalized;
        Values = values;
        Parameters = parameters;
    }
}

/// <summary>
/// Thread-safe ask-tell Bayesian optimization engine. Call <see cref="Suggest"/> to get the
/// next point to evaluate (your expensive/physical process), then <see cref="Observe(Trial,double)"/>
/// to report the result. Suggestions account for still-pending (in-flight) trials via a
/// constant-liar imputation, so model "processing" can run while points are being collected
/// in the background. Maximizes by default; pass <see cref="OptimizationGoal.Minimize"/> to minimize.
/// </summary>
public sealed class BayesianStudy
{
    private static readonly double[] LengthScaleStarts = { 0.15, 0.3, 0.6, 1.0 };
    private static readonly double[] SignalVarStarts = { 0.5, 1.0, 2.0 };

    private readonly Parameter[] _parameters;
    private readonly BayesianOptimizerOptions _options;
    private readonly double _sign; // +1 maximize, -1 minimize (we always maximize internally)
    private readonly Random _rng;
    private readonly object _lock = new();

    private readonly List<double[]> _xNorm = new();   // observed inputs (normalized [0,1])
    private readonly List<double> _yInternal = new();  // observed values, sign-applied (maximize)
    private readonly List<Evaluation> _history = new();

    private readonly double[][] _lhs; // precomputed initial design
    private int _lhsDispensed;

    private readonly Dictionary<long, double[]> _pending = new(); // in-flight trials (normalized)
    private long _nextId;
    private long _lastTrialId = -1;

    public OptimizationGoal Goal { get; }

    public BayesianStudy(
        IEnumerable<Parameter> parameters,
        OptimizationGoal goal = OptimizationGoal.Maximize,
        BayesianOptimizerOptions? options = null)
    {
        _parameters = parameters?.ToArray() ?? throw new ArgumentNullException(nameof(parameters));
        if (_parameters.Length == 0)
            throw new ArgumentException("At least one parameter is required.", nameof(parameters));

        _options = options ?? new BayesianOptimizerOptions();
        if (_options.InitialSamples < 2)
            throw new ArgumentException("InitialSamples must be at least 2.");

        Goal = goal;
        _sign = goal == OptimizationGoal.Maximize ? 1.0 : -1.0;
        _rng = _options.Seed is int s ? new Random(s) : new Random();
        _lhs = LatinHypercube(_options.InitialSamples);
    }

    private int Dim => _parameters.Length;

    public int ObservationCount { get { lock (_lock) return _yInternal.Count; } }
    public bool HasObservations { get { lock (_lock) return _yInternal.Count > 0; } }
    public bool IsModelReady { get { lock (_lock) return _yInternal.Count >= _options.InitialSamples; } }

    // ---------------- ask ----------------

    /// <summary>Propose the next point to evaluate. The returned trial is marked pending until observed.</summary>
    public Trial Suggest()
    {
        double[][] realXs;
        double[] realYs;
        double[][] pending;
        double incumbent;

        lock (_lock)
        {
            if (_yInternal.Count < _options.InitialSamples)
            {
                int idx = Math.Min(_lhsDispensed, _lhs.Length - 1);
                _lhsDispensed++;
                return RegisterPendingLocked((double[])_lhs[idx].Clone());
            }

            incumbent = Max(_yInternal);
            realXs = _xNorm.ToArray();
            realYs = _yInternal.ToArray();
            pending = _pending.Values.ToArray();
        }

        // Heavy "processing" happens outside the lock so collection can proceed concurrently.
        var (gp, lengthScales, signalVar) = FitSurrogate(realXs, realYs);

        // Account for still-in-flight evaluations via Kriging Believer: impute each pending
        // point with the model's own predictive mean so we don't re-propose near it.
        GaussianProcess acqGp = gp;
        if (pending.Length > 0)
        {
            int n = realXs.Length + pending.Length;
            var augX = new double[n][];
            var augY = new double[n];
            for (int i = 0; i < realXs.Length; i++) { augX[i] = realXs[i]; augY[i] = realYs[i]; }
            for (int j = 0; j < pending.Length; j++)
            {
                augX[realXs.Length + j] = pending[j];
                augY[realXs.Length + j] = gp.Predict(pending[j]).Mean;
            }
            acqGp = BuildGp(augX, augY, lengthScales, signalVar);
        }

        double[] next = MaximizeAcquisition(acqGp, incumbent);

        lock (_lock)
        {
            return RegisterPendingLocked(next);
        }
    }

    private Trial RegisterPendingLocked(double[] normalized)
    {
        long id = _nextId++;
        _pending[id] = normalized;
        _lastTrialId = id;

        double[] values = Denormalize(normalized);
        return new Trial(id, normalized, values, ToDict(values));
    }

    // ---------------- tell ----------------

    /// <summary>Report the measured objective value for a previously suggested trial.</summary>
    public void Observe(Trial trial, double value)
    {
        ArgumentNullException.ThrowIfNull(trial);
        Evaluation ev;
        lock (_lock)
        {
            _pending.Remove(trial.Id);
            ev = AddObservationLocked(trial.Normalized, value);
        }
        _options.OnEvaluation?.Invoke(ev);
    }

    /// <summary>Report the measured value for the most recently suggested trial.</summary>
    public void Observe(double value)
    {
        Evaluation ev;
        lock (_lock)
        {
            if (_lastTrialId < 0 || !_pending.TryGetValue(_lastTrialId, out var norm))
                throw new InvalidOperationException("No pending suggestion to observe. Call Suggest() first.");
            _pending.Remove(_lastTrialId);
            ev = AddObservationLocked(norm, value);
        }
        _options.OnEvaluation?.Invoke(ev);
    }

    /// <summary>Report a measured value at explicit parameter values (resolves a nearby pending trial if any).</summary>
    public void Observe(double[] parameterValues, double value)
    {
        if (parameterValues is null || parameterValues.Length != Dim)
            throw new ArgumentException($"Expected {Dim} parameter values.", nameof(parameterValues));

        double[] norm = Normalize(parameterValues);
        Evaluation ev;
        lock (_lock)
        {
            ResolveNearestPendingLocked(norm);
            ev = AddObservationLocked(norm, value);
        }
        _options.OnEvaluation?.Invoke(ev);
    }

    public void Observe(IReadOnlyDictionary<string, double> parameters, double value)
    {
        ArgumentNullException.ThrowIfNull(parameters);
        var values = new double[Dim];
        for (int d = 0; d < Dim; d++)
        {
            if (!parameters.TryGetValue(_parameters[d].Name, out values[d]))
                throw new ArgumentException($"Missing parameter '{_parameters[d].Name}'.", nameof(parameters));
        }
        Observe(values, value);
    }

    /// <summary>Seed prior known results (e.g. to resume a campaign). These do not create pending trials.</summary>
    public void AddObservations(IEnumerable<(double[] Parameters, double Value)> data)
    {
        ArgumentNullException.ThrowIfNull(data);
        var evs = new List<Evaluation>();
        lock (_lock)
        {
            foreach (var (p, v) in data)
            {
                if (p is null || p.Length != Dim)
                    throw new ArgumentException($"Each observation needs {Dim} parameter values.");
                evs.Add(AddObservationLocked(Normalize(p), v));
                _lhsDispensed++; // seeded results consume initial-design slots, so Suggest advances correctly
            }
        }
        if (_options.OnEvaluation is { } cb)
            foreach (var ev in evs) cb(ev);
    }

    private Evaluation AddObservationLocked(double[] norm, double value)
    {
        _xNorm.Add(norm);
        _yInternal.Add(_sign * value);
        double[] actual = Denormalize(norm);
        var ev = new Evaluation(ToDict(actual), value, _history.Count + 1);
        _history.Add(ev);
        return ev;
    }

    private void ResolveNearestPendingLocked(double[] norm)
    {
        long bestId = -1;
        double bestDist = 1e-6; // tolerance in normalized space
        foreach (var kv in _pending)
        {
            double dist = 0;
            for (int d = 0; d < Dim; d++)
            {
                double diff = kv.Value[d] - norm[d];
                dist += diff * diff;
            }
            if (dist <= bestDist) { bestDist = dist; bestId = kv.Key; }
        }
        if (bestId >= 0) _pending.Remove(bestId);
    }

    // ---------------- results / diagnostics ----------------

    public double BestValue
    {
        get { lock (_lock) { RequireObservations(); return _sign * Max(_yInternal); } }
    }

    public IReadOnlyDictionary<string, double> BestParameters
    {
        get { lock (_lock) { return ToDict(Denormalize(_xNorm[ArgMaxLocked()])); } }
    }

    public double[] BestParameterValues
    {
        get { lock (_lock) { return Denormalize(_xNorm[ArgMaxLocked()]); } }
    }

    public IReadOnlyList<Evaluation> History
    {
        get { lock (_lock) return _history.ToArray(); }
    }

    public OptimizationResult Result()
    {
        lock (_lock)
        {
            int best = ArgMaxLocked();
            double[] actual = Denormalize(_xNorm[best]);
            return new OptimizationResult(ToDict(actual), actual, _sign * _yInternal[best], _history.ToArray());
        }
    }

    /// <summary>Posterior mean and standard deviation of the objective at a point (objective units).</summary>
    public (double Mean, double Std) Predict(double[] parameterValues)
    {
        double[][] xs;
        double[] ys;
        lock (_lock)
        {
            RequireObservations();
            xs = _xNorm.ToArray();
            ys = _yInternal.ToArray();
        }
        var (gp, _, _) = FitSurrogate(xs, ys);
        var (mean, std) = gp.Predict(Normalize(parameterValues));
        return (_sign * mean, std);
    }

    private int ArgMaxLocked()
    {
        RequireObservations();
        int best = 0;
        for (int i = 1; i < _yInternal.Count; i++)
            if (_yInternal[i] > _yInternal[best]) best = i;
        return best;
    }

    private void RequireObservations()
    {
        if (_yInternal.Count == 0)
            throw new InvalidOperationException("No observations yet.");
    }

    // ---------------- surrogate + acquisition ----------------

    private (GaussianProcess Gp, double[] LengthScales, double SignalVar) FitSurrogate(double[][] xs, double[] ys)
    {
        int d = Dim;

        if (!_options.OptimizeHyperparameters)
        {
            var ls0 = Filled(d, _options.DefaultLengthScale);
            return (BuildGp(xs, ys, ls0, 1.0), ls0, 1.0);
        }

        var lo = new double[d + 1];
        var hi = new double[d + 1];
        for (int i = 0; i < d; i++) { lo[i] = Math.Log(0.02); hi[i] = Math.Log(3.0); }
        lo[d] = Math.Log(0.05); hi[d] = Math.Log(20.0);

        double Lml(double[] theta)
        {
            var ls = new double[d];
            for (int i = 0; i < d; i++) ls[i] = Math.Exp(theta[i]);
            double sv = Math.Exp(theta[d]);
            try { return new GaussianProcess(xs, ys, ls, sv, _options.NoiseVariance).LogMarginalLikelihood(); }
            catch (InvalidOperationException) { return double.NegativeInfinity; }
        }

        double[]? bestTheta = null;
        double bestVal = double.NegativeInfinity;
        foreach (double sv in SignalVarStarts)
        {
            foreach (double ls in LengthScaleStarts)
            {
                var start = new double[d + 1];
                for (int i = 0; i < d; i++) start[i] = Math.Log(ls);
                start[d] = Math.Log(sv);

                var (theta, val) = PatternSearch.Maximize(Lml, start, lo, hi, 0.5, 0.03);
                if (val > bestVal) { bestVal = val; bestTheta = theta; }
            }
        }

        if (bestTheta is null) // every combination failed; fall back to a smooth, well-jittered GP
        {
            var ls = Filled(d, 0.4);
            return (BuildGp(xs, ys, ls, 1.0, noiseOverride: Math.Max(_options.NoiseVariance, 1e-3)), ls, 1.0);
        }

        var finalLs = new double[d];
        for (int i = 0; i < d; i++) finalLs[i] = Math.Exp(bestTheta[i]);
        double finalSv = Math.Exp(bestTheta[d]);
        return (BuildGp(xs, ys, finalLs, finalSv), finalLs, finalSv);
    }

    private GaussianProcess BuildGp(double[][] xs, double[] ys, double[] ls, double sv, double? noiseOverride = null)
        => new(xs, ys, ls, sv, noiseOverride ?? _options.NoiseVariance);

    private double[] MaximizeAcquisition(GaussianProcess gp, double incumbent)
    {
        double xi = _options.ExplorationXi;

        double LogEi(double[] p)
        {
            var (m, s) = gp.Predict(p);
            return SpecialFunctions.LogExpectedImprovement(m, s, incumbent, xi);
        }

        var (best, value) = OptimizeAcquisition(LogEi);
        if (double.IsFinite(value)) return best;

        // Degenerate case (no improvement signal anywhere): fall back to upper-confidence-bound exploration.
        double Ucb(double[] p)
        {
            var (m, s) = gp.Predict(p);
            return m + 2.0 * s;
        }
        return OptimizeAcquisition(Ucb).Point;
    }

    private (double[] Point, double Value) OptimizeAcquisition(Func<double[], double> acq)
    {
        int d = Dim;
        int n = Math.Max(_options.AcquisitionRandomSamples, _options.AcquisitionRestarts);

        var candidates = new (double[] P, double V)[n];
        for (int i = 0; i < n; i++)
        {
            var p = RandomUnitPoint();
            candidates[i] = (p, acq(p));
        }
        Array.Sort(candidates, (a, b) => b.V.CompareTo(a.V));

        double[] best = candidates[0].P;
        double bestV = candidates[0].V;

        var lo = new double[d];
        var hi = Filled(d, 1.0);
        int restarts = Math.Min(_options.AcquisitionRestarts, n);
        for (int r = 0; r < restarts; r++)
        {
            var (p, v) = PatternSearch.Maximize(acq, candidates[r].P, lo, hi, 0.2, 1e-3);
            if (v > bestV) { bestV = v; best = p; }
        }

        return (best, bestV);
    }

    // ---------------- helpers ----------------

    private double[][] LatinHypercube(int samples)
    {
        var result = new double[samples][];
        for (int i = 0; i < samples; i++) result[i] = new double[Dim];

        for (int d = 0; d < Dim; d++)
        {
            var perm = Enumerable.Range(0, samples).ToArray();
            for (int i = samples - 1; i > 0; i--)
            {
                int j = _rng.Next(i + 1);
                (perm[i], perm[j]) = (perm[j], perm[i]);
            }
            for (int i = 0; i < samples; i++)
                result[i][d] = (perm[i] + _rng.NextDouble()) / samples;
        }
        return result;
    }

    private double[] RandomUnitPoint()
    {
        var p = new double[Dim];
        lock (_rng) for (int d = 0; d < Dim; d++) p[d] = _rng.NextDouble();
        return p;
    }

    private double[] Denormalize(double[] unit)
    {
        var actual = new double[Dim];
        for (int d = 0; d < Dim; d++) actual[d] = _parameters[d].Denormalize(unit[d]);
        return actual;
    }

    private double[] Normalize(double[] actual)
    {
        var unit = new double[Dim];
        for (int d = 0; d < Dim; d++) unit[d] = _parameters[d].Normalize(actual[d]);
        return unit;
    }

    private Dictionary<string, double> ToDict(double[] actual)
    {
        var dict = new Dictionary<string, double>(Dim);
        for (int d = 0; d < Dim; d++) dict[_parameters[d].Name] = actual[d];
        return dict;
    }

    private static double[] Filled(int n, double value)
    {
        var a = new double[n];
        Array.Fill(a, value);
        return a;
    }

    private static double Max(List<double> values)
    {
        double m = values[0];
        for (int i = 1; i < values.Count; i++) if (values[i] > m) m = values[i];
        return m;
    }
}
