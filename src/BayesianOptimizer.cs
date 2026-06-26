namespace BayesOpt;

/// <summary>
/// Convenience driver around <see cref="BayesianStudy"/> for the common case where you can
/// hand the optimizer an objective function f(parameters) -> value and a fixed evaluation budget.
///
/// Use the synchronous <see cref="Maximize"/> / <see cref="Minimize"/> for a simple sequential
/// loop, or the *Async variants to evaluate several points concurrently — while one batch of
/// points is being collected, the surrogate model and acquisition for the next point are computed
/// in the background (use a concurrency >= 2 to actually overlap the two).
///
/// For full manual control (e.g. driving real hardware), call <see cref="CreateStudy"/> and use
/// the ask-tell <see cref="BayesianStudy.Suggest"/> / <see cref="BayesianStudy.Observe(Trial,double)"/> API directly.
/// </summary>
public sealed class BayesianOptimizer
{
    private readonly Parameter[] _parameters;
    private readonly BayesianOptimizerOptions _options;

    public BayesianOptimizer(IEnumerable<Parameter> parameters, BayesianOptimizerOptions? options = null)
    {
        _parameters = parameters?.ToArray() ?? throw new ArgumentNullException(nameof(parameters));
        if (_parameters.Length == 0)
            throw new ArgumentException("At least one parameter is required.", nameof(parameters));
        _options = options ?? new BayesianOptimizerOptions();
    }

    /// <summary>Create an ask-tell study for manual / background-driven optimization.</summary>
    public BayesianStudy CreateStudy(OptimizationGoal goal = OptimizationGoal.Maximize)
        => new(_parameters, goal, _options);

    // ---------------- synchronous ----------------

    /// <summary>Run <paramref name="maxEvaluations"/> sequential evaluations to maximize the objective.</summary>
    public OptimizationResult Maximize(Func<double[], double> objective, int maxEvaluations)
        => RunSequential(objective, OptimizationGoal.Maximize, maxEvaluations);

    /// <summary>Run <paramref name="maxEvaluations"/> sequential evaluations to minimize the objective.</summary>
    public OptimizationResult Minimize(Func<double[], double> objective, int maxEvaluations)
        => RunSequential(objective, OptimizationGoal.Minimize, maxEvaluations);

    private OptimizationResult RunSequential(Func<double[], double> objective, OptimizationGoal goal, int maxEvaluations)
    {
        ArgumentNullException.ThrowIfNull(objective);
        if (maxEvaluations < 1) throw new ArgumentException("maxEvaluations must be at least 1.");

        var study = new BayesianStudy(_parameters, goal, _options);
        for (int i = 0; i < maxEvaluations; i++)
        {
            Trial trial = study.Suggest();
            double value = objective(trial.Values);
            study.Observe(trial, value);
        }
        return study.Result();
    }

    // ---------------- asynchronous / parallel ----------------

    public Task<OptimizationResult> MaximizeAsync(
        Func<double[], double> objective, int maxEvaluations, int maxConcurrency = 1, CancellationToken ct = default)
        => RunParallel((x, c) => Task.Run(() => objective(x), c), OptimizationGoal.Maximize, maxEvaluations, maxConcurrency, ct);

    public Task<OptimizationResult> MaximizeAsync(
        Func<double[], CancellationToken, Task<double>> objective, int maxEvaluations, int maxConcurrency = 1, CancellationToken ct = default)
        => RunParallel(objective, OptimizationGoal.Maximize, maxEvaluations, maxConcurrency, ct);

    public Task<OptimizationResult> MinimizeAsync(
        Func<double[], double> objective, int maxEvaluations, int maxConcurrency = 1, CancellationToken ct = default)
        => RunParallel((x, c) => Task.Run(() => objective(x), c), OptimizationGoal.Minimize, maxEvaluations, maxConcurrency, ct);

    public Task<OptimizationResult> MinimizeAsync(
        Func<double[], CancellationToken, Task<double>> objective, int maxEvaluations, int maxConcurrency = 1, CancellationToken ct = default)
        => RunParallel(objective, OptimizationGoal.Minimize, maxEvaluations, maxConcurrency, ct);

    private async Task<OptimizationResult> RunParallel(
        Func<double[], CancellationToken, Task<double>> objective,
        OptimizationGoal goal,
        int maxEvaluations,
        int maxConcurrency,
        CancellationToken ct)
    {
        ArgumentNullException.ThrowIfNull(objective);
        if (maxEvaluations < 1) throw new ArgumentException("maxEvaluations must be at least 1.");
        if (maxConcurrency < 1) throw new ArgumentException("maxConcurrency must be at least 1.");

        var study = new BayesianStudy(_parameters, goal, _options);
        using var slots = new SemaphoreSlim(maxConcurrency);
        var inFlight = new List<Task>(maxEvaluations);

        for (int i = 0; i < maxEvaluations; i++)
        {
            await slots.WaitAsync(ct).ConfigureAwait(false);

            Trial trial;
            try
            {
                // Computing the next suggestion here overlaps with the evaluations still in flight.
                trial = study.Suggest();
            }
            catch
            {
                slots.Release();
                throw;
            }

            inFlight.Add(Task.Run(async () =>
            {
                try
                {
                    double value = await objective(trial.Values, ct).ConfigureAwait(false);
                    study.Observe(trial, value);
                }
                finally
                {
                    slots.Release();
                }
            }, ct));
        }

        await Task.WhenAll(inFlight).ConfigureAwait(false);
        return study.Result();
    }
}
