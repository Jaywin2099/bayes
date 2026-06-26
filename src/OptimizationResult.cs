namespace BayesOpt;

/// <summary>Whether the objective should be driven up or down.</summary>
public enum OptimizationGoal
{
    Maximize,
    Minimize
}

/// <summary>A single objective evaluation recorded during a run.</summary>
public sealed record Evaluation(
    IReadOnlyDictionary<string, double> Parameters,
    double Value,
    int Iteration);

/// <summary>The outcome of a Bayesian optimization run.</summary>
public sealed class OptimizationResult
{
    /// <summary>Best parameter set found, keyed by parameter name.</summary>
    public IReadOnlyDictionary<string, double> BestParameters { get; }

    /// <summary>Best parameter values in declaration order.</summary>
    public IReadOnlyList<double> BestParameterValues { get; }

    /// <summary>The maximized objective value (already converted back if Minimize was used).</summary>
    public double BestValue { get; }

    /// <summary>Every evaluation performed, in chronological order.</summary>
    public IReadOnlyList<Evaluation> History { get; }

    public OptimizationResult(
        IReadOnlyDictionary<string, double> bestParameters,
        IReadOnlyList<double> bestParameterValues,
        double bestValue,
        IReadOnlyList<Evaluation> history)
    {
        BestParameters = bestParameters;
        BestParameterValues = bestParameterValues;
        BestValue = bestValue;
        History = history;
    }

    public override string ToString()
    {
        var pairs = string.Join(", ", BestParameters.Select(kv => $"{kv.Key}={kv.Value:0.####}"));
        return $"Best value {BestValue:0.######} at [{pairs}] after {History.Count} evaluations";
    }
}
