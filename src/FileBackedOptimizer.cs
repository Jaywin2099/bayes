using System.Globalization;

namespace BayesOpt;

/// <summary>
/// File-backed ask-tell loop. Keeps no state between calls: each call to <see cref="GetNextPoint"/>
/// re-reads a results text file (the one you append to after every measurement), rebuilds the model
/// from those results, and returns the next point to evaluate. The file is the single source of
/// truth, so the optimization is fully resumable and crash-safe.
///
/// Results file format — one observation per line, the parameters first (in declared order)
/// followed by the measured objective value, separated by commas or whitespace:
/// <code>
///   # angle, distance, value      (optional header / comment line)
///   210.3, 539.8, 0.9876
///   90.1,  1000,   0.5421
/// </code>
/// Blank lines, lines starting with '#' or '//', and non-numeric (header) lines are ignored.
/// </summary>
public sealed class FileBackedOptimizer
{
    private readonly Parameter[] _parameters;
    private readonly OptimizationGoal _goal;
    private readonly BayesianOptimizerOptions _options;

    public FileBackedOptimizer(
        IEnumerable<Parameter> parameters,
        OptimizationGoal goal = OptimizationGoal.Maximize,
        BayesianOptimizerOptions? options = null)
    {
        _parameters = parameters?.ToArray() ?? throw new ArgumentNullException(nameof(parameters));
        if (_parameters.Length == 0)
            throw new ArgumentException("At least one parameter is required.", nameof(parameters));
        _goal = goal;
        _options = options ?? new BayesianOptimizerOptions();
    }

    public IReadOnlyList<Parameter> Parameters => _parameters;

    /// <summary>
    /// Read all results from <paramref name="resultsFilePath"/> and return the next point to evaluate.
    /// A missing file is treated as "no results yet" (you get the first exploration point).
    /// </summary>
    public SuggestedPoint GetNextPoint(string resultsFilePath)
    {
        if (string.IsNullOrWhiteSpace(resultsFilePath))
            throw new ArgumentException("A results file path is required.", nameof(resultsFilePath));

        var observations = ReadObservations(resultsFilePath);
        return NextFromObservations(observations);
    }

    /// <summary>
    /// Compute the next point from observations you have already read (e.g. a file watcher that
    /// parsed the file once). Equivalent to <see cref="GetNextPoint"/> without re-reading the file.
    /// </summary>
    public SuggestedPoint NextFromObservations(IReadOnlyList<(double[] Parameters, double Value)> observations)
    {
        ArgumentNullException.ThrowIfNull(observations);

        var study = new BayesianStudy(_parameters, _goal, _options);
        if (observations.Count > 0)
            study.AddObservations(observations);

        Trial trial = study.Suggest();

        bool hasBest = study.HasObservations;
        double bestValue = hasBest ? study.BestValue : 0.0;
        IReadOnlyDictionary<string, double>? bestParams = hasBest ? study.BestParameters : null;

        return new SuggestedPoint(_parameters, trial.Values, observations.Count, hasBest, bestValue, bestParams);
    }

    /// <summary>
    /// Append a measured result in the canonical format (creating the file with a header if needed).
    /// Use this from your loop, or append lines yourself — any compatible format is read back fine.
    /// </summary>
    public void AppendResult(string resultsFilePath, double[] parameterValues, double objectiveValue)
    {
        if (parameterValues is null || parameterValues.Length != _parameters.Length)
            throw new ArgumentException($"Expected {_parameters.Length} parameter value(s).", nameof(parameterValues));

        bool isNew = !File.Exists(resultsFilePath) || new FileInfo(resultsFilePath).Length == 0;
        using var writer = new StreamWriter(resultsFilePath, append: true);
        if (isNew)
            writer.WriteLine("# " + string.Join(", ", _parameters.Select(p => p.Name)) + ", value");

        var cells = parameterValues
            .Select(v => v.ToString("R", CultureInfo.InvariantCulture))
            .Append(objectiveValue.ToString("R", CultureInfo.InvariantCulture));
        writer.WriteLine(string.Join(", ", cells));
    }

    /// <summary>Append the result for a suggested point.</summary>
    public void AppendResult(string resultsFilePath, SuggestedPoint point, double objectiveValue)
        => AppendResult(resultsFilePath, point.Values, objectiveValue);

    /// <summary>Parse the results file into observations (parameters + measured value).</summary>
    public IReadOnlyList<(double[] Parameters, double Value)> ReadObservations(string resultsFilePath)
    {
        var result = new List<(double[], double)>();
        if (!File.Exists(resultsFilePath)) return result;

        int dim = _parameters.Length;
        int lineNo = 0;
        foreach (string raw in File.ReadLines(resultsFilePath))
        {
            lineNo++;
            string line = raw.Trim();
            if (line.Length == 0 || line.StartsWith('#') || line.StartsWith("//")) continue;

            string[] tokens = line.Split(new[] { ',', ' ', '\t', ';' }, StringSplitOptions.RemoveEmptyEntries);
            if (tokens.Length == 0) continue;

            // Header / non-numeric lines are skipped silently.
            if (!double.TryParse(tokens[0], NumberStyles.Float, CultureInfo.InvariantCulture, out _))
                continue;

            if (tokens.Length < dim + 1)
                throw new FormatException(
                    $"{resultsFilePath}:{lineNo}: expected {dim} parameter value(s) followed by the objective value, " +
                    $"but found {tokens.Length} number(s).");

            var ps = new double[dim];
            for (int d = 0; d < dim; d++)
                ps[d] = ParseCell(tokens[d], resultsFilePath, lineNo);
            double value = ParseCell(tokens[dim], resultsFilePath, lineNo);
            result.Add((ps, value));
        }
        return result;
    }

    private static double ParseCell(string token, string path, int lineNo)
    {
        if (!double.TryParse(token, NumberStyles.Float, CultureInfo.InvariantCulture, out double v))
            throw new FormatException($"{path}:{lineNo}: could not parse '{token}' as a number.");
        return v;
    }
}

/// <summary>The next point to evaluate, plus a snapshot of the best result seen so far.</summary>
public sealed class SuggestedPoint
{
    private readonly Parameter[] _parameters;

    /// <summary>Parameter values to evaluate next, in declared order.</summary>
    public double[] Values { get; }

    /// <summary>The same values keyed by parameter name.</summary>
    public IReadOnlyDictionary<string, double> Parameters { get; }

    /// <summary>How many prior results were read from the file to produce this suggestion.</summary>
    public int ObservationsUsed { get; }

    /// <summary>Whether any prior results existed (false on the very first call).</summary>
    public bool HasBestSoFar { get; }

    /// <summary>Best objective value observed so far (only meaningful if <see cref="HasBestSoFar"/>).</summary>
    public double BestValueSoFar { get; }

    /// <summary>Parameters of the best result so far (null on the very first call).</summary>
    public IReadOnlyDictionary<string, double>? BestParametersSoFar { get; }

    internal SuggestedPoint(
        Parameter[] parameters,
        double[] values,
        int observationsUsed,
        bool hasBest,
        double bestValue,
        IReadOnlyDictionary<string, double>? bestParams)
    {
        _parameters = parameters;
        Values = values;
        ObservationsUsed = observationsUsed;
        HasBestSoFar = hasBest;
        BestValueSoFar = bestValue;
        BestParametersSoFar = bestParams;

        var dict = new Dictionary<string, double>(parameters.Length);
        for (int i = 0; i < parameters.Length; i++) dict[parameters[i].Name] = values[i];
        Parameters = dict;
    }

    public double this[string name] => Parameters[name];

    /// <summary>The parameter values formatted as a CSV row (no value column).</summary>
    public string ToCsv() => string.Join(", ", Values.Select(v => v.ToString("0.######", CultureInfo.InvariantCulture)));

    public override string ToString()
    {
        var pairs = string.Join(", ", _parameters.Select(p => $"{p.Name}={Parameters[p.Name]:0.####}"));
        return $"Next point: [{pairs}] (from {ObservationsUsed} prior result(s))";
    }
}
