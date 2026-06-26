using System.Text.Json;

namespace BayesOpt;

/// <summary>One parameter's name and inclusive range, as read from config.</summary>
public sealed class ParameterSpec
{
    public string Name { get; set; } = "";
    public double Min { get; set; }
    public double Max { get; set; }
}

/// <summary>
/// Single source of truth for a run: the watched results file, the goal, the tuning
/// options, and the parameters with their ranges. Loaded from a JSON file so nothing
/// (names, ranges) is hard-coded in source.
/// </summary>
public sealed class OptimizerConfig
{
    public string ResultsFile { get; set; } = "results.txt";
    public string Goal { get; set; } = "Maximize";
    public int InitialSamples { get; set; } = 8;
    public double NoiseVariance { get; set; } = 1e-6;
    public int? Seed { get; set; }
    public List<ParameterSpec> Parameters { get; set; } = new();

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNameCaseInsensitive = true,
        ReadCommentHandling = JsonCommentHandling.Skip,
        AllowTrailingCommas = true,
        WriteIndented = true,
    };

    /// <summary>Load and validate a config file.</summary>
    public static OptimizerConfig Load(string path)
    {
        string json = File.ReadAllText(path);
        var config = JsonSerializer.Deserialize<OptimizerConfig>(json, JsonOptions)
                     ?? throw new InvalidOperationException($"Config '{path}' is empty or invalid.");
        config.Validate(path);
        return config;
    }

    /// <summary>Load the config, or write a default one (and return it) if the file is missing.</summary>
    public static OptimizerConfig LoadOrCreateDefault(string path)
    {
        if (File.Exists(path))
            return Load(path);

        var def = CreateDefault();
        File.WriteAllText(path, JsonSerializer.Serialize(def, JsonOptions));
        Console.WriteLine($"No config found — wrote a default to '{path}'. Edit it to set your parameters/ranges.");
        return def;
    }

    public static OptimizerConfig CreateDefault() => new()
    {
        ResultsFile = "results.txt",
        Goal = "Maximize",
        InitialSamples = 8,
        Parameters =
        {
            new ParameterSpec { Name = "angle", Min = 0, Max = 360 },
            new ParameterSpec { Name = "distance", Min = 1, Max = 1300 },
        },
    };

    public void Validate(string path)
    {
        if (Parameters is null || Parameters.Count == 0)
            throw new InvalidOperationException($"Config '{path}' must define at least one parameter.");

        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var p in Parameters)
        {
            if (string.IsNullOrWhiteSpace(p.Name))
                throw new InvalidOperationException($"Config '{path}': a parameter is missing a name.");
            if (!seen.Add(p.Name))
                throw new InvalidOperationException($"Config '{path}': duplicate parameter name '{p.Name}'.");
            if (!(p.Min < p.Max))
                throw new InvalidOperationException($"Config '{path}': parameter '{p.Name}' needs min < max.");
        }

        if (string.IsNullOrWhiteSpace(ResultsFile))
            throw new InvalidOperationException($"Config '{path}': resultsFile is required.");
        _ = BuildGoal(); // throws on an unknown goal
    }

    public Parameter[] BuildParameters()
        => Parameters.Select(p => new Parameter(p.Name, p.Min, p.Max)).ToArray();

    public OptimizationGoal BuildGoal()
        => Enum.TryParse<OptimizationGoal>(Goal, ignoreCase: true, out var g)
            ? g
            : throw new InvalidOperationException($"Unknown goal '{Goal}'. Use \"Maximize\" or \"Minimize\".");

    public BayesianOptimizerOptions BuildOptions()
        => new() { InitialSamples = InitialSamples, NoiseVariance = NoiseVariance, Seed = Seed };
}
