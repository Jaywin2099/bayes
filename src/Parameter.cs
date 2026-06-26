namespace BayesOpt;

/// <summary>
/// A single continuous search dimension with an inclusive [Min, Max] range.
/// </summary>
public sealed class Parameter
{
    public string Name { get; }
    public double Min { get; }
    public double Max { get; }

    public Parameter(string name, double min, double max)
    {
        if (string.IsNullOrWhiteSpace(name))
            throw new ArgumentException("Parameter name is required.", nameof(name));
        if (!(min < max))
            throw new ArgumentException($"Parameter '{name}': Min ({min}) must be < Max ({max}).");

        Name = name;
        Min = min;
        Max = max;
    }

    public double Range => Max - Min;

    /// <summary>Map an actual value into the unit interval [0, 1].</summary>
    public double Normalize(double value) => (value - Min) / Range;

    /// <summary>Map a unit-interval value [0, 1] back to the actual range.</summary>
    public double Denormalize(double unit) => Min + unit * Range;
}
