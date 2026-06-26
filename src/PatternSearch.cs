namespace BayesOpt;

/// <summary>
/// Derivative-free compass/pattern search for maximizing a cheap function over a box.
/// Used to polish both the acquisition-function maximum and the GP hyperparameters —
/// the surrogate work is cheap relative to a physical measurement, so we spend it here
/// to make every proposed point count.
/// </summary>
internal static class PatternSearch
{
    /// <summary>
    /// Hill-climb from <paramref name="start"/> within [lo, hi]. Step sizes are a fraction
    /// of each dimension's range and shrink on stalls until below <paramref name="minStepFraction"/>.
    /// </summary>
    public static (double[] Point, double Value) Maximize(
        Func<double[], double> f,
        double[] start,
        double[] lo,
        double[] hi,
        double initStepFraction = 0.25,
        double minStepFraction = 1e-4)
    {
        int d = start.Length;
        var x = (double[])start.Clone();
        double fx = f(x);
        double step = initStepFraction;

        while (step > minStepFraction)
        {
            bool improved = false;
            for (int i = 0; i < d; i++)
            {
                double delta = step * (hi[i] - lo[i]);
                for (int dir = 0; dir < 2; dir++)
                {
                    double s = dir == 0 ? delta : -delta;
                    var cand = (double[])x.Clone();
                    cand[i] = Math.Clamp(cand[i] + s, lo[i], hi[i]);
                    if (cand[i] == x[i]) continue;

                    double fc = f(cand);
                    if (fc > fx)
                    {
                        x = cand;
                        fx = fc;
                        improved = true;
                    }
                }
            }

            if (!improved) step *= 0.5;
        }

        return (x, fx);
    }
}
