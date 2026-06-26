namespace BayesOpt;

/// <summary>
/// High-accuracy, numerically-stable special functions used by the acquisition
/// function. The error-function family is computed with a cancellation-free power
/// series (small argument) and a Lentz continued fraction (large argument), giving
/// ~1e-13 relative accuracy across the range. Expected Improvement is evaluated in
/// log-space so it never underflows to zero — which is what keeps the optimizer
/// making progress in well-explored or late-stage regions.
/// </summary>
internal static class SpecialFunctions
{
    private const double SqrtPi = 1.7724538509055160273;       // √π
    private const double TwoOverSqrtPi = 1.1283791670955125739; // 2/√π
    private const double Sqrt2 = 1.4142135623730951;            // √2
    private const double LogSqrt2Pi = 0.91893853320467274178;   // ½·log(2π)
    private const double LogPiOver2Half = 0.22579135264472733;  // ½·log(π/2)
    private const double SeriesCutoff = 4.0;

    /// <summary>Error function erf(x), accurate to ~1e-13.</summary>
    public static double Erf(double x)
    {
        if (Math.Abs(x) < SeriesCutoff) return ErfSeries(x);
        return x > 0 ? 1.0 - Erfc(x) : Erfc(-x) - 1.0;
    }

    /// <summary>Complementary error function erfc(x) = 1 − erf(x).</summary>
    public static double Erfc(double x)
    {
        if (x < 0) return 2.0 - Erfc(-x);
        if (x < SeriesCutoff) return 1.0 - ErfSeries(x);
        return ErfcxCf(x) * Math.Exp(-x * x);
    }

    /// <summary>Scaled complementary error function erfcx(x) = exp(x²)·erfc(x), x ≥ 0.</summary>
    public static double Erfcx(double x)
    {
        if (x < 0) throw new ArgumentOutOfRangeException(nameof(x), "Erfcx is only used for x >= 0.");
        if (x < SeriesCutoff) return (1.0 - ErfSeries(x)) * Math.Exp(x * x);
        return ErfcxCf(x);
    }

    /// <summary>log(erfcx(x)) for x ≥ 0, without overflow.</summary>
    public static double LogErfcx(double x) => Math.Log(Erfcx(x));

    /// <summary>Standard normal probability density φ(z).</summary>
    public static double NormalPdf(double z) => Math.Exp(-0.5 * z * z) / (Sqrt2 * SqrtPi);

    /// <summary>Standard normal cumulative distribution Φ(z).</summary>
    public static double NormalCdf(double z) => 0.5 * Erfc(-z / Sqrt2);

    /// <summary>
    /// log of Expected Improvement for a maximization problem:
    /// log E[max(f − incumbent, 0)] under f ~ N(mean, std²).
    /// Stable for the full range of z, so the acquisition signal never collapses to 0.
    /// </summary>
    public static double LogExpectedImprovement(double mean, double std, double incumbent, double xi)
    {
        double improvement = mean - incumbent - xi;
        if (std <= 1e-300)
            return improvement > 0 ? Math.Log(improvement) : double.NegativeInfinity;

        double z = improvement / std;
        return Math.Log(std) + LogEiHelper(z);
    }

    /// <summary>log(φ(z) + z·Φ(z)); the standard "log h" function used by Log-EI.</summary>
    private static double LogEiHelper(double z)
    {
        if (z > -1.0)
        {
            double h = NormalPdf(z) + z * NormalCdf(z);
            return Math.Log(Math.Max(h, double.Epsilon));
        }

        // Tail region: use the erfcx-based identity to avoid catastrophic cancellation.
        // log h(z) = -z²/2 - ½log(2π) + log1mexp( ½log(π/2) + log|z| + log erfcx(-z/√2) )
        if (z > -1e8)
        {
            double inner = LogPiOver2Half + Math.Log(-z) + LogErfcx(-z / Sqrt2);
            return -0.5 * z * z - LogSqrt2Pi + Log1MExp(Math.Min(inner, -double.Epsilon));
        }

        // Far tail asymptotic: 1 − √π·a·erfcx(a) → 1/z².
        return -0.5 * z * z - LogSqrt2Pi - 2.0 * Math.Log(-z);
    }

    /// <summary>Cancellation-free power series for erf(x): valid for all x, used for |x| &lt; 4.</summary>
    private static double ErfSeries(double x)
    {
        // erf(x) = (2/√π)·e^{-x²}·Σ_{n≥0} term_n, term_0 = x, term_n = term_{n-1}·2x²/(2n+1).
        double twoXsq = 2.0 * x * x;
        double term = x;
        double sum = x;
        for (int n = 1; n < 2000; n++)
        {
            term *= twoXsq / (2 * n + 1);
            sum += term;
            if (Math.Abs(term) <= Math.Abs(sum) * 1e-17) break;
        }
        return TwoOverSqrtPi * Math.Exp(-x * x) * sum;
    }

    /// <summary>
    /// erfcx(x) via the Laplace continued fraction (modified Lentz), x &gt; 0:
    /// erfcx(x) = (1/√π) · 1/(x + (1/2)/(x + 1/(x + (3/2)/(x + …)))).
    /// </summary>
    private static double ErfcxCf(double x)
    {
        const double tiny = 1e-300;
        double f = x;                 // b0 = x
        if (Math.Abs(f) < tiny) f = tiny;
        double c = f;
        double d = 0.0;

        for (int k = 1; k < 10000; k++)
        {
            double a = 0.5 * k;       // partial numerator a_k = k/2
            d = x + a * d;
            if (Math.Abs(d) < tiny) d = tiny;
            d = 1.0 / d;
            c = x + a / c;
            if (Math.Abs(c) < tiny) c = tiny;
            double delta = c * d;
            f *= delta;
            if (Math.Abs(delta - 1.0) < 1e-16) break;
        }

        return 1.0 / (SqrtPi * f);
    }

    /// <summary>log(1 − exp(t)) for t ≤ 0, evaluated stably.</summary>
    private static double Log1MExp(double t)
    {
        if (t >= 0) return double.NegativeInfinity;
        return t > -0.6931471805599453 // -ln 2
            ? Math.Log(-Expm1(t))
            : Log1p(-Math.Exp(t));
    }

    private static double Expm1(double x)
    {
        if (Math.Abs(x) < 1e-5) return x * (1.0 + 0.5 * x * (1.0 + x / 3.0));
        return Math.Exp(x) - 1.0;
    }

    private static double Log1p(double x)
    {
        if (Math.Abs(x) < 1e-8) return x * (1.0 - 0.5 * x);
        return Math.Log(1.0 + x);
    }
}
