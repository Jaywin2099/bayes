namespace BayesOpt;

/// <summary>
/// Gaussian Process regression with an anisotropic squared-exponential (RBF) kernel.
/// Inputs are expected to live in the unit hypercube [0,1]^d; targets are standardized
/// internally for numerical stability. Used as the surrogate model in Bayesian optimization.
/// </summary>
internal sealed class GaussianProcess
{
    private readonly double[][] _x;     // training inputs (normalized to [0,1])
    private readonly double[] _yRaw;    // training targets (original scale)
    private readonly double _signalVar; // kernel output variance
    private readonly double _noiseVar;  // observation noise variance
    private readonly double[] _lengthScales; // one length scale per dimension

    private readonly double _yMean;
    private readonly double _yStd;
    private readonly double[,] _l;       // Cholesky factor of K + noise I
    private readonly double[] _alpha;    // (K + noise I)^-1 (y - mean), in standardized units
    private readonly double[] _yStdized; // standardized targets
    private readonly double _logDet;     // log|K + noise I| (standardized)

    /// <summary>Builds the GP; throws InvalidOperationException only if the kernel matrix is hopelessly ill-conditioned.</summary>
    public GaussianProcess(
        double[][] x,
        double[] y,
        double[] lengthScales,
        double signalVar,
        double noiseVar)
    {
        _x = x;
        _yRaw = y;
        _lengthScales = lengthScales;
        _signalVar = signalVar;
        _noiseVar = noiseVar;

        int n = x.Length;

        _yMean = y.Average();
        double variance = n > 1 ? y.Select(v => (v - _yMean) * (v - _yMean)).Sum() / n : 0.0;
        _yStd = Math.Sqrt(variance);
        if (_yStd < 1e-9) _yStd = 1.0; // avoid divide-by-zero on flat data

        _yStdized = new double[n];
        for (int i = 0; i < n; i++)
            _yStdized[i] = (y[i] - _yMean) / _yStd;

        // Base kernel matrix (without jitter); jitter is added per attempt below.
        var baseK = new double[n, n];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < i; j++)
            {
                double kij = Kernel(x[i], x[j]);
                baseK[i, j] = kij;
                baseK[j, i] = kij;
            }
            baseK[i, i] = _signalVar;
        }

        // Adaptive jitter: start at the requested noise, grow until the matrix factors.
        double jitter = Math.Max(_noiseVar, 1e-12);
        double[,]? l = null;
        for (int attempt = 0; attempt < 8; attempt++)
        {
            var k = (double[,])baseK.Clone();
            for (int i = 0; i < n; i++)
                k[i, i] += jitter;

            try
            {
                l = LinearAlgebra.Cholesky(k);
                break;
            }
            catch (InvalidOperationException)
            {
                jitter *= 10.0;
            }
        }

        if (l is null)
            throw new InvalidOperationException("Kernel matrix could not be factorized even with added jitter.");

        _l = l;
        _alpha = LinearAlgebra.CholeskySolve(_l, _yStdized);

        double logDet = 0.0;
        for (int i = 0; i < n; i++)
            logDet += Math.Log(_l[i, i]);
        _logDet = 2.0 * logDet; // |K| = |L|² = (Π L_ii)²
    }

    private double Kernel(double[] a, double[] b)
    {
        double sum = 0.0;
        for (int d = 0; d < a.Length; d++)
        {
            double diff = (a[d] - b[d]) / _lengthScales[d];
            sum += diff * diff;
        }
        return _signalVar * Math.Exp(-0.5 * sum);
    }

    /// <summary>Posterior predictive mean and standard deviation at a point (original target scale).</summary>
    public (double Mean, double Std) Predict(double[] xStar)
    {
        int n = _x.Length;
        var kStar = new double[n];
        for (int i = 0; i < n; i++)
            kStar[i] = Kernel(_x[i], xStar);

        double meanStd = 0.0;
        for (int i = 0; i < n; i++)
            meanStd += kStar[i] * _alpha[i];

        var v = LinearAlgebra.ForwardSolve(_l, kStar);
        double varStd = _signalVar;
        for (int i = 0; i < n; i++)
            varStd -= v[i] * v[i];
        if (varStd < 0.0) varStd = 0.0;

        double mean = meanStd * _yStd + _yMean;
        double std = Math.Sqrt(varStd) * _yStd;
        return (mean, std);
    }

    /// <summary>
    /// Log marginal likelihood (on standardized targets). Used to choose kernel
    /// hyperparameters: higher is better.
    /// </summary>
    public double LogMarginalLikelihood()
    {
        int n = _x.Length;
        double dataFit = 0.0;
        for (int i = 0; i < n; i++)
            dataFit += _yStdized[i] * _alpha[i];

        return -0.5 * dataFit - 0.5 * _logDet - 0.5 * n * Math.Log(2.0 * Math.PI);
    }
}
