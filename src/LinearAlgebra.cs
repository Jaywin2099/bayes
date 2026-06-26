namespace BayesOpt;

/// <summary>
/// Minimal dense linear algebra helpers needed by the Gaussian Process:
/// Cholesky factorization plus triangular solves. Kept dependency-free.
/// </summary>
internal static class LinearAlgebra
{
    /// <summary>
    /// Lower-triangular Cholesky factor L of a symmetric positive-definite matrix A (A = L Lᵀ).
    /// </summary>
    public static double[,] Cholesky(double[,] a)
    {
        int n = a.GetLength(0);
        var l = new double[n, n];

        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j <= i; j++)
            {
                double sum = a[i, j];
                for (int k = 0; k < j; k++)
                    sum -= l[i, k] * l[j, k];

                if (i == j)
                {
                    if (sum <= 0.0)
                        throw new InvalidOperationException(
                            "Matrix is not positive-definite; increase the noise/jitter term.");
                    l[i, j] = Math.Sqrt(sum);
                }
                else
                {
                    l[i, j] = sum / l[j, j];
                }
            }
        }

        return l;
    }

    /// <summary>Solve L y = b for y (forward substitution), L lower-triangular.</summary>
    public static double[] ForwardSolve(double[,] l, double[] b)
    {
        int n = b.Length;
        var y = new double[n];
        for (int i = 0; i < n; i++)
        {
            double sum = b[i];
            for (int k = 0; k < i; k++)
                sum -= l[i, k] * y[k];
            y[i] = sum / l[i, i];
        }
        return y;
    }

    /// <summary>Solve Lᵀ x = y for x (back substitution), L lower-triangular.</summary>
    public static double[] BackSolveTranspose(double[,] l, double[] y)
    {
        int n = y.Length;
        var x = new double[n];
        for (int i = n - 1; i >= 0; i--)
        {
            double sum = y[i];
            for (int k = i + 1; k < n; k++)
                sum -= l[k, i] * x[k];
            x[i] = sum / l[i, i];
        }
        return x;
    }

    /// <summary>Solve A x = b given the Cholesky factor L of A.</summary>
    public static double[] CholeskySolve(double[,] l, double[] b)
        => BackSolveTranspose(l, ForwardSolve(l, b));
}
