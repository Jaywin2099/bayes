using BayesOpt;
using Xunit;

namespace BayesOpt.Tests;

/// <summary>
/// Black-box behavioural tests for the BayesOpt library. Every optimization run is made
/// deterministic via <see cref="BayesianOptimizerOptions.Seed"/>.
/// </summary>
public class BayesianOptimizerTests
{
    // ---- shared objectives & parameter spaces -------------------------------

    // Smooth single-peak Gaussian bump, max = 1.0 at (210, 540).
    private static double Bump2D(double x, double y)
        => Math.Exp(-Math.Pow((x - 210.0) / 70.0, 2))
         * Math.Exp(-Math.Pow((y - 540.0) / 250.0, 2));

    private static Parameter[] BumpSpace() => new[]
    {
        new Parameter("angle", 0, 360),
        new Parameter("distance", 1, 1300),
    };

    private static BayesianOptimizerOptions Seeded(int seed = 12345) => new()
    {
        InitialSamples = 8,
        Seed = seed,
    };

    // ---- (1) maximize the Gaussian bump ------------------------------------

    [Fact]
    public void Maximize_GaussianBump_FindsKnownOptimum()
    {
        var opt = new BayesianOptimizer(BumpSpace(), Seeded());
        var result = opt.Maximize(p => Bump2D(p[0], p[1]), maxEvaluations: 40);

        Assert.True(result.BestValue >= 0.95,
            $"Expected BestValue >= 0.95 but was {result.BestValue}.");
        Assert.True(Math.Abs(result.BestParameters["angle"] - 210) < 30,
            $"angle {result.BestParameters["angle"]} not within 30 of 210.");
        Assert.True(Math.Abs(result.BestParameters["distance"] - 540) < 150,
            $"distance {result.BestParameters["distance"]} not within 150 of 540.");
    }

    // ---- (2) minimize a paraboloid -----------------------------------------

    [Fact]
    public void Minimize_Paraboloid_ConvergesNearMinimum()
    {
        var space = new[]
        {
            new Parameter("x", 0, 360),
            new Parameter("y", 1, 1300),
        };
        var opt = new BayesianOptimizer(space, Seeded());
        var result = opt.Minimize(
            p => (p[0] - 100.0) * (p[0] - 100.0) + (p[1] - 700.0) * (p[1] - 700.0),
            maxEvaluations: 40);

        Assert.True(Math.Abs(result.BestParameters["x"] - 100) < 30,
            $"x {result.BestParameters["x"]} not within 30 of 100.");
        Assert.True(Math.Abs(result.BestParameters["y"] - 700) < 150,
            $"y {result.BestParameters["y"]} not within 150 of 700.");
        // The minimized value should be small (objective units, already converted back).
        Assert.True(result.BestValue < 25_000,
            $"Expected a small objective value but was {result.BestValue}.");
    }

    // ---- (3) Result.BestValue == max History.Value for maximize ------------

    [Fact]
    public void Maximize_BestValueEqualsMaxOfHistory()
    {
        var opt = new BayesianOptimizer(BumpSpace(), Seeded());
        var result = opt.Maximize(p => Bump2D(p[0], p[1]), maxEvaluations: 30);

        double historyMax = result.History.Max(e => e.Value);
        Assert.Equal(historyMax, result.BestValue, precision: 12);
    }

    // ---- (4) History.Count == maxEvaluations -------------------------------

    [Theory]
    [InlineData(10)]
    [InlineData(25)]
    [InlineData(40)]
    public void Maximize_HistoryCountEqualsBudget(int budget)
    {
        var opt = new BayesianOptimizer(BumpSpace(), Seeded());
        var result = opt.Maximize(p => Bump2D(p[0], p[1]), maxEvaluations: budget);

        Assert.Equal(budget, result.History.Count);
    }

    // ---- (5) same Seed => identical BestParameterValues --------------------

    [Fact]
    public void SameSeed_ProducesIdenticalResults()
    {
        var a = new BayesianOptimizer(BumpSpace(), Seeded(777))
            .Maximize(p => Bump2D(p[0], p[1]), maxEvaluations: 25);
        var b = new BayesianOptimizer(BumpSpace(), Seeded(777))
            .Maximize(p => Bump2D(p[0], p[1]), maxEvaluations: 25);

        Assert.Equal(a.BestParameterValues.Count, b.BestParameterValues.Count);
        for (int i = 0; i < a.BestParameterValues.Count; i++)
            Assert.Equal(a.BestParameterValues[i], b.BestParameterValues[i]);

        Assert.Equal(a.BestValue, b.BestValue);

        // Full evaluation trace should also be identical.
        Assert.Equal(a.History.Count, b.History.Count);
        for (int i = 0; i < a.History.Count; i++)
            Assert.Equal(a.History[i].Value, b.History[i].Value);
    }

    [Fact]
    public void DifferentSeeds_GenerallyDiffer()
    {
        var a = new BayesianOptimizer(BumpSpace(), Seeded(1))
            .Maximize(p => Bump2D(p[0], p[1]), maxEvaluations: 20);
        var b = new BayesianOptimizer(BumpSpace(), Seeded(2))
            .Maximize(p => Bump2D(p[0], p[1]), maxEvaluations: 20);

        // Both should still solve the problem...
        Assert.True(a.BestValue >= 0.9 && b.BestValue >= 0.9);
        // ...but the very first space-filling sample is seed-dependent, so traces differ.
        Assert.NotEqual(a.History[0].Value, b.History[0].Value);
    }

    // ---- (6) a 3-parameter objective converges -----------------------------

    [Fact]
    public void Maximize_ThreeParameters_Converges()
    {
        var space = new[]
        {
            new Parameter("a", -5, 5),
            new Parameter("b", -5, 5),
            new Parameter("c", -5, 5),
        };
        // Separable Gaussian peak at (1, -2, 3), max = 1.0.
        double Obj(double[] p)
            => Math.Exp(-(Math.Pow(p[0] - 1, 2) + Math.Pow(p[1] + 2, 2) + Math.Pow(p[2] - 3, 2)) / 4.0);

        var opt = new BayesianOptimizer(space, new BayesianOptimizerOptions
        {
            InitialSamples = 12,
            Seed = 99,
        });
        var result = opt.Maximize(Obj, maxEvaluations: 60);

        Assert.True(result.BestValue >= 0.85,
            $"3-param BestValue {result.BestValue} did not converge (expected >= 0.85).");
        Assert.True(Math.Abs(result.BestParameters["a"] - 1) < 1.0);
        Assert.True(Math.Abs(result.BestParameters["b"] + 2) < 1.0);
        Assert.True(Math.Abs(result.BestParameters["c"] - 3) < 1.0);
    }

    // ---- (7) ask-tell loop, both Observe overloads -------------------------

    [Fact]
    public void AskTell_Observe_Double_ReachesOptimum()
    {
        var study = new BayesianOptimizer(BumpSpace(), Seeded(42)).CreateStudy(OptimizationGoal.Maximize);

        for (int i = 0; i < 40; i++)
        {
            Trial t = study.Suggest();
            double v = Bump2D(t.Values[0], t.Values[1]);
            study.Observe(v); // observe most-recent trial
        }

        Assert.True(study.BestValue >= 0.95, $"ask-tell BestValue {study.BestValue} < 0.95.");
        Assert.Equal(40, study.ObservationCount);
        Assert.Equal(40, study.History.Count);
    }

    [Fact]
    public void AskTell_Observe_Trial_ReachesOptimum()
    {
        var study = new BayesianOptimizer(BumpSpace(), Seeded(42)).CreateStudy();

        for (int i = 0; i < 40; i++)
        {
            Trial t = study.Suggest();
            double v = Bump2D(t.Values[0], t.Values[1]);
            study.Observe(t, v); // observe the explicit trial
        }

        var result = study.Result();
        Assert.True(result.BestValue >= 0.95, $"ask-tell BestValue {result.BestValue} < 0.95.");
        Assert.Equal(40, study.ObservationCount);
        Assert.True(study.IsModelReady);
        Assert.True(study.HasObservations);
    }

    [Fact]
    public void AskTell_Predict_ReturnsFiniteMeanAndNonNegativeStd()
    {
        var study = new BayesianOptimizer(BumpSpace(), Seeded(7)).CreateStudy();
        for (int i = 0; i < 15; i++)
        {
            Trial t = study.Suggest();
            study.Observe(t, Bump2D(t.Values[0], t.Values[1]));
        }

        var (mean, std) = study.Predict(new[] { 210.0, 540.0 });
        Assert.True(double.IsFinite(mean));
        Assert.True(std >= 0.0);
    }

    // ---- (8) AddObservations then continue ---------------------------------

    [Fact]
    public void AddObservations_ThenContinue_ObservationCountReflectsSeededPlusNew()
    {
        var study = new BayesianOptimizer(BumpSpace(), Seeded(5)).CreateStudy();

        var seeded = new List<(double[] Parameters, double Value)>
        {
            (new[] { 100.0, 300.0 }, Bump2D(100, 300)),
            (new[] { 210.0, 540.0 }, Bump2D(210, 540)),
            (new[] { 50.0, 900.0 },  Bump2D(50, 900)),
        };
        study.AddObservations(seeded);

        Assert.Equal(3, study.ObservationCount);
        Assert.True(study.HasObservations);

        for (int i = 0; i < 20; i++)
        {
            Trial t = study.Suggest();
            study.Observe(t, Bump2D(t.Values[0], t.Values[1]));
        }

        Assert.Equal(23, study.ObservationCount);
        Assert.Equal(23, study.History.Count);
        // Seeded best (the true optimum) should still dominate or be matched.
        Assert.True(study.BestValue >= 0.95);
    }

    // ---- (9) MaximizeAsync, concurrency=4, no races -------------------------

    [Fact]
    public async Task MaximizeAsync_Concurrent_ConvergesAndHistoryIntact()
    {
        for (int rep = 0; rep < 5; rep++)
        {
            var opt = new BayesianOptimizer(BumpSpace(), new BayesianOptimizerOptions
            {
                InitialSamples = 8,
                Seed = 1000 + rep,
            });

            var result = await opt.MaximizeAsync(
                p => Bump2D(p[0], p[1]),
                maxEvaluations: 40,
                maxConcurrency: 4);

            Assert.Equal(40, result.History.Count);
            // Iterations should be a contiguous 1..40 with no gaps/dupes (no lost/torn writes).
            var iterations = result.History.Select(e => e.Iteration).OrderBy(i => i).ToArray();
            Assert.Equal(Enumerable.Range(1, 40).ToArray(), iterations);
            Assert.True(result.BestValue >= 0.9,
                $"rep {rep}: async BestValue {result.BestValue} < 0.9.");
            // BestValue is consistent with the recorded history.
            Assert.Equal(result.History.Max(e => e.Value), result.BestValue, precision: 12);
        }
    }

    [Fact]
    public async Task MaximizeAsync_TaskObjectiveOverload_Works()
    {
        var opt = new BayesianOptimizer(BumpSpace(), Seeded(31));
        var result = await opt.MaximizeAsync(
            async (p, ct) => { await Task.Yield(); return Bump2D(p[0], p[1]); },
            maxEvaluations: 30,
            maxConcurrency: 4);

        Assert.Equal(30, result.History.Count);
        Assert.True(result.BestValue >= 0.9);
    }

    // ---- (10) validation -----------------------------------------------------

    [Fact]
    public void Parameter_MinGreaterOrEqualMax_Throws()
    {
        Assert.Throws<ArgumentException>(() => new Parameter("p", 5, 5));
        Assert.Throws<ArgumentException>(() => new Parameter("p", 10, 1));
    }

    [Fact]
    public void EmptyParameterList_Throws()
    {
        Assert.Throws<ArgumentException>(() => new BayesianOptimizer(Array.Empty<Parameter>()));
    }

    [Fact]
    public void MaxEvaluationsLessThanOne_Throws()
    {
        var opt = new BayesianOptimizer(BumpSpace(), Seeded());
        Assert.Throws<ArgumentException>(() => opt.Maximize(p => Bump2D(p[0], p[1]), 0));
        Assert.Throws<ArgumentException>(() => opt.Minimize(p => Bump2D(p[0], p[1]), -1));
    }

    [Fact]
    public async Task MaximizeAsync_MaxEvaluationsLessThanOne_Throws()
    {
        var opt = new BayesianOptimizer(BumpSpace(), Seeded());
        await Assert.ThrowsAsync<ArgumentException>(
            () => opt.MaximizeAsync(p => Bump2D(p[0], p[1]), 0));
    }

    [Fact]
    public void BestValue_BeforeAnyObservation_Throws()
    {
        var study = new BayesianOptimizer(BumpSpace(), Seeded()).CreateStudy();
        Assert.False(study.HasObservations);
        Assert.Equal(0, study.ObservationCount);
        Assert.Throws<InvalidOperationException>(() => study.BestValue);
    }

    [Fact]
    public void Predict_BeforeAnyObservation_Throws()
    {
        var study = new BayesianOptimizer(BumpSpace(), Seeded()).CreateStudy();
        Assert.Throws<InvalidOperationException>(() => study.Predict(new[] { 100.0, 100.0 }));
    }

    [Fact]
    public void Observe_WithNoPendingSuggestion_Throws()
    {
        var study = new BayesianOptimizer(BumpSpace(), Seeded()).CreateStudy();
        Assert.Throws<InvalidOperationException>(() => study.Observe(0.5));
    }

    // ---- (11) running max of History.Value is non-decreasing ----------------

    [Fact]
    public void Maximize_RunningMaxOfHistory_IsNonDecreasing()
    {
        var opt = new BayesianOptimizer(BumpSpace(), Seeded(2024));
        var result = opt.Maximize(p => Bump2D(p[0], p[1]), maxEvaluations: 40);

        double running = double.NegativeInfinity;
        foreach (var ev in result.History)
        {
            double next = Math.Max(running, ev.Value);
            Assert.True(next >= running);
            running = next;
        }
        Assert.Equal(result.BestValue, running, precision: 12);
    }

    [Fact]
    public void Minimize_RunningBestOfHistory_IsNonIncreasing()
    {
        var space = new[] { new Parameter("x", 0, 360), new Parameter("y", 1, 1300) };
        var opt = new BayesianOptimizer(space, Seeded(2025));
        var result = opt.Minimize(
            p => (p[0] - 100.0) * (p[0] - 100.0) + (p[1] - 700.0) * (p[1] - 700.0),
            maxEvaluations: 40);

        double running = double.PositiveInfinity;
        foreach (var ev in result.History)
        {
            double next = Math.Min(running, ev.Value);
            Assert.True(next <= running);
            running = next;
        }
        Assert.Equal(result.BestValue, running, precision: 6);
    }

    // ---- extra: dictionary-based Observe & OnEvaluation callback -------------

    [Fact]
    public void Observe_ByDictionary_RecordsObservation()
    {
        var study = new BayesianOptimizer(BumpSpace(), Seeded()).CreateStudy();
        var dict = new Dictionary<string, double> { ["angle"] = 210, ["distance"] = 540 };
        study.Observe(dict, Bump2D(210, 540));

        Assert.Equal(1, study.ObservationCount);
        Assert.Equal(210, study.BestParameters["angle"]);
    }

    [Fact]
    public void OnEvaluation_Callback_FiresPerObservation()
    {
        int count = 0;
        var opts = new BayesianOptimizerOptions
        {
            InitialSamples = 8,
            Seed = 3,
            OnEvaluation = _ => Interlocked.Increment(ref count),
        };
        var opt = new BayesianOptimizer(BumpSpace(), opts);
        opt.Maximize(p => Bump2D(p[0], p[1]), maxEvaluations: 15);

        Assert.Equal(15, count);
    }
}
