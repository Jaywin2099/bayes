using BayesOpt;
using System.Diagnostics;

// ---------------------------------------------------------------------------
// Watch mode: monitor a results file and print the next point after each append.
//   dotnet run -- watch <resultsFilePath>
//   dotnet run -- <resultsFilePath>          (the "watch" keyword is optional)
// With no arguments, the demo & self-check below runs instead.
// ---------------------------------------------------------------------------
if (args.Length > 0 && !args[0].Equals("demo", StringComparison.OrdinalIgnoreCase))
{
    await RunWatchMode(args);
    return;
}

// ---------------------------------------------------------------------------
// Demo & self-check for the Bayesian optimizer.
//
// The objective below is a known synthetic function so we can verify the
// optimizer actually converges to the true maximum. Swap it for your own
// function (the thing that "takes effort and time") and you are done.
// ---------------------------------------------------------------------------

Console.WriteLine("=== 1) Two parameters, your ranges (angle 0..360, distance 1..1300) ===");

var parameters = new[]
{
    new Parameter("angle", 0, 360),
    new Parameter("distance", 1, 1300),
};

double bestSoFar = double.NegativeInfinity;
var options = new BayesianOptimizerOptions
{
    InitialSamples = 8,   // space-filling probes before the model takes over
    Seed = 1,             // reproducible run
    OnEvaluation = ev =>
    {
        if (ev.Value > bestSoFar) bestSoFar = ev.Value;
        Console.WriteLine($"  eval {ev.Iteration,2}: f={ev.Value,7:0.0000}  best-so-far={bestSoFar,7:0.0000}");
    },
};

var optimizer = new BayesianOptimizer(parameters, options);
OptimizationResult result = optimizer.Maximize(p => Objective2D(p[0], p[1]), maxEvaluations: 40);

Console.WriteLine();
Console.WriteLine($"  RESULT: {result}");
Console.WriteLine($"  True optimum is ~1.0000 at angle=210, distance=540");

bool ok = result.BestValue >= 0.95
          && Math.Abs(result.BestParameters["angle"] - 210) < 30
          && Math.Abs(result.BestParameters["distance"] - 540) < 150;
Console.WriteLine($"  SELF-CHECK: {(ok ? "PASS" : "FAIL")}  (converged near the global maximum)");
Console.WriteLine();

// ---------------------------------------------------------------------------
Console.WriteLine("=== 2) Ask-tell loop (you run the experiment between suggestions) ===");

var study = optimizer.CreateStudy(OptimizationGoal.Maximize);
for (int i = 0; i < 25; i++)
{
    Trial trial = study.Suggest();          // optimizer proposes a point
    double measured = Objective2D(trial.Values[0], trial.Values[1]); // <- your process
    study.Observe(trial, measured);         // report the result back
}
Console.WriteLine($"  RESULT: {study.Result()}");
Console.WriteLine();

// ---------------------------------------------------------------------------
Console.WriteLine("=== 3) Three parameters (dimensionality is configurable) ===");

var parameters3 = new[]
{
    new Parameter("angle", 0, 360),
    new Parameter("distance", 1, 1300),
    new Parameter("power", 0, 10),
};
var optimizer3 = new BayesianOptimizer(parameters3, new BayesianOptimizerOptions { Seed = 7 });
var result3 = optimizer3.Maximize(p => Objective3D(p[0], p[1], p[2]), maxEvaluations: 55);
Console.WriteLine($"  RESULT: {result3}");
Console.WriteLine($"  True optimum is ~1.0000 at angle=210, distance=540, power=3");
Console.WriteLine();

// ---------------------------------------------------------------------------
Console.WriteLine("=== 4) Parallel/async: model processing overlaps point collection ===");

// Simulate a slow process (100 ms each). With concurrency=5 the optimizer keeps
// 5 evaluations in flight and computes the next suggestion while they run.
var optimizerAsync = new BayesianOptimizer(parameters, new BayesianOptimizerOptions { Seed = 3 });

async Task<double> SlowObjective(double[] p, CancellationToken ct)
{
    await Task.Delay(100, ct);
    return Objective2D(p[0], p[1]);
}

var sw = Stopwatch.StartNew();
var resultAsync = await optimizerAsync.MaximizeAsync(SlowObjective, maxEvaluations: 30, maxConcurrency: 5);
sw.Stop();

Console.WriteLine($"  RESULT: {resultAsync}");
Console.WriteLine($"  30 evals x 100 ms each in {sw.ElapsedMilliseconds} ms wall-clock " +
                  $"(~{30 * 100} ms if run strictly sequentially).");
Console.WriteLine();

// ---------------------------------------------------------------------------
Console.WriteLine("=== 5) File-backed loop (append results to a text file) ===");

// Each iteration: ask for the next point (reads the file), run your process,
// then append the result line. Stop/restart any time — the file is the state.
string resultsFile = Path.Combine(Path.GetTempPath(), "bayes_results.txt");
if (File.Exists(resultsFile)) File.Delete(resultsFile);

var fileOpt = new FileBackedOptimizer(parameters, OptimizationGoal.Maximize,
                                      new BayesianOptimizerOptions { Seed = 5 });
double fileBest = double.NegativeInfinity;
for (int step = 1; step <= 16; step++)
{
    SuggestedPoint next = fileOpt.GetNextPoint(resultsFile);          // reads the file
    double measured = Objective2D(next.Values[0], next.Values[1]);     // <- your process
    fileOpt.AppendResult(resultsFile, next, measured);                // you append the result

    fileBest = Math.Max(fileBest, measured);
    Console.WriteLine($"  step {step,2}: try [{next.ToCsv(),-20}] -> {measured,7:0.0000}  best={fileBest,7:0.0000}");
}
Console.WriteLine($"  results saved to: {resultsFile}");

return;

// ---------------------------------------------------------------------------
// Watch-mode controller: watches a results file and prints the next point.
// ---------------------------------------------------------------------------
static async Task RunWatchMode(string[] args)
{
    string path = args[0].Equals("watch", StringComparison.OrdinalIgnoreCase)
        ? (args.Length > 1 ? args[1] : throw new ArgumentException("Usage: watch <resultsFilePath>"))
        : args[0];

    // ====== Edit your parameters / ranges / goal here ======
    var watchParameters = new[]
    {
        new Parameter("angle", 0, 360),
        new Parameter("distance", 1, 1300),
        // new Parameter("power", 0, 10),   // add a third anytime
    };
    var goal = OptimizationGoal.Maximize;
    var watchOptions = new BayesianOptimizerOptions { InitialSamples = 8 };
    // =======================================================

    var fileOptimizer = new FileBackedOptimizer(watchParameters, goal, watchOptions);

    // ========================================================================
    // ADD YOUR FUNCTION HERE.
    // `onSuggestion` fires with each proposed point. Take the next values,
    // run your observation, and write the result back to the watched file.
    // Appending re-triggers the watcher, so this drives the loop automatically.
    // Delete the whole `onSuggestion:` argument if you'd rather append results
    // yourself (manually, or from a separate process) — see notes below.
    // ========================================================================
    var controller = new FileWatchController(
        fileOptimizer,
        path,
        suggestionPath: path + ".next",
        onSuggestion: next =>
        {
            double observed = Evaluate(next.Values);          // <-- your function
            fileOptimizer.AppendResult(path, next, observed); // write result to the watched file
        });

    using var cts = new CancellationTokenSource();
    Console.CancelKeyPress += (_, e) => { e.Cancel = true; cts.Cancel(); };

    try { await controller.RunAsync(targetObservations: null, ct: cts.Token); }
    catch (OperationCanceledException) { /* clean shutdown */ }
    Console.WriteLine("Stopped.");
}

// >>> YOUR OBSERVATION FUNCTION <<<
// Receives the next parameter values (declared order: angle, distance, ...) and
// returns the measured dependent variable. Replace the placeholder body.
static double Evaluate(double[] values)
{
    return Objective2D(values[0], values[1]); // EXAMPLE placeholder — swap for your real process
}

// ---------------------------------------------------------------------------
// Example objective functions with known global maxima (replace with your own).
// ---------------------------------------------------------------------------

// Global max 1.0 at (210, 540); a secondary lower bump at (90, 1000) makes it multimodal.
static double Objective2D(double angle, double distance)
{
    double main = Gauss(angle, 210, 70) * Gauss(distance, 540, 250);
    double decoy = 0.6 * Gauss(angle, 90, 40) * Gauss(distance, 1000, 200);
    return main + decoy;
}

// Global max 1.0 at (210, 540, 3).
static double Objective3D(double angle, double distance, double power)
    => Gauss(angle, 210, 70) * Gauss(distance, 540, 250) * Gauss(power, 3, 2);

static double Gauss(double x, double mu, double sigma)
{
    double z = (x - mu) / sigma;
    return Math.Exp(-z * z);
}
