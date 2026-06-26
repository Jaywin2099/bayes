using BayesOpt;

// ---------------------------------------------------------------------------
// Watcher launcher.
//
//   dotnet run                 # uses optimizer.json
//   dotnet run -- my.json      # uses a different config file
//
// All parameters, ranges, goal and options live in the JSON config — nothing is
// hard-coded here. The controller only READS the results file; your function
// (RunYourProcess, below) is what writes results into it.
// ---------------------------------------------------------------------------

string configPath = args.Length > 0 ? args[0] : "optimizer.json";
OptimizerConfig config = OptimizerConfig.LoadOrCreateDefault(configPath);

Parameter[] parameters = config.BuildParameters();
OptimizationGoal goal = config.BuildGoal();
BayesianOptimizerOptions options = config.BuildOptions();

var optimizer = new FileBackedOptimizer(parameters, goal, options);
var controller = new FileWatchController(
    optimizer,
    config.ResultsFile,
    onNextPoint: point => RunYourProcess(point, config.ResultsFile));

using var cts = new CancellationTokenSource();
Console.CancelKeyPress += (_, e) => { e.Cancel = true; cts.Cancel(); };

Console.WriteLine($"Goal: {goal} over {parameters.Length} parameter(s) (config: {configPath}).");

try { await controller.RunAsync(targetObservations: null, ct: cts.Token); }
catch (OperationCanceledException) { /* Ctrl+C */ }

Console.WriteLine("Stopped.");
return;

// ===========================================================================
// >>> YOUR FUNCTION — the only thing you implement <<<
//
// The controller calls this with the next point to evaluate. Run your process,
// then write ONE result line into `resultsFile`:
//
//     <param1>, <param2>[, <param3>], <value>
//
// (parameter values in the order they appear in the config, then the measured
// dependent variable). This program only ever READS that file.
// ===========================================================================
static void RunYourProcess(IReadOnlyDictionary<string, double> point, string resultsFile)
{
    // Values are available by name, e.g.:
    //     double angle = point["angle"];
    //     double distance = point["distance"];
    throw new NotImplementedException(
        "Implement RunYourProcess: evaluate these parameters and append the result line to the file.");
}
