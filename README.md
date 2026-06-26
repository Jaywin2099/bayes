# BayesOpt — Bayesian optimization for .NET 8

A dependency-free Bayesian optimizer that maximizes (or minimizes) an expensive,
black-box objective over 1–N continuous parameters. You give it a function
`f(parameters) -> value` and a range per parameter; it returns the parameter
values that maximize the output, using as few evaluations as possible.

It is built for the case where **each evaluation is costly** (a physical process,
a long simulation, etc.): a Gaussian-Process surrogate models the objective and a
numerically-stable **Log Expected Improvement** acquisition function decides where
to sample next, so it keeps getting better over time instead of brute-forcing.

## Requirements

- .NET 8 SDK/runtime. Install from <https://dotnet.microsoft.com/download/dotnet/8.0>.
  (The project targets `net8.0`; a newer SDK can build it, and a newer runtime can
  run it with `DOTNET_ROLL_FORWARD=Major`.)

## Run the watcher

```bash
dotnet run                 # uses optimizer.json (created on first run if missing)
dotnet run -- my.json      # use a different config file
```

This launches a controller that watches your results file (read-only) and, after
each new result is appended, computes the next point and hands it to your function.
All parameters, ranges, goal and options come from the JSON config — nothing is
hard-coded. You implement one function (`RunYourProcess` in `Program.cs`); see
[Watch mode](#watch-mode-config-driven) below.

The library can also be used directly (no files/watcher) — see Quick start.

## Quick start

```csharp
using BayesOpt;

var parameters = new[]
{
    new Parameter("angle",    0, 360),   // first variable
    new Parameter("distance", 1, 1300),  // second variable
    // add a third any time — dimensionality is fully configurable:
    // new Parameter("power", 0, 10),
};

var optimizer = new BayesianOptimizer(parameters);

OptimizationResult result = optimizer.Maximize(
    p => MyProcess(p[0], p[1]),   // your function: parameters in -> value out
    maxEvaluations: 40);

Console.WriteLine(result);                       // best value + parameters
double bestAngle = result.BestParameters["angle"];
```

Use `optimizer.Minimize(...)` to minimize instead.

## Ask-tell (drive an external/physical process yourself)

When the value comes from something you run by hand or on hardware, use the
`Suggest` / `Observe` loop. You can stop and resume at any time, and seed prior
results with `AddObservations`.

```csharp
var study = optimizer.CreateStudy(OptimizationGoal.Maximize);

// study.AddObservations(previousRuns);   // optional: resume from earlier data

for (int i = 0; i < budget; i++)
{
    Trial trial = study.Suggest();                 // optimizer proposes a point
    double value = RunExperiment(trial.Values);     // <- your slow/physical step
    study.Observe(trial, value);                    // report it back
}

Console.WriteLine(study.Result());
```

## Parallel / background evaluation

To overlap the model's "processing" with point collection, run several
evaluations concurrently. While points are being collected, the surrogate and the
next suggestion are computed in the background; in-flight points are handled with
a Kriging-Believer imputation so proposals don't collide. Use a concurrency of 2+
to actually overlap.

```csharp
var result = await optimizer.MaximizeAsync(
    async (p, ct) => await RunExperimentAsync(p, ct),
    maxEvaluations: 30,
    maxConcurrency: 5);
```

A synchronous-function overload (`MaximizeAsync(Func<double[],double>, ...)`) is
also provided; it runs each evaluation on the thread pool.

## File-backed loop (append results to a text file)

For a stop/restart, crash-safe workflow where you keep results in a text file and
just ask for the next point each time, use `FileBackedOptimizer`. It holds no
state between calls — it re-reads the file, rebuilds the model, and returns the
next point. The file is the single source of truth, so you can quit and resume
whenever you like.

```csharp
var fileOpt = new FileBackedOptimizer(parameters, OptimizationGoal.Maximize);

SuggestedPoint next = fileOpt.GetNextPoint("results.txt");  // reads the file
double value = RunExperiment(next.Values);                  // <- your process
fileOpt.AppendResult("results.txt", next, value);           // append the result
// ...repeat. Inspect next.BestValueSoFar / next.BestParametersSoFar any time.
```

Results file format — one observation per line, parameters first (declared order)
then the measured value, comma- or whitespace-separated. A header/comment line
(starting with `#` or `//`) is optional and ignored:

```text
# angle, distance, value
210.3, 539.8, 0.9876
90.1,  1000,   0.5421
```

You can append the lines yourself instead of calling `AppendResult` — any
compatible format is read back fine.

## Watch mode (config-driven)

`FileWatchController` watches the results file **read-only**. After each appended
result it computes the next point and calls your function with it; your function
runs the process and writes the new result line into the file. The controller
never writes to the file — that's entirely your function's job.

Everything is configured in `optimizer.json` (no names/ranges in code):

```json
{
  "resultsFile": "results.txt",
  "goal": "Maximize",
  "initialSamples": 8,
  "noiseVariance": 1e-06,
  "parameters": [
    { "name": "angle", "min": 0, "max": 360 },
    { "name": "distance", "min": 1, "max": 1300 }
  ]
}
```

Config fields:

- **`resultsFile`** — the file to watch. Relative paths resolve against the run
  directory; absolute paths work too. On Windows use forward slashes
  (`"C:/data/results.txt"`) or escaped backslashes (`"C:\\data\\results.txt"`) —
  a single `\` is invalid JSON. Missing folders are created; `\r\n` lines are fine.
- **`goal`** — `"Maximize"` or `"Minimize"`.
- **`initialSamples`** — how many space-filling probe points to evaluate before the
  model takes over (it needs some initial data). ~3–5 per parameter is a good
  default; lower it to start exploiting sooner when evaluations are very expensive.
- **`noiseVariance`** — assumed measurement noise, on a standardized scale
  (≈ the fraction of output variance that is noise, so `(repeat σ / overall spread)²`).
  `1e-6` means "noiseless/deterministic"; raise to ~`0.01`–`0.1` if repeated runs of
  the same inputs give different results.
- **`seed`** *(optional)* — set an integer for reproducible runs.

Add a third parameter by adding another entry to `parameters`. Then implement the
one function in `Program.cs` and run:

```csharp
// Program.cs — the only thing you implement.
static void RunYourProcess(IReadOnlyDictionary<string, double> point, string resultsFile)
{
    double angle = point["angle"];
    double distance = point["distance"];
    // ...run your process, then append "angle, distance, value" to resultsFile.
}
```

```bash
dotnet run                 # watches resultsFile from optimizer.json
```

The loop: controller reads the file → computes the next point → calls
`RunYourProcess` → your function writes a result line → the watcher sees it →
next point. It stops on Ctrl+C (or set a target via `RunAsync(targetObservations:)`).

If you'd rather not have an in-process function, omit the callback: the controller
just prints each next point, and you (or any external process) append result lines
to the file however you like.

## Tuning (all optional, via `BayesianOptimizerOptions`)

| Option | Default | Meaning |
|---|---|---|
| `InitialSamples` | 8 | Space-filling probes before the model takes over. |
| `AcquisitionRandomSamples` | 2048 | Random candidates seeding the acquisition search. |
| `AcquisitionRestarts` | 8 | Local refinements from the best candidates. |
| `ExplorationXi` | 0.0 | Extra exploration offset (objective units). |
| `NoiseVariance` | 1e-6 | Raise if your objective is noisy. |
| `OptimizeHyperparameters` | true | Fit kernel length scales by marginal likelihood. |
| `Seed` | none | Set for reproducible runs. |
| `OnEvaluation` | none | Callback after every observation (e.g. logging). |

## How it works

1. **Initial design** — Latin-hypercube samples cover the space.
2. **Surrogate** — a Gaussian Process with an anisotropic RBF kernel; targets are
   standardized and the kernel matrix is factorized with adaptive jitter.
   Length scales + signal variance are fit by maximizing the log marginal
   likelihood (multi-start pattern search).
3. **Acquisition** — Log Expected Improvement, evaluated in log-space (via a
   stable `erf`/`erfcx` implementation) so the signal never underflows to zero,
   maximized by a random scan followed by local pattern-search refinement.
4. **Repeat** — the chosen point is evaluated and folded back into the model.

## Source layout

- `src/Parameter.cs` — a named range `[Min, Max]`.
- `src/GaussianProcess.cs` — GP surrogate (RBF kernel, marginal likelihood).
- `src/SpecialFunctions.cs` — stable `erf`/`erfc`/`erfcx` and Log-EI.
- `src/PatternSearch.cs` — derivative-free local optimizer.
- `src/LinearAlgebra.cs` — Cholesky factorization + solves.
- `src/BayesianStudy.cs` — thread-safe ask-tell engine.
- `src/BayesianOptimizer.cs` — `Func`-based sync/async driver.
- `src/FileBackedOptimizer.cs` — resumable file-based ask-tell helper.
- `src/FileWatchController.cs` — read-only results-file watcher.
- `src/OptimizerConfig.cs` — JSON config (parameters, ranges, goal, options).
- `optimizer.json` — the config you edit.
- `Program.cs` — watcher launcher + your `RunYourProcess` function.
