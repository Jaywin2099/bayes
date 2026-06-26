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

## Run the demo

```bash
dotnet run -c Release
```

It optimizes a known test function and prints a `SELF-CHECK: PASS` once it has
converged to the true maximum, plus examples of 3 parameters and parallel runs.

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

## Watch mode (controller that monitors a file)

`FileWatchController` watches a results file and emits the next point whenever a
new result is appended. Run it from the app:

```bash
dotnet run -- watch results.txt      # or: dotnet run -- results.txt
```

It prints an initial suggestion, then a new one after every appended result, and
mirrors the next point's values into `results.txt.next`. Two ways to supply
results:

- **External / manual** — append result lines yourself (or from another process /
  script); the controller reacts to each append. Don't pass an `onSuggestion`.
- **In-process (automatic loop)** — pass an `onSuggestion` callback that runs your
  function and appends the result; the append re-triggers the watcher, so the loop
  drives itself. The wiring is marked in `Program.cs` (`RunWatchMode` → the
  `Evaluate` function).

```csharp
var controller = new FileWatchController(
    fileOptimizer, "results.txt", suggestionPath: "results.txt.next",
    onSuggestion: next =>
    {
        double observed = MyProcess(next.Values);            // your observation
        fileOptimizer.AppendResult("results.txt", next, observed);
    });

await controller.RunAsync(targetObservations: null, ct);     // until Ctrl+C / target
```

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
- `Program.cs` — demo & self-check.
