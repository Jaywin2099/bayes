namespace BayesOpt;

/// <summary>
/// Watches a results file (read-only) and, whenever a new result is appended, computes the next
/// point and hands it to your callback. This controller NEVER writes to the watched file — your
/// callback is responsible for running the process and eventually writing the new result line into
/// the file. The new line is then picked up here, producing the next point, and so on.
/// </summary>
public sealed class FileWatchController
{
    private readonly FileBackedOptimizer _optimizer;
    private readonly string _resultsPath;
    private readonly Action<IReadOnlyDictionary<string, double>>? _onNextPoint;
    private readonly int _debounceMs;

    private readonly object _gate = new();
    private int _lastObservationCount = -1;
    private int? _target;
    private Timer? _debounce;
    private TaskCompletionSource? _done;

    /// <param name="optimizer">Configured with your parameters/ranges and goal.</param>
    /// <param name="resultsPath">The file to watch. Only ever read, never written.</param>
    /// <param name="onNextPoint">
    /// Your function. Receives the next point (parameter values keyed by name). It should run your
    /// process and write the resulting line into the watched file (the controller will not do that).
    /// </param>
    /// <param name="debounceMs">Coalesce rapid file events within this window.</param>
    public FileWatchController(
        FileBackedOptimizer optimizer,
        string resultsPath,
        Action<IReadOnlyDictionary<string, double>>? onNextPoint = null,
        int debounceMs = 300)
    {
        _optimizer = optimizer ?? throw new ArgumentNullException(nameof(optimizer));
        if (string.IsNullOrWhiteSpace(resultsPath))
            throw new ArgumentException("A results file path is required.", nameof(resultsPath));
        _resultsPath = Path.GetFullPath(resultsPath);
        _onNextPoint = onNextPoint;
        _debounceMs = Math.Max(0, debounceMs);
    }

    /// <summary>
    /// Begin watching. Emits an initial point immediately, then a new one after each appended result.
    /// Returns when <paramref name="ct"/> is cancelled or <paramref name="targetObservations"/> is reached.
    /// </summary>
    public async Task RunAsync(int? targetObservations = null, CancellationToken ct = default)
    {
        _target = targetObservations;

        string dir = Path.GetDirectoryName(_resultsPath) ?? ".";
        string name = Path.GetFileName(_resultsPath);
        if (!Directory.Exists(dir)) Directory.CreateDirectory(dir);

        PrintHeader(dir, name);

        _done = new TaskCompletionSource();

        using var debounce = new Timer(_ => SafeEmit(), null, Timeout.Infinite, Timeout.Infinite);
        _debounce = debounce;

        // Enable the watcher before the first point so a result written by your callback is observed.
        using var watcher = new FileSystemWatcher(dir, name)
        {
            NotifyFilter = NotifyFilters.LastWrite | NotifyFilters.Size
                         | NotifyFilters.FileName | NotifyFilters.CreationTime,
        };
        watcher.Changed += OnFileEvent;
        watcher.Created += OnFileEvent;
        watcher.Renamed += OnFileEvent;
        watcher.EnableRaisingEvents = true;

        using var registration = ct.Register(() => _done.TrySetResult());

        EmitNextPoint(initial: true);

        await _done.Task.ConfigureAwait(false);
    }

    private void OnFileEvent(object sender, FileSystemEventArgs e)
        => _debounce?.Change(_debounceMs, Timeout.Infinite);

    private void SafeEmit()
    {
        try { EmitNextPoint(initial: false); }
        catch (Exception ex) { Console.Error.WriteLine($"[watch] {ex.Message}"); }
    }

    private void EmitNextPoint(bool initial)
    {
        lock (_gate)
        {
            IReadOnlyList<(double[] Parameters, double Value)> observations;
            try
            {
                observations = _optimizer.ReadObservations(_resultsPath);
            }
            catch (Exception ex) when (ex is IOException or FormatException)
            {
                // Mid-write / partially-flushed line — wait for the next event.
                if (!initial) Console.Error.WriteLine($"[watch] skipped: {ex.Message}");
                return;
            }

            if (!initial && observations.Count == _lastObservationCount)
                return; // nothing new (duplicate event or a comment edit)

            _lastObservationCount = observations.Count;

            if (_target is int t && observations.Count >= t)
            {
                Console.WriteLine($"Reached {t} result(s) — stopping.");
                _done?.TrySetResult();
                return;
            }

            SuggestedPoint next = _optimizer.NextFromObservations(observations);
            Print(next);

            // Hand the point to your function. The controller does not touch the file.
            if (_onNextPoint is { } callback)
            {
                try { callback(next.Parameters); }
                catch (Exception ex) { Console.Error.WriteLine($"[watch] your callback threw: {ex.Message}"); }
            }
        }
    }

    private void PrintHeader(string dir, string name)
    {
        Console.WriteLine($"Watching {Path.Combine(dir, name)} (read-only)");
        Console.WriteLine("Expecting result lines: " +
                          string.Join(", ", _optimizer.Parameters.Select(p => p.Name)) + ", value");
        Console.WriteLine("Press Ctrl+C to stop.");
        Console.WriteLine();
    }

    private void Print(SuggestedPoint next)
    {
        Console.WriteLine($"--- next point (after {next.ObservationsUsed} result(s)) ---");
        foreach (var p in _optimizer.Parameters)
            Console.WriteLine($"  {p.Name,-12} = {next.Parameters[p.Name]:0.####}");
        if (next.HasBestSoFar && next.BestParametersSoFar is { } best)
        {
            string bestPairs = string.Join(", ", best.Select(kv => $"{kv.Key}={kv.Value:0.###}"));
            Console.WriteLine($"  best so far: {next.BestValueSoFar:0.#####} at [{bestPairs}]");
        }
        Console.WriteLine();
    }
}
