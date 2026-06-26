namespace BayesOpt;

/// <summary>
/// Watches a results file and emits the next point to evaluate whenever a new result is appended.
/// Workflow: the controller prints an initial suggestion, you run your process and append the
/// result line to the watched file, and the controller reacts by printing the next suggestion —
/// looping until cancelled (or an optional target number of results is reached).
///
/// The watched file is only ever read; suggestions are printed (and optionally written to a
/// separate file) so appends never trigger a feedback loop.
/// </summary>
public sealed class FileWatchController
{
    private readonly FileBackedOptimizer _optimizer;
    private readonly string _resultsPath;
    private readonly string? _suggestionPath;
    private readonly Action<SuggestedPoint>? _onSuggestion;
    private readonly int _debounceMs;

    private readonly object _gate = new();
    private int _lastObservationCount = -1;
    private int? _target;
    private Timer? _debounce;
    private TaskCompletionSource? _done;

    /// <param name="optimizer">Configured with your parameters/ranges and goal.</param>
    /// <param name="resultsPath">The file you append results to.</param>
    /// <param name="suggestionPath">Optional file to write the next point's values into (machine-readable).</param>
    /// <param name="onSuggestion">Optional callback fired for each new suggestion.</param>
    /// <param name="debounceMs">Coalesce rapid file events within this window.</param>
    public FileWatchController(
        FileBackedOptimizer optimizer,
        string resultsPath,
        string? suggestionPath = null,
        Action<SuggestedPoint>? onSuggestion = null,
        int debounceMs = 300)
    {
        _optimizer = optimizer ?? throw new ArgumentNullException(nameof(optimizer));
        if (string.IsNullOrWhiteSpace(resultsPath))
            throw new ArgumentException("A results file path is required.", nameof(resultsPath));
        _resultsPath = Path.GetFullPath(resultsPath);
        _suggestionPath = suggestionPath is null ? null : Path.GetFullPath(suggestionPath);
        _onSuggestion = onSuggestion;
        _debounceMs = Math.Max(0, debounceMs);
    }

    /// <summary>
    /// Begin watching. Emits an initial suggestion immediately, then one after each new result.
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

        // Enable the watcher *before* the first suggestion: if an onSuggestion callback appends
        // a result, that append must be observed so the loop keeps going.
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

        // First suggestion based on whatever is already in the file (possibly nothing).
        EmitSuggestion(initial: true);

        await _done.Task.ConfigureAwait(false);
    }

    private void OnFileEvent(object sender, FileSystemEventArgs e)
        => _debounce?.Change(_debounceMs, Timeout.Infinite);

    private void SafeEmit()
    {
        try { EmitSuggestion(initial: false); }
        catch (Exception ex) { Console.Error.WriteLine($"[watch] {ex.Message}"); }
    }

    private void EmitSuggestion(bool initial)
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
                return; // nothing new (e.g. a comment edit or a duplicate event)

            _lastObservationCount = observations.Count;

            SuggestedPoint next = _optimizer.NextFromObservations(observations);
            Print(next);
            WriteSuggestionFile(next);
            _onSuggestion?.Invoke(next);

            if (_target is int t && observations.Count >= t)
            {
                Console.WriteLine($"Reached {t} result(s) — stopping.");
                _done?.TrySetResult();
            }
        }
    }

    private void WriteSuggestionFile(SuggestedPoint next)
    {
        if (_suggestionPath is null) return;
        try { File.WriteAllText(_suggestionPath, next.ToCsv()); }
        catch (IOException ex) { Console.Error.WriteLine($"[watch] could not write suggestion file: {ex.Message}"); }
    }

    private void PrintHeader(string dir, string name)
    {
        Console.WriteLine($"Watching {Path.Combine(dir, name)}");
        Console.WriteLine("Append one result per line: " +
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
