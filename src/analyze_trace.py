
import json
import sys
import os


def load_trace(filename):
    if not os.path.exists(filename):
        raise FileNotFoundError(f"Trace file not found: {filename}")

    with open(filename, "r", encoding="utf-8") as file:
        trace = json.load(file)

    return trace.get("traceEvents", [])


def merge_intervals(intervals):
    if not intervals:
        return []

    intervals.sort()
    merged = [list(intervals[0])]

    for start, end in intervals[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    return merged


def total_duration(intervals):
    return sum(end - start for start, end in intervals)


def calculate_overlap(first, second):
    i = 0
    j = 0
    overlap = 0

    while i < len(first) and j < len(second):
        start = max(first[i][0], second[j][0])
        end = min(first[i][1], second[j][1])

        if end > start:
            overlap += end - start

        if first[i][1] < second[j][1]:
            i += 1
        else:
            j += 1

    return overlap


def analyze_trace(filename):
    events = load_trace(filename)

    kernels = []
    copies = []

    for event in events:
        if event.get("ph") != "X":
            continue

        if "ts" not in event or "dur" not in event:
            continue

        duration = float(event["dur"])

        if duration <= 0:
            continue

        start = float(event["ts"])
        end = start + duration

        name = event.get("name", "").lower()
        category = event.get("cat", "").lower()

        interval = (start, end)

        if (
            "memcpy" in name
            or "memset" in name
            or "memcpy" in category
            or "memset" in category
            or "gpu_memcpy" in category
        ):
            copies.append(interval)

        elif (
            "kernel" in category
            or "gpu_kernel" in category
            or "cutlass" in name
            or "vectorized_elementwise_kernel" in name
            or "reduce_kernel" in name
            or "sgemm" in name
            or "gemm" in name
        ):
            kernels.append(interval)

    if not kernels and not copies:
        print(f"\nNo GPU kernel or memory-copy events found in {filename}")
        print("Check whether CUDA profiling was enabled.")
        return None

    all_intervals = kernels + copies

    window_start = min(start for start, end in all_intervals)
    window_end = max(end for start, end in all_intervals)

    window = window_end - window_start

    if window <= 0:
        print("Invalid profiling window.")
        return None

    merged_kernels = merge_intervals(kernels)
    merged_copies = merge_intervals(copies)

    kernel_busy = total_duration(merged_kernels)
    copy_busy = total_duration(merged_copies)

    overlap = calculate_overlap(
        merged_kernels,
        merged_copies
    )

    utilization = (kernel_busy / window) * 100

    idle_intervals = []
    previous_end = window_start

    for start, end in merge_intervals(all_intervals):
        gap = start - previous_end

        if gap > 50:
            idle_intervals.append(gap)

        previous_end = max(previous_end, end)

    final_gap = window_end - previous_end

    if final_gap > 50:
        idle_intervals.append(final_gap)

    result = {
        "file": filename,
        "window_ms": window / 1000,
        "kernel_ms": kernel_busy / 1000,
        "copy_ms": copy_busy / 1000,
        "utilization": utilization,
        "overlap_ms": overlap / 1000,
        "idle_gaps": len(idle_intervals),
        "idle_time_ms": sum(idle_intervals) / 1000
    }

    print("\n" + "=" * 55)
    print("GPU TRACE ANALYSIS")
    print("=" * 55)

    print(f"File                 : {filename}")
    print(f"Profile window       : {result['window_ms']:.3f} ms")
    print(f"Kernel busy time     : {result['kernel_ms']:.3f} ms")
    print(f"Copy busy time       : {result['copy_ms']:.3f} ms")
    print(f"GPU kernel utilization: {result['utilization']:.2f}%")
    print(f"Copy/kernel overlap  : {result['overlap_ms']:.3f} ms")
    print(f"Idle gaps (>50 us)   : {result['idle_gaps']}")
    print(f"Total idle time      : {result['idle_time_ms']:.3f} ms")

    print("=" * 55)

    return result


def compare_traces(baseline, optimized):
    print("\n" + "=" * 65)
    print("BASELINE vs OPTIMIZED COMPARISON")
    print("=" * 65)

    print(f"{'Metric':<25}{'Baseline':>18}{'Optimized':>18}")

    metrics = [
        ("Profile window (ms)", "window_ms"),
        ("Kernel busy (ms)", "kernel_ms"),
        ("Copy busy (ms)", "copy_ms"),
        ("Utilization (%)", "utilization"),
        ("Overlap (ms)", "overlap_ms"),
        ("Idle gaps", "idle_gaps"),
        ("Idle time (ms)", "idle_time_ms")
    ]

    for label, key in metrics:
        print(
            f"{label:<25}"
            f"{baseline[key]:>18.2f}"
            f"{optimized[key]:>18.2f}"
        )

    speedup = (
        baseline["window_ms"] / optimized["window_ms"]
        if optimized["window_ms"] > 0 else 0
    )

    print("-" * 65)
    print(f"Profile-window ratio: {speedup:.2f}x")
    print("=" * 65)


def main():
    if len(sys.argv) not in (2, 3):
        print("Usage:")
        print("python analyze_trace.py trace_baseline.json")
        print(
            "python analyze_trace.py "
            "trace_baseline.json trace_optimized.json"
        )
        return

    baseline = analyze_trace(sys.argv[1])

    if len(sys.argv) == 3:
        optimized = analyze_trace(sys.argv[2])

        if baseline is not None and optimized is not None:
            compare_traces(baseline, optimized)


if __name__ == "__main__":
    main()
