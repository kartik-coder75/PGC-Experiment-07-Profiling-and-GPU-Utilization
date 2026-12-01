import argparse
import math
import time
import torch


def make_weights(n):
    generator = torch.Generator()
    generator.manual_seed(0)

    weights = torch.randn(n, n, generator=generator)
    weights = weights / math.sqrt(n)

    return weights.to("cuda")


def make_host_batches(rows, cols, pinned, unique=4):
    generator = torch.Generator()
    generator.manual_seed(42)

    batches = []

    for _ in range(unique):
        batch = torch.randn(
            rows,
            cols,
            generator=generator
        )

        if pinned:
            batch = batch.pin_memory()

        batches.append(batch)

    return batches


def compute(x, weights, reps):
    y = x

    for _ in range(reps):
        y = y @ weights
        y = torch.relu(y)
        y.mul_(0.5).add_(1.0)

    return y.sum(dim=1)

def run_baseline(host, weights, batches, reps):
    results = []

    torch.cuda.synchronize()
    start = time.perf_counter()

    for i in range(batches):
        # Copy data from CPU to GPU (blocking)
        x = host[i % len(host)].cuda()

        # Perform computation on GPU
        result = compute(x, weights, reps)

        # Copy result back from GPU to CPU (blocking)
        output = result.cpu()

        results.append(output)

    torch.cuda.synchronize()
    end = time.perf_counter()

    return results, end - start

def run_optimized(host, weights, batches, reps):
    device = torch.device("cuda")

    # Two reusable GPU buffers
    buffers = [
        torch.empty_like(host[0], device=device),
        torch.empty_like(host[0], device=device)
    ]

    # Separate CUDA streams for copying and computation
    copy_stream = torch.cuda.Stream()
    compute_stream = torch.cuda.Stream()

    # Events to coordinate the two streams
    copied = [torch.cuda.Event() for _ in range(2)]
    freed = [torch.cuda.Event() for _ in range(2)]

    # Output memory on CPU
    output_host = torch.empty(
        (batches, host[0].shape[0]),
        pin_memory=True
    )

    results = []

    torch.cuda.synchronize()
    start = time.perf_counter()

    for i in range(batches):
        k = i % 2

        # Wait until this GPU buffer is free
        if i >= 2:
            copy_stream.wait_event(freed[k])

        # Copy next batch from CPU to GPU
        with torch.cuda.stream(copy_stream):
            buffers[k].copy_(
                host[i % len(host)],
                non_blocking=True
            )
            copied[k].record(copy_stream)

        # Ensure computation waits for the data copy
        with torch.cuda.stream(compute_stream):
            compute_stream.wait_event(copied[k])

            result = compute(buffers[k], weights, reps)

            # Copy result back to pinned CPU memory
            output_host[i].copy_(result, non_blocking=True)

            # Mark this GPU buffer as free after computation
            freed[k].record(compute_stream)

    torch.cuda.synchronize()
    end = time.perf_counter()

    return output_host, end - start

def profile_workload(mode, host, weights, batches, reps):
    activities = [
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA
    ]

    with torch.profiler.profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True
    ) as prof:

        if mode == "baseline":
            run_baseline(host, weights, batches, reps)
        else:
            run_optimized(host, weights, batches, reps)

    prof.export_chrome_trace(f"trace_{mode}.json")

    print("\nGPU Profiling Results:")
    print(
        prof.key_averages().table(
            sort_by="self_cuda_time_total",
            row_limit=15
        )
    )

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["baseline", "optimized"],
        required=True
    )

    parser.add_argument("--batches", type=int, default=200)
    parser.add_argument("--rows", type=int, default=16384)
    parser.add_argument("--cols", type=int, default=1024)
    parser.add_argument("--reps", type=int, default=3)

    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-batches", type=int, default=10)
    args = parser.parse_args()

    print("GPU:", torch.cuda.get_device_name(0))
    print("Mode:", args.mode)

    weights = make_weights(args.cols)

    host = make_host_batches(
        args.rows,
        args.cols,
        pinned=(args.mode == "optimized")
    )
    if args.profile:
        profile_workload(
        args.mode,
        host,
        weights,
        args.profile_batches,
        args.reps
        )
        return

    if args.mode == "baseline":
        results, total_time = run_baseline(
            host, weights, args.batches, args.reps
        )
        checksum = sum(x.sum().item() for x in results)

    else:
        results, total_time = run_optimized(
            host, weights, args.batches, args.reps
        )
        checksum = results.sum().item()

    print(f"Total time: {total_time:.4f} seconds")
    print(f"Time per batch: {total_time / args.batches * 1000:.2f} ms")
    print(f"Throughput: {args.batches / total_time:.2f} batches/second")
    print(f"Checksum: {checksum:.4f}")


if __name__ == "__main__":
    main()