
#include "common.hpp"
#include "matmul_kernels.cuh"

#include <chrono>
#include <iomanip>

// Stop the experiment if a CUDA operation fails.
inline void check_cuda(
    cudaError_t status,
    const char* operation)
{
    if (status != cudaSuccess)
    {
        throw std::runtime_error(
            std::string(operation) + ": " +
            cudaGetErrorString(status));
    }
}

#define CUDA_CHECK(operation) \
    check_cuda((operation), #operation)

using Clock = std::chrono::steady_clock;

inline double seconds_between(
    Clock::time_point start,
    Clock::time_point end)
{
    return std::chrono::duration<double>(end - start).count();
}

// Launch either implementation with the same block dimensions.
void launch_kernel(
    bool use_tiled,
    int tile,
    const float* a,
    const float* b,
    float* c,
    int n)
{
    const dim3 block(tile, tile);
    const dim3 grid(
        (n + tile - 1) / tile,
        (n + tile - 1) / tile);

    if (!use_tiled)
    {
        matmul_basic<<<grid, block>>>(a, b, c, n);
    }
    else if (tile == 8)
    {
        matmul_tiled<8><<<grid, block>>>(a, b, c, n);
    }
    else if (tile == 16)
    {
        matmul_tiled<16><<<grid, block>>>(a, b, c, n);
    }
    else
    {
        matmul_tiled<32><<<grid, block>>>(a, b, c, n);
    }

    CUDA_CHECK(cudaGetLastError());
}

int main(int argc, char** argv)
{
    try
    {
        if (argc != 5)
        {
            std::cerr
                << "Usage: matmul_cuda N tile repetitions output.csv\n";
            return 1;
        }

        const int n = positive(argv[1]);
        const int tile = positive(argv[2]);
        const int repetitions = positive(argv[3]);

        if (tile != 8 && tile != 16 && tile != 32)
        {
            throw std::runtime_error(
                "Tile must be 8, 16 or 32.");
        }

        // Use one GPU, even if the environment offers two.
        CUDA_CHECK(cudaSetDevice(0));

        cudaDeviceProp properties{};
        CUDA_CHECK(cudaGetDeviceProperties(&properties, 0));

        const std::size_t shared_bytes =
            2 * tile * tile * sizeof(float);

        if (tile * tile > properties.maxThreadsPerBlock ||
            tile > properties.maxThreadsDim[0] ||
            tile > properties.maxThreadsDim[1] ||
            shared_bytes > properties.sharedMemPerBlock)
        {
            throw std::runtime_error(
                "Requested tile exceeds GPU block resources.");
        }

        std::cout
            << "GPU: " << properties.name << '\n'
            << "Compute capability: "
            << properties.major << '.'
            << properties.minor << '\n'
            << "N: " << n
            << " | Tile: " << tile
            << " | Measured repetitions: "
            << repetitions << '\n';

        std::ofstream csv(argv[4]);

        if (!csv)
        {
            throw std::runtime_error(
                "Cannot open output CSV. Check its parent folder.");
        }

        csv << "implementation,n,threads,tile,trial,scope,"
               "seconds,gflops,max_abs_error\n";

        csv << std::scientific << std::setprecision(9);

        // Identical inputs for basic and tiled implementations.
        const Matrix a = input(n, 42);
        const Matrix b = input(n, 43);
        Matrix c(static_cast<std::size_t>(n) * n);

        std::cout
            << "Calculating CPU reference outside benchmark timers..."
            << std::endl;

        const auto expected = reference(a, b, n);
        const std::size_t bytes = c.size() * sizeof(float);

        float* device_a = nullptr;
        float* device_b = nullptr;
        float* device_c = nullptr;

        CUDA_CHECK(cudaMalloc(
            reinterpret_cast<void**>(&device_a), bytes));

        CUDA_CHECK(cudaMalloc(
            reinterpret_cast<void**>(&device_b), bytes));

        CUDA_CHECK(cudaMalloc(
            reinterpret_cast<void**>(&device_c), bytes));

        cudaEvent_t kernel_start;
        cudaEvent_t kernel_end;

        CUDA_CHECK(cudaEventCreate(&kernel_start));
        CUDA_CHECK(cudaEventCreate(&kernel_end));

        for (int method = 0; method < 2; ++method)
        {
            const bool use_tiled = (method == 1);

            const char* name =
                use_tiled ? "cuda_tiled" : "cuda_basic";

            // One unmeasured warmup for this implementation.
            CUDA_CHECK(cudaMemcpy(
                device_a, a.data(), bytes,
                cudaMemcpyHostToDevice));

            CUDA_CHECK(cudaMemcpy(
                device_b, b.data(), bytes,
                cudaMemcpyHostToDevice));

            launch_kernel(
                use_tiled, tile,
                device_a, device_b, device_c, n);

            CUDA_CHECK(cudaDeviceSynchronize());

            CUDA_CHECK(cudaMemcpy(
                c.data(), device_c, bytes,
                cudaMemcpyDeviceToHost));

            validate(c, expected);

            std::cout
                << name << ": warmup correctness PASS"
                << std::endl;

            double total_kernel_seconds = 0.0;
            double total_end_to_end_seconds = 0.0;

            for (int trial = 0; trial < repetitions; ++trial)
            {
                CUDA_CHECK(cudaDeviceSynchronize());

                const auto operation_start = Clock::now();

                CUDA_CHECK(cudaMemcpy(
                    device_a, a.data(), bytes,
                    cudaMemcpyHostToDevice));

                CUDA_CHECK(cudaMemcpy(
                    device_b, b.data(), bytes,
                    cudaMemcpyHostToDevice));

                const auto input_copy_end = Clock::now();

                CUDA_CHECK(cudaEventRecord(kernel_start));

                launch_kernel(
                    use_tiled, tile,
                    device_a, device_b, device_c, n);

                CUDA_CHECK(cudaEventRecord(kernel_end));
                CUDA_CHECK(cudaEventSynchronize(kernel_end));

                const auto output_copy_start = Clock::now();

                CUDA_CHECK(cudaMemcpy(
                    c.data(), device_c, bytes,
                    cudaMemcpyDeviceToHost));

                const auto operation_end = Clock::now();

                float kernel_milliseconds = 0.0f;

                CUDA_CHECK(cudaEventElapsedTime(
                    &kernel_milliseconds,
                    kernel_start,
                    kernel_end));

                // Validation is outside every measured interval.
                const double maximum_error =
                    validate(c, expected);

                const double durations[] = {
                    seconds_between(
                        operation_start, input_copy_end),

                    static_cast<double>(
                        kernel_milliseconds) / 1000.0,

                    seconds_between(
                        output_copy_start, operation_end),

                    seconds_between(
                        operation_start, operation_end)
                };

                const char* scopes[] = {
                    "h2d_host",
                    "kernel",
                    "d2h_host",
                    "end_to_end"
                };

                for (int scope = 0; scope < 4; ++scope)
                {
                    const bool compute_metric =
                        (scope == 1 || scope == 3);

                    const double gflops = compute_metric
                        ? (2.0 * n * n * n) /
                          (durations[scope] * 1e9)
                        : 0.0;

                    csv
                        << name << ','
                        << n << ','
                        << 0 << ','
                        << tile << ','
                        << trial << ','
                        << scopes[scope] << ','
                        << durations[scope] << ','
                        << gflops << ','
                        << maximum_error << '\n';
                }

                total_kernel_seconds += durations[1];
                total_end_to_end_seconds += durations[3];
            }

            std::cout
                << name << ": all measured trials PASS\n"
                << "  Mean kernel time: "
                << total_kernel_seconds / repetitions
                << " seconds\n"
                << "  Mean end-to-end time: "
                << total_end_to_end_seconds / repetitions
                << " seconds\n";
        }

        CUDA_CHECK(cudaEventDestroy(kernel_start));
        CUDA_CHECK(cudaEventDestroy(kernel_end));

        CUDA_CHECK(cudaFree(device_a));
        CUDA_CHECK(cudaFree(device_b));
        CUDA_CHECK(cudaFree(device_c));

        csv.flush();

        if (!csv)
        {
            throw std::runtime_error(
                "Failed while writing output CSV.");
        }

        std::cout << "Results saved to: " << argv[4] << '\n';
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "ERROR: " << error.what() << '\n';
        return 2;
    }
}
