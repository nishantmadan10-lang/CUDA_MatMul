
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// Matrices store FP32 values in row-major order.
// Element (row, column) is at index row * n + column.
using Matrix = std::vector<float>;

// Generate identical inputs on every run with the same n and seed.
// Unsigned 32-bit arithmetic gives a defined, reproducible sequence.
inline Matrix input(int n, std::uint32_t seed)
{
    Matrix values(static_cast<std::size_t>(n) * n);
    std::uint32_t state = seed;

    for (float& value : values)
    {
        state = 1664525u * state + 1013904223u;

        // Exact binary fractions in the range [-1, 1).
        const int sample =
            static_cast<int>((state >> 16) & 255u) - 128;

        value = static_cast<float>(sample) / 128.0f;
    }

    return values;
}

// Read a positive command-line argument with a practical upper limit.
inline int positive(const char* text)
{
    std::size_t consumed = 0;
    const std::string argument(text);
    const int value = std::stoi(argument, &consumed);

    if (consumed != argument.size() || value < 1 || value > 8192)
    {
        throw std::runtime_error(
            "Expected an integer between 1 and 8192.");
    }

    return value;
}

// Independent reference calculation.
// Inputs are FP32, but products and accumulation use double precision.
// This runs OUTSIDE the measured CUDA intervals.
inline std::vector<double> reference(
    const Matrix& a,
    const Matrix& b,
    int n)
{
    std::vector<double> result(
        static_cast<std::size_t>(n) * n, 0.0);

    for (int row = 0; row < n; ++row)
    {
        for (int k = 0; k < n; ++k)
        {
            const double a_value =
                static_cast<double>(
                    a[static_cast<std::size_t>(row) * n + k]);

            for (int col = 0; col < n; ++col)
            {
                result[static_cast<std::size_t>(row) * n + col] +=
                    a_value *
                    static_cast<double>(
                        b[static_cast<std::size_t>(k) * n + col]);
            }
        }
    }

    return result;
}

// Check every output element against the reference.
// Returns the largest absolute error if all elements pass.
inline double validate(
    const Matrix& actual,
    const std::vector<double>& expected)
{
    if (actual.size() != expected.size())
    {
        throw std::runtime_error(
            "Correctness FAILED: output sizes differ.");
    }

    constexpr double absolute_tolerance = 1e-3;
    constexpr double relative_tolerance = 1e-3;
    double maximum_error = 0.0;

    for (std::size_t i = 0; i < actual.size(); ++i)
    {
        const double value = static_cast<double>(actual[i]);
        const double error = std::abs(value - expected[i]);

        const double allowed_error =
            absolute_tolerance +
            relative_tolerance * std::abs(expected[i]);

        if (!std::isfinite(value) ||
            !std::isfinite(expected[i]) ||
            error > allowed_error)
        {
            throw std::runtime_error(
                "Correctness FAILED at element " +
                std::to_string(i));
        }

        maximum_error = std::max(maximum_error, error);
    }

    return maximum_error;
}
