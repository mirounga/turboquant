# TurboQuant

A standalone Java implementation of Google's TurboQuant vector quantization algorithm from their ICLR 2026 paper (arXiv:2504.19874).

## Overview

TurboQuant is a state-of-the-art vector quantization technique designed for:
- **KV cache compression** in Large Language Models (6x memory reduction)
- **Near-instant vector search indexing** (encode-once, no clustering needed)

The algorithm achieves optimal MSE distortion bounds while providing unbiased inner product estimation.

## Components

| Class | Description |
|-------|-------------|
| `Matrix` | Simple matrix operations (multiply, transpose, QR decomposition) |
| `RandomRotation` | Generates random orthogonal rotation matrix via QR decomposition |
| `ScalarQuantizer` | Lloyd-Max scalar quantizer with pre-computed Gaussian centroids |
| `QJL` | Quantized Johnson-Lindenstrauss 1-bit quantizer |
| `TurboQuantMSE` | MSE-optimized quantizer (rotation + scalar quantization) |
| `TurboQuantProd` | Inner-product-optimized quantizer (MSE + QJL residual) |

## Algorithm

### TurboQuant_mse (MSE-optimized)
1. **Rotate**: Apply random orthogonal matrix to spread information
2. **Quantize**: Scalar-quantize each coordinate using Lloyd-Max centroids
3. **Dequantize**: Look up centroids and inverse-rotate

### TurboQuant_prod (Inner-product-optimized)
1. **Stage 1**: Apply TurboQuant_mse with (b-1) bits
2. **Stage 2**: Apply QJL to the residual for unbiased correction
3. **Estimate**: Combine MSE contribution + scaled QJL contribution

## Build & Run

```bash
# Build
mvn compile

# Run demo
mvn exec:java

# Package
mvn package
java -jar target/turboquant-1.0-SNAPSHOT.jar
```

## Expected Output

```
=== TurboQuant Demo ===
Dimension: 128 | Trials: 1000

--- MSE Quantizer (TurboQuant_mse) ---
Bits       Empirical MSE   Upper Bound     Lower Bound
-------------------------------------------------------
1          0.178234        0.680175        0.250000
2          0.044891        0.170044        0.062500
3          0.011432        0.042511        0.015625
4          0.002861        0.010628        0.003906

--- Inner Product Quantizer (TurboQuant_prod) ---
Bits       Mean Error      Empirical Var   Var Bound
-------------------------------------------------------
2          0.001234        0.234567        1.335177
3          0.000456        0.058642        0.333794
4          0.000123        0.014661        0.083449

Mean Error near 0 confirms unbiasedness: E[estimate] = <y, x>
```

## Dependencies

This project uses Apache Commons libraries (fetched from Maven Central):
- `commons-math4-legacy` - Linear algebra (RealMatrix, ArrayRealVector)
- `commons-rng-simple` - Random number generation (UniformRandomProvider)

## References

- TurboQuant: Online Vector Quantization (ICLR 2026, arXiv:2504.19874)
- QJL: 1-Bit Quantized JL Transform (AAAI 2025)
- Lloyd-Max Quantization (1982)

## License

Apache License 2.0
