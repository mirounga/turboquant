package turboquant;

import org.apache.commons.math4.legacy.linear.ArrayRealVector;
import org.apache.commons.math4.legacy.linear.RealVector;
import org.apache.commons.rng.UniformRandomProvider;

/**
 * TurboQuant_prod: Inner-product-optimized vector quantizer.
 * <p>
 * Two-stage approach (from the paper):
 * <ul>
 *   <li>Stage 1: Apply TurboQuant_mse with (b-1) bits to minimize ||residual||</li>
 *   <li>Stage 2: Apply 1-bit QJL to the residual for unbiased inner product correction</li>
 * </ul>
 * </p>
 * <p>
 * Total bit-width = (b-1) + 1 = b bits per coordinate.
 * </p>
 * <p>
 * Key property: The inner product estimator is provably unbiased:
 * <pre>
 *   E[&lt;y, dequantize(quantize(x))&gt;] = &lt;y, x&gt;
 * </pre>
 * </p>
 * <p>
 * From Google's TurboQuant paper (ICLR 2026, arXiv:2504.19874).
 * </p>
 */
public final class TurboQuantProd {

    private final int dimension;
    private final int totalBitWidth;
    private final TurboQuantMSE mseStage;
    private final QJL qjlStage;

    /**
     * Create a TurboQuant inner product quantizer.
     *
     * @param dimension vector dimension d
     * @param totalBitWidth target bit-width b (must be &gt;= 2; stage 1 uses b-1, stage 2 uses 1)
     * @param rng random source
     * @throws IllegalArgumentException if totalBitWidth &lt; 2
     */
    public TurboQuantProd(int dimension, int totalBitWidth, UniformRandomProvider rng) {
        if (totalBitWidth < 2) {
            throw new IllegalArgumentException(
                "TurboQuantProd requires bit-width >= 2 (got " + totalBitWidth +
                "). Use QJL directly for 1-bit quantization.");
        }
        this.dimension = dimension;
        this.totalBitWidth = totalBitWidth;
        this.mseStage = new TurboQuantMSE(dimension, totalBitWidth - 1, rng);
        this.qjlStage = new QJL(dimension, rng);
    }

    /**
     * Quantize x, returning both MSE indices and QJL sign bits.
     *
     * @param x The input vector.
     * @return The quantized result containing MSE indices, QJL bits, and residual norm.
     */
    public QuantizedResult quantize(double[] x) {
        int[] mseIndices = mseStage.quantize(x);
        double[] residual = mseStage.residual(x);
        RealVector rv = new ArrayRealVector(residual);
        double residualNorm = rv.getNorm();

        byte[] qjlBits;
        if (residualNorm > 1e-10) {
            double[] normalizedResidual = rv.mapMultiply(1.0 / residualNorm).toArray();
            qjlBits = qjlStage.quantize(normalizedResidual);
        } else {
            qjlBits = new byte[dimension];
        }

        return new QuantizedResult(mseIndices, qjlBits, residualNorm);
    }

    /**
     * Dequantize back to an approximate vector.
     *
     * @param result The quantized result.
     * @return The reconstructed vector.
     */
    public double[] dequantize(QuantizedResult result) {
        RealVector msePart = new ArrayRealVector(mseStage.dequantize(result.mseIndices()));
        RealVector qjlPart = new ArrayRealVector(qjlStage.dequantize(result.qjlBits()));
        return msePart.add(qjlPart.mapMultiply(result.residualNorm())).toArray();
    }

    /**
     * Estimate &lt;y, x&gt; from quantized data without full dequantization.
     * <pre>
     * estimate = &lt;y, mse_dequant&gt; + residualNorm * qjl_estimate(y, qjlBits)
     * </pre>
     *
     * @param y The query vector.
     * @param result The quantized result for x.
     * @return The estimated inner product.
     */
    public double estimateInnerProduct(double[] y, QuantizedResult result) {
        RealVector yv = new ArrayRealVector(y);
        RealVector msePart = new ArrayRealVector(mseStage.dequantize(result.mseIndices()));
        double mseContrib = yv.dotProduct(msePart);
        double qjlContrib = qjlStage.estimateInnerProduct(y, result.qjlBits());
        return mseContrib + result.residualNorm() * qjlContrib;
    }

    public int getDimension() { return dimension; }
    public int getTotalBitWidth() { return totalBitWidth; }

    /**
     * Result of quantizing a vector with TurboQuantProd.
     *
     * @param mseIndices The MSE stage centroid indices.
     * @param qjlBits The QJL stage sign bits.
     * @param residualNorm The norm of the residual (for scaling QJL contribution).
     */
    public record QuantizedResult(int[] mseIndices, byte[] qjlBits, double residualNorm) {}
}
