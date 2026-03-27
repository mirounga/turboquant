package turboquant;

import org.apache.commons.math4.legacy.linear.ArrayRealVector;
import org.apache.commons.rng.UniformRandomProvider;

/**
 * TurboQuant_mse: MSE-optimized vector quantizer.
 * <p>
 * Algorithm (from the paper):
 * <ol>
 *   <li>Rotate input: y = Pi * x  (Pi is a random orthogonal matrix)</li>
 *   <li>Scalar-quantize each coordinate of y using pre-computed centroids</li>
 *   <li>Store the centroid indices (b bits per coordinate)</li>
 * </ol>
 * </p>
 * <p>
 * Dequantization:
 * <ol>
 *   <li>Look up centroids from indices -&gt; y_tilde</li>
 *   <li>Inverse-rotate: x_tilde = Pi^T * y_tilde</li>
 * </ol>
 * </p>
 * <p>
 * MSE distortion: D_mse &lt;= (sqrt(3)*pi/2) * (1/4^b) for unit vectors.
 * </p>
 * <p>
 * From Google's TurboQuant paper (ICLR 2026, arXiv:2504.19874).
 * </p>
 */
public final class TurboQuantMSE {

    private final int dimension;
    private final int bitWidth;
    private final RandomRotation rotation;
    private final ScalarQuantizer scalarQ;

    /**
     * Create a TurboQuant MSE quantizer.
     *
     * @param dimension The vector dimension.
     * @param bitWidth The number of bits per coordinate (1-4).
     * @param rng Random source.
     */
    public TurboQuantMSE(int dimension, int bitWidth, UniformRandomProvider rng) {
        this.dimension = dimension;
        this.bitWidth = bitWidth;
        this.rotation = new RandomRotation(dimension, rng);
        this.scalarQ = new ScalarQuantizer(bitWidth, dimension);
    }

    /**
     * Quantize a vector to an array of centroid indices.
     *
     * @param x The input vector.
     * @return Array of centroid indices.
     */
    public int[] quantize(double[] x) {
        double[] rotated = rotation.rotate(x);
        return scalarQ.quantizeVector(rotated);
    }

    /**
     * Dequantize indices back to an approximate vector.
     *
     * @param indices The centroid indices.
     * @return The reconstructed vector.
     */
    public double[] dequantize(int[] indices) {
        double[] yTilde = scalarQ.dequantizeVector(indices);
        return rotation.inverseRotate(yTilde);
    }

    /**
     * Convenience: quantize and immediately dequantize, returning the reconstruction.
     *
     * @param x The input vector.
     * @return The reconstructed vector.
     */
    public double[] roundTrip(double[] x) {
        return dequantize(quantize(x));
    }

    /**
     * Compute the residual vector: r = x - dequantize(quantize(x)).
     * Used by TurboQuantProd for the second QJL stage.
     *
     * @param x The input vector.
     * @return The residual vector.
     */
    public double[] residual(double[] x) {
        ArrayRealVector xv = new ArrayRealVector(x);
        ArrayRealVector xTilde = new ArrayRealVector(roundTrip(x));
        return xv.subtract(xTilde).toArray();
    }

    public int getBitWidth() { return bitWidth; }
    public int getDimension() { return dimension; }
    public RandomRotation getRotation() { return rotation; }
    public ScalarQuantizer getScalarQuantizer() { return scalarQ; }
}
