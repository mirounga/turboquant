package turboquant;

import org.apache.commons.math4.legacy.linear.Array2DRowRealMatrix;
import org.apache.commons.math4.legacy.linear.RealMatrix;
import org.apache.commons.rng.UniformRandomProvider;

/**
 * Quantized Johnson-Lindenstrauss (QJL) 1-bit quantizer.
 * <p>
 * Encodes a d-dimensional vector x to d sign bits via:
 * <pre>
 *     Q(x) = sign(S * x)
 * </pre>
 * where S is a d x d random Gaussian matrix.
 * </p>
 * <p>
 * The inner product estimator uses:
 * <pre>
 *     estimate = (sqrt(pi/2) / d) * (S*y)^T * z
 * </pre>
 * which is provably unbiased: E[estimate] = &lt;y, x&gt;.
 * </p>
 * <p>
 * From QJL paper (AAAI 2025) and TurboQuant paper (ICLR 2026).
 * </p>
 */
public final class QJL {

    private final int dimension;
    private final RealMatrix projection; // S: d x d

    /**
     * Create a QJL quantizer.
     *
     * @param dimension The vector dimension.
     * @param rng Random source for generating Gaussian projection matrix.
     */
    public QJL(int dimension, UniformRandomProvider rng) {
        this.dimension = dimension;

        double[][] data = new double[dimension][dimension];
        for (int i = 0; i < dimension; i++) {
            for (int j = 0; j < dimension; j++) {
                data[i][j] = nextGaussian(rng);
            }
        }
        this.projection = new Array2DRowRealMatrix(data, false);
    }

    /**
     * Box-Muller transform to generate Gaussian from uniform random.
     */
    private static double nextGaussian(UniformRandomProvider rng) {
        double u1 = rng.nextDouble();
        double u2 = rng.nextDouble();
        return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
    }

    /**
     * Quantize: z = sign(S * x), stored as byte[] of +1/-1 values.
     *
     * @param x The input vector.
     * @return Array of sign bits (+1 or -1).
     */
    public byte[] quantize(double[] x) {
        double[] projected = projection.operate(x);
        byte[] z = new byte[dimension];
        for (int i = 0; i < dimension; i++) {
            z[i] = projected[i] >= 0 ? (byte) 1 : (byte) -1;
        }
        return z;
    }

    /**
     * Dequantize: reconstruct x_hat = (sqrt(pi/2) / d) * S^T * z.
     *
     * @param z The sign bits.
     * @return The reconstructed vector.
     */
    public double[] dequantize(byte[] z) {
        double scale = Math.sqrt(Math.PI / 2.0) / dimension;
        double[] zDouble = new double[dimension];
        for (int i = 0; i < dimension; i++) zDouble[i] = z[i];

        double[] raw = projection.transpose().operate(zDouble);
        for (int i = 0; i < dimension; i++) raw[i] *= scale;
        return raw;
    }

    /**
     * Estimate inner product &lt;y, x&gt; from quantized z = Q(x) without
     * full dequantization. More efficient for attention score computation.
     * <pre>
     * estimate = (sqrt(pi/2) / d) * sum_i (s_i^T y) * z_i
     * </pre>
     *
     * @param y The query vector.
     * @param z The quantized sign bits of x.
     * @return The estimated inner product.
     */
    public double estimateInnerProduct(double[] y, byte[] z) {
        double scale = Math.sqrt(Math.PI / 2.0) / dimension;
        double[] sy = projection.operate(y); // S * y
        double sum = 0.0;
        for (int i = 0; i < dimension; i++) {
            sum += sy[i] * z[i];
        }
        return scale * sum;
    }

    public int getDimension() { return dimension; }
    public RealMatrix getProjectionMatrix() { return projection; }
}
