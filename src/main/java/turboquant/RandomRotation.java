package turboquant;

import org.apache.commons.math4.legacy.linear.Array2DRowRealMatrix;
import org.apache.commons.math4.legacy.linear.QRDecomposition;
import org.apache.commons.math4.legacy.linear.RealMatrix;
import org.apache.commons.rng.UniformRandomProvider;

/**
 * Generates a random orthogonal rotation matrix via QR decomposition
 * of a Gaussian random matrix. Multiplying any unit vector x by this
 * matrix produces a uniformly random point on the unit hypersphere,
 * which is the key first step of TurboQuant.
 * <p>
 * From Google's TurboQuant paper (ICLR 2026, arXiv:2504.19874).
 * </p>
 */
public final class RandomRotation {

    private final RealMatrix q;
    private final RealMatrix qTranspose;
    private final int dimension;

    /**
     * Create a random rotation matrix of the given dimension.
     *
     * @param dimension The dimension of the rotation matrix (d x d).
     * @param rng Random source for generating Gaussian values.
     */
    public RandomRotation(int dimension, UniformRandomProvider rng) {
        this.dimension = dimension;

        // Generate d x d matrix with N(0,1) entries
        double[][] gaussian = new double[dimension][dimension];
        for (int i = 0; i < dimension; i++) {
            for (int j = 0; j < dimension; j++) {
                gaussian[i][j] = nextGaussian(rng);
            }
        }

        // QR decomposition gives orthogonal Q
        this.q = new QRDecomposition(new Array2DRowRealMatrix(gaussian, false)).getQ();
        this.qTranspose = q.transpose();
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
     * Rotate: y = Pi * x
     *
     * @param x Input vector.
     * @return Rotated vector.
     */
    public double[] rotate(double[] x) {
        return q.operate(x);
    }

    /**
     * Inverse rotate: x_hat = Pi^T * y_tilde
     *
     * @param y Input vector.
     * @return Inverse-rotated vector.
     */
    public double[] inverseRotate(double[] y) {
        return qTranspose.operate(y);
    }

    /**
     * Get the dimension of this rotation.
     *
     * @return The dimension.
     */
    public int getDimension() {
        return dimension;
    }

    /**
     * Get the underlying orthogonal matrix Q.
     *
     * @return The Q matrix.
     */
    public RealMatrix getMatrix() {
        return q;
    }
}
