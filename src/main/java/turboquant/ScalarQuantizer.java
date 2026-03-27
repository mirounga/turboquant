package turboquant;

/**
 * Scalar quantizer with pre-computed codebook centroids derived from
 * the paper's analysis of the Beta distribution on hypersphere coordinates.
 * <p>
 * In high dimensions, each coordinate of a randomly rotated unit vector
 * follows approximately N(0, 1/d). The optimal Lloyd-Max centroids for
 * this Gaussian are pre-computed for bit-widths 1 through 4.
 * </p>
 * <p>
 * From Google's TurboQuant paper (ICLR 2026, arXiv:2504.19874).
 * </p>
 */
public final class ScalarQuantizer {

    /**
     * Pre-computed optimal centroid multipliers for Gaussian N(0,1).
     * Actual centroids = multipliers[b][i] / sqrt(d).
     */
    private static final double[][] CENTROID_MULTIPLIERS = {
        // b=1: +/- sqrt(2/pi)
        { -0.7979, 0.7979 },
        // b=2: 4 centroids
        { -1.5104, -0.4528, 0.4528, 1.5104 },
        // b=3: 8 centroids
        { -2.1519, -1.3440, -0.7560, -0.2451, 0.2451, 0.7560, 1.3440, 2.1519 },
        // b=4: 16 centroids
        { -2.7326, -2.0690, -1.6180, -1.2562, -0.9423, -0.6568, -0.3881, -0.1284,
           0.1284,  0.3881,  0.6568,  0.9423,  1.2562,  1.6180,  2.0690,  2.7326 }
    };

    private final int bitWidth;
    private final int numCentroids;
    private final double[] centroids;
    private final double[] boundaries;

    /**
     * Create a scalar quantizer for the given bit-width and dimension.
     *
     * @param bitWidth The number of bits per coordinate (1-4).
     * @param dimension The vector dimension (used for scaling centroids).
     * @throws IllegalArgumentException if bitWidth is not in range 1-4.
     */
    public ScalarQuantizer(int bitWidth, int dimension) {
        if (bitWidth < 1 || bitWidth > 4) {
            throw new IllegalArgumentException("Bit-width must be 1..4, got " + bitWidth);
        }
        this.bitWidth = bitWidth;
        this.numCentroids = 1 << bitWidth;

        double scale = 1.0 / Math.sqrt(dimension);
        double[] multipliers = CENTROID_MULTIPLIERS[bitWidth - 1];

        this.centroids = new double[numCentroids];
        for (int i = 0; i < numCentroids; i++) {
            centroids[i] = multipliers[i] * scale;
        }

        this.boundaries = new double[numCentroids - 1];
        for (int i = 0; i < boundaries.length; i++) {
            boundaries[i] = (centroids[i] + centroids[i + 1]) / 2.0;
        }
    }

    /**
     * Quantize a single scalar value to a centroid index.
     *
     * @param value The value to quantize.
     * @return The index of the nearest centroid.
     */
    public int quantize(double value) {
        for (int i = 0; i < boundaries.length; i++) {
            if (value < boundaries[i]) return i;
        }
        return boundaries.length;
    }

    /**
     * Dequantize: look up the centroid for a given index.
     *
     * @param index The centroid index.
     * @return The centroid value.
     */
    public double dequantize(int index) {
        return centroids[index];
    }

    /**
     * Quantize an entire coordinate vector, returning index array.
     *
     * @param rotated The rotated vector to quantize.
     * @return Array of centroid indices.
     */
    public int[] quantizeVector(double[] rotated) {
        int[] indices = new int[rotated.length];
        for (int j = 0; j < rotated.length; j++) {
            indices[j] = quantize(rotated[j]);
        }
        return indices;
    }

    /**
     * Dequantize an index array back to a coordinate vector.
     *
     * @param indices The centroid indices.
     * @return The reconstructed vector.
     */
    public double[] dequantizeVector(int[] indices) {
        double[] result = new double[indices.length];
        for (int j = 0; j < indices.length; j++) {
            result[j] = dequantize(indices[j]);
        }
        return result;
    }

    public int getBitWidth() { return bitWidth; }
    public int getNumCentroids() { return numCentroids; }
    public double[] getCentroids() { return centroids.clone(); }
    public double[] getBoundaries() { return boundaries.clone(); }
}
