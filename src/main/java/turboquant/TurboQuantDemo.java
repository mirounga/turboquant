package turboquant;

import org.apache.commons.math4.legacy.linear.ArrayRealVector;
import org.apache.commons.math4.legacy.linear.RealVector;
import org.apache.commons.rng.UniformRandomProvider;
import org.apache.commons.rng.simple.RandomSource;

/**
 * Demonstrates the TurboQuant implementation using Apache Commons Math.
 * <p>
 * Shows:
 * <ol>
 *   <li>MSE quantizer (TurboQuant_mse) at various bit-widths</li>
 *   <li>Inner product quantizer (TurboQuant_prod) with unbiasedness check</li>
 *   <li>Comparison of empirical distortion against paper's theoretical bounds</li>
 * </ol>
 * </p>
 * <p>
 * From Google's TurboQuant paper (ICLR 2026, arXiv:2504.19874).
 * </p>
 */
public final class TurboQuantDemo {

    public static void main(String[] args) {
        int dimension = 128;
        int numTrials = 1000;
        long seed = 42L;

        System.out.println("=== TurboQuant Demo ===");
        System.out.println("Using Apache Commons Math");
        System.out.printf("Dimension: %d | Trials: %d%n%n", dimension, numTrials);

        runMSEDemo(dimension, numTrials, seed);
        System.out.println();
        runInnerProductDemo(dimension, numTrials, seed);
    }

    private static void runMSEDemo(int dimension, int numTrials, long seed) {
        System.out.println("--- MSE Quantizer (TurboQuant_mse) ---");
        System.out.printf("%-10s %-15s %-15s %-15s%n",
                "Bits", "Empirical MSE", "Upper Bound", "Lower Bound");
        System.out.println("-".repeat(55));

        for (int b = 1; b <= 4; b++) {
            UniformRandomProvider rng = RandomSource.MT.create(seed);
            TurboQuantMSE quantizer = new TurboQuantMSE(dimension, b, rng);

            double totalMSE = 0;
            for (int t = 0; t < numTrials; t++) {
                double[] x = randomUnitVector(dimension, rng);
                RealVector xv = new ArrayRealVector(x);
                RealVector xHat = new ArrayRealVector(quantizer.roundTrip(x));
                RealVector diff = xv.subtract(xHat);
                totalMSE += diff.dotProduct(diff);
            }
            double avgMSE = totalMSE / numTrials;

            double upperBound = Math.sqrt(3) * Math.PI / 2.0 * Math.pow(4, -b);
            double lowerBound = Math.pow(4, -b);

            System.out.printf("%-10d %-15.6f %-15.6f %-15.6f%n",
                    b, avgMSE, upperBound, lowerBound);
        }
    }

    private static void runInnerProductDemo(int dimension, int numTrials, long seed) {
        System.out.println("--- Inner Product Quantizer (TurboQuant_prod) ---");
        System.out.printf("%-10s %-15s %-15s %-15s%n",
                "Bits", "Mean Error", "Empirical Var", "Var Bound");
        System.out.println("-".repeat(55));

        for (int b = 2; b <= 4; b++) {
            UniformRandomProvider rng = RandomSource.MT.create(seed);
            TurboQuantProd quantizer = new TurboQuantProd(dimension, b, rng);

            double totalError = 0;
            double totalSqError = 0;

            for (int t = 0; t < numTrials; t++) {
                double[] x = randomUnitVector(dimension, rng);
                double[] y = randomGaussianVector(dimension, rng);

                double trueIP = new ArrayRealVector(x).dotProduct(new ArrayRealVector(y));

                TurboQuantProd.QuantizedResult qr = quantizer.quantize(x);
                double estimatedIP = quantizer.estimateInnerProduct(y, qr);

                double error = estimatedIP - trueIP;
                totalError += error;
                totalSqError += error * error;
            }

            double meanError = totalError / numTrials;
            double meanSqError = totalSqError / numTrials;
            double variance = meanSqError - meanError * meanError;

            double varBound = Math.sqrt(3) * Math.PI * Math.PI / dimension
                    * Math.pow(4, -b) * dimension;

            System.out.printf("%-10d %-15.6f %-15.6f %-15.6f%n",
                    b, meanError, variance, varBound);
        }

        System.out.println();
        System.out.println("Mean Error near 0 confirms unbiasedness: E[estimate] = <y, x>");
    }

    /**
     * Generate a random unit vector uniformly distributed on the hypersphere.
     */
    private static double[] randomUnitVector(int dimension, UniformRandomProvider rng) {
        double[] v = randomGaussianVector(dimension, rng);
        double norm = 0;
        for (double x : v) norm += x * x;
        norm = Math.sqrt(norm);
        for (int i = 0; i < v.length; i++) v[i] /= norm;
        return v;
    }

    /**
     * Generate a random Gaussian vector with N(0,1) entries.
     */
    private static double[] randomGaussianVector(int dimension, UniformRandomProvider rng) {
        double[] v = new double[dimension];
        for (int i = 0; i < dimension; i++) {
            double u1 = rng.nextDouble();
            double u2 = rng.nextDouble();
            v[i] = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
        }
        return v;
    }
}
