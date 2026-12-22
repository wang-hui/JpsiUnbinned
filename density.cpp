// Continuous event densities, in GeV and cm. No histograms or interpolation.
// The event arrays stay alive for the lifetime of one fit process.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <omp.h>

namespace {
using std::exp;
using std::log;
using std::sqrt;
using std::vector;
constexpr double minMass = 2.5, maxMass = 3.5, minCt = -0.03, maxCt = 0.12;
constexpr double invSqrt2 = 0.7071067811865475244;
constexpr double invSqrt2pi = 0.39894228040143267794;

inline double mix(double weight, double first, double second) {
    return weight * first + (1 - weight) * second;
}
inline double gaussian(double x, double sigma) {
    double z = x / sigma;
    return invSqrt2pi * exp(-0.5 * z * z) / sigma;
}
inline double phi(double z) {
    return 0.5 * std::erfc(-z * invSqrt2);
}

// Exponential convolved with a Gaussian. At large positive erfc argument,
// use the asymptotic expansion of erfcx to avoid infinity times zero.
inline double exTerm(double x, double sigma, double tau) {
    const double z = x / sigma, ratio = sigma / tau;
    const double a = (ratio - z) * invSqrt2;
    if (a > 24.) {
        double h = 0.5 / (a * a);
        double series = 1 - h * (1 - 3 * h * (1 - 5 * h * (1 - 7 * h * (1 - 9 * h))));
        return exp(-0.5 * z * z) * series / (2 * sqrt(M_PI) * a);
    }
    return 0.5 * exp(0.5 * ratio * ratio - x / tau) * std::erfc(a);
}
inline double exCDF(double x, double sigma, double tau) {
    return phi(x / sigma) - exTerm(x, sigma, tau);
}
struct Resolution {
    double sigma, ratio, weight;
    double density(double x) const {
        return mix(weight, gaussian(x, sigma), gaussian(x, sigma * ratio));
    }
    double cdf(double x) const { return mix(weight, phi(x / sigma), phi(x / (sigma * ratio))); }
    double tail(double x, double tau) const {
        return mix(weight, exTerm(x, sigma, tau), exTerm(x, sigma * ratio, tau)) / tau;
    }
    double tailIntegral(double lo, double hi, double tau) const {
        return mix(weight, exCDF(hi, sigma, tau) - exCDF(lo, sigma, tau),
                   exCDF(hi, sigma * ratio, tau) - exCDF(lo, sigma * ratio, tau));
    }
};

// Named indices follow PARAMETER_NAMES in fit.py. Keep this list aligned with Python. validate.py
// checks every selected event sum.
enum Index {
    Prompt,
    Nonprompt,
    Background,
    Mean,
    Core,
    WideRatio,
    CoreWeight,
    Rad,
    RadScale,
    Bern1,
    Bern2,
    Bern3,
    Offset,
    Res,
    ResRatio,
    ResWeight,
    Outer,
    Tau,
    Long,
    BOffset,
    BRes,
    BRatio,
    BWeight,
    BTau,
    BLeftTau,
    BRight,
    BLeftConditional,
    Tilt,
    Curve,
    Corr,
    Skew,
    Widen,
    Asym,
    Slope,
    NegTilt,
    Short,
    Count
};
struct Events {
    int n;
    const double *mass, *ct;
    vector<double> reference, peak, low, conditional, central, decay, continuum, backgroundCt;
    vector<double> negativeMass, centralMass, negativeCt, centralCt;
    std::array<double, Count> previous{};
    bool first = true;
    double referenceYield[3] = {};
    bool relative = false;
    Events(int size, const double *m, const double *t)
        : n(size), mass(m), ct(t), reference(n), peak(n), low(n), conditional(n), central(n), decay(n),
          continuum(n), backgroundCt(n), negativeMass(n), centralMass(n), negativeCt(n), centralCt(n) {}

    double evaluate(const double *p, const double *massNorm, double *perEvent) {
        auto changed = [&](std::initializer_list<Index> indices) {
            if (first)
                return true;
            for (Index i : indices)
                if (previous[i] != p[i])
                    return true;
            return false;
        };
        const bool massChanged = changed({Mean, Core, WideRatio, CoreWeight, RadScale});
        const bool promptChanged =
            changed({Mean, Offset, Res, ResRatio, ResWeight, Outer, Corr, Skew, Widen, Asym, Slope});
        const bool centralChanged = changed({Offset, Res, ResRatio, ResWeight, Outer});
        const bool decayChanged = changed({Offset, Res, ResRatio, ResWeight, Tau, Long});
        const bool bgMassChanged = changed({Bern1, Bern2, Bern3, Tilt, Curve, NegTilt});
        const bool bgCtChanged = changed({BOffset, BRes, BRatio, BWeight, BTau, BLeftTau, Short});
        const Resolution sig{p[Res], p[ResRatio], p[ResWeight]};
        const Resolution bg{p[BRes], p[BRatio], p[BWeight]};
        const double left = minCt - p[Offset], right = maxCt - p[Offset];
        const double bgLeft = minCt - p[BOffset], bgRight = maxCt - p[BOffset];
        const double wide = p[Core] * p[WideRatio];
        const double massLeft = minMass - p[Mean], massRight = maxMass - p[Mean];
        const double narrowNorm = phi(massRight / p[Core]) - phi(massLeft / p[Core]);
        const double wideNorm = phi(massRight / wide) - phi(massLeft / wide);
        const double lowNorm =
            exCDF(-massLeft, wide, p[RadScale]) - exCDF(-massRight, wide, p[RadScale]);
        const double centralNorm =
            mix(p[Outer], phi(right / (3.25 * sig.sigma)) - phi(left / (3.25 * sig.sigma)),
                sig.cdf(right) - sig.cdf(left));
        const double tauNorm = sig.tailIntegral(left, right, p[Tau]);
        const double longNorm = sig.tailIntegral(left, right, 2 * p[Tau]);
        const double bgPromptNorm = bg.cdf(bgRight) - bg.cdf(bgLeft);
        const double bgPositiveNorm = bg.tailIntegral(bgLeft, bgRight, p[BTau]);
        const double bgShortNorm = bg.tailIntegral(bgLeft, bgRight, .009);
        const double bgNegativeNorm = bg.tailIntegral(-bgRight, -bgLeft, p[BLeftTau]);
        const double b1 = exp(p[Bern1]), b2 = exp(p[Bern2]), b3 = exp(p[Bern3]);

        // Fixed blocks make the sum reproducible across thread counts.
        constexpr int blockSize = 1024;
        int blocks = (n + blockSize - 1) / blockSize;
        vector<double> sums(blocks);
#pragma omp parallel for schedule(static)
        for (int block = 0; block < blocks; block++) {
            const int begin = block * blockSize, end = std::min(n, begin + blockSize);
            if (massChanged)
                for (int i = begin; i < end; i++) {
                    double x = mass[i] - p[Mean];
                    peak[i] = mix(p[CoreWeight], gaussian(x, p[Core]) / narrowNorm,
                                  gaussian(x, wide) / wideNorm);
                    low[i] = exTerm(-x, wide, p[RadScale]) / (p[RadScale] * lowNorm);
                }
            if (promptChanged)
                for (int i = begin; i < end; i++) {
                    const double coordinate = 3 * std::tanh((mass[i] - p[Mean]) / .12);
                    const double shift = sig.sigma * coordinate * (p[Corr] + p[Skew] * coordinate);
                    const double width = sig.sigma * exp(p[Widen] * coordinate * coordinate);
                    const double middleShift = p[Asym] + p[Slope] * coordinate;
                    const double outerShift = 3 * p[Asym] + 2 * p[Slope] * coordinate;
                    auto promptCDF = [&](double x) {
                        double z = (x - shift) / width;
                        return mix(p[Outer], phi((z - outerShift) / 3.25),
                                   mix(sig.weight, phi(z), phi((z - middleShift) / sig.ratio)));
                    };
                    double z = (ct[i] - p[Offset] - shift) / width;
                    double density =
                        mix(p[Outer], gaussian(z - outerShift, 3.25),
                            mix(sig.weight, gaussian(z, 1.), gaussian(z - middleShift, sig.ratio)));
                    conditional[i] = density / (width * (promptCDF(right) - promptCDF(left)));
                }
            if (centralChanged)
                for (int i = begin; i < end; i++) {
                    double x = ct[i] - p[Offset];
                    central[i] =
                        mix(p[Outer], gaussian(x, 3.25 * sig.sigma), sig.density(x)) / centralNorm;
                }
            if (decayChanged)
                for (int i = begin; i < end; i++) {
                    double x = ct[i] - p[Offset];
                    decay[i] =
                        mix(p[Long], sig.tail(x, 2 * p[Tau]) / longNorm, sig.tail(x, p[Tau]) / tauNorm);
                }
            if (bgMassChanged)
                for (int i = begin; i < end; i++) {
                    double x = mass[i] - minMass, y = 1 - x, delta = mass[i] - 3.;
                    double poly = y * y * y + 3 * b1 * x * y * y + 3 * b2 * x * x * y + b3 * x * x * x;
                    double tilted = poly * exp(delta * (p[Tilt] + p[Curve] * delta));
                    continuum[i] = poly / massNorm[0];
                    centralMass[i] = tilted / massNorm[1];
                    negativeMass[i] = tilted * exp(delta * p[NegTilt]) / massNorm[2];
                }
            if (bgCtChanged)
                for (int i = begin; i < end; i++) {
                    double x = ct[i] - p[BOffset];
                    backgroundCt[i] = mix(p[Short], bg.tail(x, .009) / bgShortNorm,
                                          bg.tail(x, p[BTau]) / bgPositiveNorm);
                    negativeCt[i] = bg.tail(-x, p[BLeftTau]) / bgNegativeNorm;
                    centralCt[i] = bg.density(x) / bgPromptNorm;
                }
            double total = 0.;
            for (int i = begin; i < end; i++) {
                double prompt = mix(p[Rad], low[i] * central[i], peak[i] * conditional[i]);
                double displaced = mix(p[Rad], low[i], peak[i]) * decay[i];
                double background = mix(p[BRight], continuum[i] * backgroundCt[i],
                                        mix(p[BLeftConditional], negativeMass[i] * negativeCt[i],
                                            centralMass[i] * centralCt[i]));
                double intensity =
                    p[Prompt] * prompt + p[Nonprompt] * displaced + p[Background] * background;
                if (perEvent)
                    perEvent[i] = intensity;
                if (relative)
                    total += log(intensity / reference[i]);
                else {
                    reference[i] = intensity;
                    total += log(intensity / n);
                }
            }
            sums[block] = total;
        }
        std::copy(p, p + Count, previous.begin());
        first = false;
        long double result = p[Prompt] + p[Nonprompt] + p[Background] - n;
        if (relative) {
            result = (p[Prompt] - referenceYield[0]) + (p[Nonprompt] - referenceYield[1]) +
                     (p[Background] - referenceYield[2]);
        } else {
            std::copy(p, p + 3, referenceYield);
            relative = true;
        }
        for (double sum : sums)
            result -= sum;
        return double(result);
    }
};
} // namespace
extern "C" {
Events *make_events(int n, const double *mass, const double *ct, int threads) {
    omp_set_num_threads(threads);
    return new Events(n, mass, ct);
}
double nll(Events *data, const double *p, const double *norm, double *out) {
    return data->evaluate(p, norm, out);
}
void release(Events *data) {
    delete data;
}
}
