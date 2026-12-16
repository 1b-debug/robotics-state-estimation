#include "filter.h"
#include <Eigen/Dense>

using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using Vector = Eigen::VectorXd;
using Input = Eigen::Map<const Matrix>;

int predict_state(int n, double* x, double* p, const double* f, const double* q) {
    Eigen::Map<Vector> state(x, n);
    Eigen::Map<Matrix> covariance(p, n, n);
    Input transition(f, n, n), process(q, n, n);
    state = (transition * state).eval();
    covariance = (transition * covariance * transition.transpose() + process).eval();
    return state.allFinite() && covariance.allFinite() ? 1 : -1;
}

int correct_state(int n, int m, double* x, double* p, const double* z,
                  const double* h, const double* r, double gate, double* nis) {
    Eigen::Map<Vector> state(x, n);
    Eigen::Map<Matrix> covariance(p, n, n);
    Input observation(h, m, n), noise(r, m, m);
    const Vector residual = Eigen::Map<const Vector>(z, m) - observation * state;
    const Matrix cross = covariance * observation.transpose();
    const Eigen::LLT<Matrix> factor(observation * cross + noise);
    if (factor.info() != Eigen::Success) return -1;
    *nis = residual.dot(factor.solve(residual));
    if (!std::isfinite(*nis)) return -1;
    if (*nis > gate) return 0;
    const Matrix gain = factor.solve(cross.transpose()).transpose();
    const Matrix transform = Matrix::Identity(n, n) - gain * observation;
    state += gain * residual;
    covariance = (transform * covariance * transform.transpose()
                 + gain * noise * gain.transpose()).eval();
    return state.allFinite() && covariance.allFinite() ? 1 : -1;
}
