#pragma once
#if defined(_WIN32) && defined(estimation_EXPORTS)
#define EST_API __declspec(dllexport)
#else
#define EST_API
#endif
// Inputs validated in Python. x and P are updated in-place. Matrices are row major.
extern "C" {
EST_API int predict_state(int n, double* x, double* p, const double* f, const double* q);
EST_API int correct_state(int n, int m, double* x, double* p, const double* z,
                          const double* h, const double* r, double gate, double* nis);
}
