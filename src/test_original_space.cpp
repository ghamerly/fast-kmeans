/* Regression tests for OriginalSpaceKmeans inner products, cached squared norms,
 * and cross-algorithm clustering consistency.
 */

#include "annulus_kmeans.h"
#include "compare_kmeans.h"
#include "dataset.h"
#include "drake_kmeans.h"
#include "elkan_kmeans.h"
#include "general_functions.h"
#include "hamerly_kmeans.h"
#include "heap_kmeans.h"
#include "naive_kmeans.h"
#include "sort_kmeans.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

static uint64_t nextRng(uint64_t &state) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

static double refDotSeq(double const *a, double const *b, int d) {
    double sum = 0.0;
    for (int i = 0; i < d; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

static double refDist2Direct(double const *a, double const *b, int d) {
    double sum = 0.0;
    for (int i = 0; i < d; ++i) {
        double diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
}

static uint64_t bitsOf(double v) {
    uint64_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

static void checkCond(bool cond, char const *msg, int d) {
    if (!cond) {
        std::fprintf(stderr, "FAIL %s (d=%d)\n", msg, d);
        std::exit(1);
    }
}

static void checkClose(double got, double expected, double tol, char const *label, int d) {
    double err = std::fabs(got - expected);
    if (!(err <= tol)) {
        std::fprintf(stderr, "FAIL %s (d=%d): got=%.17g expected=%.17g err=%.3e tol=%.3e\n",
                     label, d, got, expected, err, tol);
        std::exit(1);
    }
}

static void testInnerProductsAndDistances() {
    // Cover short path (d < 4), exact 4-wide multiples, and all non-zero remainders.
    int const dims[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 128};
    int const numDims = static_cast<int>(sizeof(dims) / sizeof(dims[0]));

    for (int di = 0; di < numDims; ++di) {
        int d = dims[di];
        int n = 10;
        unsigned short k = 4;
        Dataset ds(n, d);
        uint64_t rng = 0x517cc1b727220a95ULL ^ static_cast<uint64_t>(d * 131 + 1);
        for (int i = 0; i < n * d; ++i) {
            // Exact binary dyadics for small dims to catch any missing lane or tail element.
            int v = static_cast<int>(nextRng(rng) % 33) - 16;
            ds.data[i] = static_cast<double>(v) * 0.25;
        }
        // Make point 0 all zeros and point 1 equal to point 2.
        for (int j = 0; j < d; ++j) {
            ds(0, j) = 0.0;
            ds(2, j) = ds(1, j);
        }

        // Leave cluster 3 initially empty to verify empty-cluster cNorm2 initialization/invariance.
        std::vector<unsigned short> asgn(n);
        for (int i = 0; i < n; ++i) {
            asgn[i] = static_cast<unsigned short>(i % 3);
        }

        NaiveKmeans km;
        km.initialize(&ds, k, asgn.data(), 1);
        Dataset const *centers = km.getCenters();

        for (int i = 0; i < n; ++i) {
            double const *xi = ds.data + i * d;
            double refPP = refDotSeq(xi, xi, d);
            double gotPP = km.pointPointInnerProduct(i, i);
            if (d < 4) {
                checkCond(bitsOf(gotPP) == bitsOf(refPP), "pointPoint bit-exact d<4", d);
            }
            checkClose(gotPP, refPP, 1e-11, "pointPointInnerProduct", d);

            int next = (i + 1) % n;
            double refCross = refDotSeq(xi, ds.data + next * d, d);
            double gotCross = km.pointPointInnerProduct(i, next);
            if (d < 4) {
                checkCond(bitsOf(gotCross) == bitsOf(refCross), "pointPointCross bit-exact d<4", d);
            }
            checkClose(gotCross, refCross, 1e-11, "pointPointCross", d);

            for (unsigned short c = 0; c < k; ++c) {
                double const *cj = centers->data + c * d;
                double refPC = refDotSeq(xi, cj, d);
                double gotPC = km.pointCenterInnerProduct(i, c);
                if (d < 4) {
                    checkCond(bitsOf(gotPC) == bitsOf(refPC), "pointCenter bit-exact d<4", d);
                }
                checkClose(gotPC, refPC, 1e-11, "pointCenterInnerProduct", d);

                double refD2 = refDist2Direct(xi, cj, d);
                double gotD2 = km.pointCenterDist2(i, c);
                double tol = (refD2 + 1.0) * 1e-12;
                checkClose(gotD2, refD2, tol, "pointCenterDist2", d);
            }
        }

        for (unsigned short c1 = 0; c1 < k; ++c1) {
            double const *a = centers->data + c1 * d;
            checkCond(km.centerCenterDist2(c1, c1) == 0.0, "centerCenterDist2 self zero", d);
            for (unsigned short c2 = 0; c2 < k; ++c2) {
                double const *b = centers->data + c2 * d;
                double refCC = refDotSeq(a, b, d);
                double gotCC = km.centerCenterInnerProduct(c1, c2);
                if (d < 4) {
                    checkCond(bitsOf(gotCC) == bitsOf(refCC), "centerCenter bit-exact d<4", d);
                }
                checkClose(gotCC, refCC, 1e-11, "centerCenterInnerProduct", d);

                checkCond(bitsOf(gotCC) == bitsOf(km.centerCenterInnerProduct(c2, c1)), "centerCenter symmetry", d);

                double refD2 = refDist2Direct(a, b, d);
                double gotD2 = km.centerCenterDist2(c1, c2);
                checkClose(gotD2, refD2, (refD2 + 1.0) * 1e-12, "centerCenterDist2", d);
                checkClose(gotD2, km.centerCenterDist2(c2, c1), (refD2 + 1.0) * 1e-12, "centerCenterDist2 symmetry", d);
            }
        }

        // Re-initialize on the same instance to verify clean memory and norm refresh.
        std::vector<unsigned short> asgn2(n, 0);
        km.initialize(&ds, k, asgn2.data(), 1);
        checkClose(km.pointCenterDist2(1, 0), refDist2Direct(ds.data + d, km.getCenters()->data, d),
                   1e-9, "reinit pointCenterDist2", d);
    }

    // Verify non-exact (irrational-like) values where 4-way lanes and tail must all contribute.
    int const d = 19;
    Dataset ds(4, d);
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < d; ++j) {
            ds(i, j) = std::sin(static_cast<double>(i * 31 + j * 7 + 1)) * 10.0;
        }
    }
    std::vector<unsigned short> asgn = {0, 1, 0, 1};
    NaiveKmeans km;
    km.initialize(&ds, 2, asgn.data(), 1);
    #ifdef COUNT_DISTANCES
    long long before = km.numDistances;
    #endif
    double d2_0 = km.pointCenterDist2(0, 1);
    double d2_c = km.centerCenterDist2(0, 1);
    #ifdef COUNT_DISTANCES
    checkCond(km.numDistances == before + 2, "COUNT_DISTANCES increment", d);
    #endif
    double ref0 = refDist2Direct(ds.data, km.getCenters()->data + d, d);
    double refc = refDist2Direct(km.getCenters()->data, km.getCenters()->data + d, d);
    checkClose(d2_0, ref0, 1e-10, "sin pointCenterDist2", d);
    checkClose(d2_c, refc, 1e-10, "sin centerCenterDist2", d);
}

static void testAllAlgorithmsAgree(Dataset const &ds, unsigned short k, uint64_t seed) {
    Dataset initC(k, ds.d);
    uint64_t rng = seed;
    std::vector<int> chosen;
    while (static_cast<int>(chosen.size()) < k) {
        int idx = static_cast<int>(nextRng(rng) % static_cast<uint64_t>(ds.n));
        bool dup = false;
        for (size_t i = 0; i < chosen.size(); ++i) {
            if (chosen[i] == idx) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            int row = static_cast<int>(chosen.size());
            std::memcpy(initC.data + row * ds.d, ds.data + idx * ds.d, sizeof(double) * ds.d);
            chosen.push_back(idx);
        }
    }
    std::vector<unsigned short> initAsgn(ds.n, 0);
    assign(ds, initC, initAsgn.data());

    int b = k / 4;
    if (b < 2) b = 2;
    if (k <= b) b = k - 1;

    Kmeans *algos[7] = {
        new NaiveKmeans(),
        new HamerlyKmeans(),
        new ElkanKmeans(),
        new AnnulusKmeans(),
        new DrakeKmeans(b),
        new CompareKmeans(),
        new HeapKmeans()
    };

    int refIters = -1;
    double refSse = 0.0;
    std::vector<unsigned short> refAsgn;
    std::vector<double> refCenters;

    for (int a = 0; a < 7; ++a) {
        std::vector<unsigned short> work = initAsgn;
        algos[a]->initialize(&ds, k, work.data(), 1);
        int iters = algos[a]->run(100);
        double sse = algos[a]->getSSE();
        Dataset const *c = algos[a]->getCenters();
        checkCond(c != NULL, "getCenters non-null", ds.d);
        if (a == 0) {
            refIters = iters;
            refSse = sse;
            refAsgn = work;
            refCenters.assign(c->data, c->data + c->nd);
        } else {
            checkCond(iters == refIters, "algorithm iteration match", ds.d);
            checkCond(work == refAsgn, "algorithm assignment match", ds.d);
            checkClose(sse, refSse, (refSse + 1.0) * 1e-12, "algorithm SSE match", ds.d);
            for (int idx = 0; idx < c->nd; ++idx) {
                if (a != 6) {
                    // Algorithms 0..5 visit points in 0..n-1 order, so center sums match bit-for-bit.
                    checkCond(bitsOf(c->data[idx]) == bitsOf(refCenters[idx]), "center bit-exact match", ds.d);
                } else {
                    // HeapKmeans visits points in priority-queue order, which can reorder sumNewCenters by <= 1e-11.
                    checkClose(c->data[idx], refCenters[idx], (std::fabs(refCenters[idx]) + 1.0) * 1e-11, "heap center", ds.d);
                }
            }
        }
        delete algos[a];
    }
}

static void testClusteringEndToEnd() {
    // 1. Multi-dimensional synthetic dataset (exercises 4-way path + tail + center movement + Annulus norms)
    int const n = 300;
    int const d = 23;
    unsigned short const k = 12;
    Dataset ds(n, d);
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    std::vector<double> centers(k * d);
    for (int i = 0; i < k * d; ++i) {
        centers[i] = static_cast<double>(static_cast<int>(nextRng(rng) % 2001) - 1000) * 0.01;
    }
    for (int i = 0; i < n; ++i) {
        int c = i % k;
        for (int j = 0; j < d; ++j) {
            double noise = static_cast<double>(static_cast<int>(nextRng(rng) % 201) - 100) * 0.01;
            ds(i, j) = centers[c * d + j] + noise;
        }
    }
    testAllAlgorithmsAgree(ds, k, 0x12345ULL);

    // 2. Low-dimensional dataset (d = 3, exercises short path)
    Dataset ds3(200, 3);
    for (int i = 0; i < 200 * 3; ++i) {
        ds3.data[i] = static_cast<double>(static_cast<int>(nextRng(rng) % 1000)) * 0.1;
    }
    testAllAlgorithmsAgree(ds3, 8, 0x6789aULL);

    // 3. Shipped smallDataset.txt if reachable from src/ or repo root
    char const *paths[2] = {"../smallDataset.txt", "smallDataset.txt"};
    for (int pi = 0; pi < 2; ++pi) {
        std::ifstream in(paths[pi]);
        if (in) {
            int sn = 0, sd = 0;
            in >> sn >> sd;
            Dataset smallDs(sn, sd);
            for (int i = 0; i < sn * sd; ++i) {
                in >> smallDs.data[i];
            }
            testAllAlgorithmsAgree(smallDs, 10, 0x1111ULL);
            break;
        }
    }
}

int main() {
    testInnerProductsAndDistances();
    testClusteringEndToEnd();
    std::printf("PASS: test_original_space\n");
    return 0;
}
