/* Authors: Greg Hamerly and Jonathan Drake
 * Feedback: hamerly@cs.baylor.edu
 * See: http://cs.baylor.edu/~hamerly/software/kmeans.php
 * Copyright 2014
 */

#include "original_space_kmeans.h"
#include "general_functions.h"
#include <algorithm>
#include <cmath>
#include <cassert>

static inline double dotProduct(double const *a, double const *b, int d) {
    if (d < 4) {
        double sum = 0.0;
        for (int i = 0; i < d; ++i) {
            sum += a[i] * b[i];
        }
        return sum;
    }

    double s0 = 0.0;
    double s1 = 0.0;
    double s2 = 0.0;
    double s3 = 0.0;
    int i = 0;
    for (; i + 4 <= d; i += 4) {
        s0 += a[i]     * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }

    double sum = (s0 + s1) + (s2 + s3);
    for (; i < d; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

OriginalSpaceKmeans::OriginalSpaceKmeans() : centers(NULL), sumNewCenters(NULL), xNorm2(NULL), cNorm2(NULL) { }

void OriginalSpaceKmeans::free() {
    for (int t = 0; t < numThreads; ++t) {
        delete sumNewCenters[t];
    }
    Kmeans::free();
    delete centers;
    delete [] sumNewCenters;
    delete [] xNorm2;
    delete [] cNorm2;
    centers = NULL;
    sumNewCenters = NULL;
    xNorm2 = NULL;
    cNorm2 = NULL;
}

/* This method moves the newCenters to their new locations, based on the
 * sufficient statistics in sumNewCenters. It also computes the centerMovement
 * and the center that moved the furthest.
 *
 * Parameters: none
 *
 * Return value: index of the furthest-moving centers
 */
int OriginalSpaceKmeans::move_centers() {
    int furthestMovingCenter = 0;
    for (int j = 0; j < k; ++j) {
        centerMovement[j] = 0.0;
        int totalClusterSize = 0;
        for (int t = 0; t < numThreads; ++t) {
            totalClusterSize += clusterSize[t][j];
        }
        if (totalClusterSize > 0) {
            for (int dim = 0; dim < d; ++dim) {
                double z = 0.0;
                for (int t = 0; t < numThreads; ++t) {
                    z += (*sumNewCenters[t])(j,dim);
                }
                z /= totalClusterSize;
                centerMovement[j] += (z - (*centers)(j, dim)) * (z - (*centers)(j, dim));
                (*centers)(j, dim) = z;
            }
            double const *cj = centers->data + j * d;
            cNorm2[j] = dotProduct(cj, cj, d);
        }
        centerMovement[j] = sqrt(centerMovement[j]);

        if (centerMovement[furthestMovingCenter] < centerMovement[j]) {
            furthestMovingCenter = j;
        }
    }

    #ifdef COUNT_DISTANCES
    numDistances += k;
    #endif

    return furthestMovingCenter;
}

void OriginalSpaceKmeans::initialize(Dataset const *aX, unsigned short aK, unsigned short *initialAssignment, int aNumThreads) {
    Kmeans::initialize(aX, aK, initialAssignment, aNumThreads);

    centers = new Dataset(k, d);
    sumNewCenters = new Dataset *[numThreads];
    centers->fill(0.0);

    xNorm2 = new double[n];
    cNorm2 = new double[k];
    std::fill(cNorm2, cNorm2 + k, 0.0);
    for (int i = 0; i < n; ++i) {
        double const *xi = x->data + i * d;
        xNorm2[i] = dotProduct(xi, xi, d);
    }

    for (int t = 0; t < numThreads; ++t) {
        sumNewCenters[t] = new Dataset(k, d, false);
        sumNewCenters[t]->fill(0.0);
        for (int i = start(t); i < end(t); ++i) {
            addVectors(sumNewCenters[t]->data + assignment[i] * d, x->data + i * d, d);
        }
    }

    // put the centers at their initial locations, based on clusterSize and
    // sumNewCenters
    move_centers();
}

void OriginalSpaceKmeans::changeAssignment(int xIndex, int closestCluster, int threadId) {
    unsigned short oldAssignment = assignment[xIndex];
    Kmeans::changeAssignment(xIndex, closestCluster, threadId);
    double *xp = x->data + xIndex * d;
    subVectors(sumNewCenters[threadId]->data +  oldAssignment * d, xp, d);
    addVectors(sumNewCenters[threadId]->data + closestCluster * d, xp, d);
}

double OriginalSpaceKmeans::pointPointInnerProduct(int x1, int x2) const {
    return dotProduct(x->data + x1 * d, x->data + x2 * d, d);
}

double OriginalSpaceKmeans::pointCenterInnerProduct(int xndx, unsigned short cndx) const {
    return dotProduct(x->data + xndx * d, centers->data + cndx * d, d);
}

double OriginalSpaceKmeans::centerCenterInnerProduct(unsigned short c1, unsigned short c2) const {
    return dotProduct(centers->data + c1 * d, centers->data + c2 * d, d);
}

double OriginalSpaceKmeans::pointCenterDist2(int x1, unsigned short cndx) const {
    #ifdef COUNT_DISTANCES
    ++numDistances;
    #endif
    return xNorm2[x1] - 2.0 * dotProduct(x->data + x1 * d, centers->data + cndx * d, d) + cNorm2[cndx];
}

double OriginalSpaceKmeans::centerCenterDist2(unsigned short c1, unsigned short c2) const {
    #ifdef COUNT_DISTANCES
    ++numDistances;
    #endif
    if (c1 == c2) {
        return 0.0;
    }
    return cNorm2[c1] - 2.0 * dotProduct(centers->data + c1 * d, centers->data + c2 * d, d) + cNorm2[c2];
}

