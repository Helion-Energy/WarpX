/* Copyright 2024 The WarpX Community
 *
 * This file is part of WarpX.
 *
 * Authors: Roelof Groenewald (TAE Technologies)
 *
 * License: BSD-3-Clause-LBNL
 */
#ifndef WARPX_VELOCITY_COINCIDENCE_THINNING_H_
#define WARPX_VELOCITY_COINCIDENCE_THINNING_H_

#include "Particles/Algorithms/KineticEnergy.H"
#include "Resampling.H"
#include "Utils/Parser/ParserUtils.H"
#include "Utils/ParticleUtils.H"

#include <AMReX_Algorithm.H>
#include <AMReX_Geometry.H>
#include <AMReX_Random.H>

#include <cmath>
#include <cstdint>


/**
 * \brief This class implements a particle merging scheme wherein particles
 * are clustered in phase space and particles in the same cluster is merged
 * into two remaining particles. The scheme conserves linear momentum and
 * kinetic energy within each cluster.
 *
 * With ``resampling_algorithm_exact`` (3D, linear particle shape), the two
 * particles also keep the cluster's charge on the grid nodes, so merging
 * leaves Gauss's law exact (see ExactMerge). With
 * ``resampling_max_weight_fraction`` f, no particle of a merged cell may weigh
 * more than f times the cell's weight of the species: heavier particles are
 * split into equal copies first, and merges respect the cap.
 */
class VelocityCoincidenceThinning: public ResamplingAlgorithm {
public:

    /**
     * \brief Default constructor of the VelocityCoincidenceThinning class.
     */
    VelocityCoincidenceThinning () = default;

    /**
     * \brief Constructor of the VelocityCoincidenceThinning class
     *
     * @param[in] species_name the name of the resampled species
     */
    explicit VelocityCoincidenceThinning (const std::string& species_name);

    enum struct VelocityGridType {
        Spherical = 0,
        Cartesian = 1
    };

    /**
     * \brief A method that performs merging for the considered species.
     *
     * @param[in] geom_lev the geometry of the current refinement level
     * @param[in] pti WarpX particle iterator of the particles to resample.
     * @param[in] lev the index of the refinement level.
     * @param[in] pc a pointer to the particle container.
     */
    void operator() (
        const amrex::Geometry& geom_lev, WarpXParIter& pti,
        int lev, WarpXParticleContainer* pc) const final;

    /**
     * \brief This merging routine requires functionality to sort a GPU vector
     * based on another GPU vector's values. The heap-sort functions below were
     * obtained from https://www.geeksforgeeks.org/iterative-heap-sort/ and
     * modified for the current purpose. It achieves the same as
     * ```
     * std::sort(
     *    sorted_indices_data + cell_start, sorted_indices_data + cell_stop,
     *    [&momentum_bin_number_data](size_t i1, size_t i2) {
     *        return momentum_bin_number_data[i1] < momentum_bin_number_data[i2];
     *    }
     * );
     * ```
     * but with support for device execution.
    */
    struct HeapSort {

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void operator() (int index_array[], const int bin_array[], const int start, const int n) const
        {
            // sort index_array into a max heap structure
            for (int i = 1; i < n; i++)
            {
                auto j = i;
                // move child through heap if it is bigger than its parent
                while (j > 0 && bin_array[index_array[j+start]] > bin_array[index_array[(j - 1)/2 + start]]) {
                    // swap child and parent until branch is properly ordered
                    amrex::Swap(index_array[j+start], index_array[(j - 1)/2 + start]);
                    j = (j - 1) / 2;
                }
            }

            for (int i = n - 1; i > 0; i--)
            {
                // swap value of first (now the largest value) to the new end point
                amrex::Swap(index_array[start], index_array[i+start]);

                // remake the max heap
                int j = 0, index;
                while (j < i) {
                    index = 2 * j + 1;

                    // if left child is smaller than right child, point index variable to right child
                    if (index + 1 < i && bin_array[index_array[index+start]] < bin_array[index_array[index+1+start]]) {
                        index++;
                    }
                    // if parent is smaller than child, swap parent with child having higher value
                    if (index < i && bin_array[index_array[j+start]] < bin_array[index_array[index+start]]) {
                        amrex::Swap(index_array[j+start], index_array[index+start]);
                    }
                    j = index;
                }
            }
        }
    };

    /**
     * \brief Struct used to assign velocity space bin numbers to a given set
     * of particles.
    */
    struct VelocityBinCalculator {

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void labelOnSphericalVelocityGrid (const amrex::ParticleReal ux[],
                                           const amrex::ParticleReal uy[],
                                           const amrex::ParticleReal uz[],
                                           const int indices[],
                                           int bin_array[], int index_array[],
                                           const int cell_start, const int cell_stop ) const
        {
            for (int i = cell_start; i < cell_stop; ++i)
            {
                // get polar components of the velocity vector
                auto u_mag = std::sqrt(
                    ux[indices[i]]*ux[indices[i]] +
                    uy[indices[i]]*uy[indices[i]] +
                    uz[indices[i]]*uz[indices[i]]
                );
                auto u_theta = std::atan2(uy[indices[i]], ux[indices[i]]) + MathConst::pi;
                auto u_phi = std::acos(uz[indices[i]]/u_mag);

                const int ii = static_cast<int>(u_theta / dutheta);
                const int jj = static_cast<int>(u_phi / duphi);
                const int kk = static_cast<int>(u_mag / dur);

                bin_array[i] = ii + jj * n1 + kk * n1 * n2;
                index_array[i] = i;
            }
        }

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void labelOnCartesianVelocityGrid (const amrex::ParticleReal ux[],
                                           const amrex::ParticleReal uy[],
                                           const amrex::ParticleReal uz[],
                                           const int indices[],
                                           int bin_array[], int index_array[],
                                           const int cell_start, const int cell_stop ) const
        {
            for (int i = cell_start; i < cell_stop; ++i)
            {
                const int ii = static_cast<int>((ux[indices[i]] - ux_min) / dux);
                const int jj = static_cast<int>((uy[indices[i]] - uy_min) / duy);
                const int kk = static_cast<int>((uz[indices[i]] - uz_min) / duz);

                bin_array[i] = ii + jj * n1 + kk * n1 * n2;
                index_array[i] = i;
            }
        }

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void operator() (const amrex::ParticleReal ux[], const amrex::ParticleReal uy[],
                         const amrex::ParticleReal uz[], const int indices[],
                         int bin_array[], int index_array[],
                         const int cell_start, const int cell_stop) const
        {
            if (velocity_grid_type == VelocityGridType::Spherical) {
                labelOnSphericalVelocityGrid(
                    ux, uy, uz, indices, bin_array, index_array, cell_start,
                    cell_stop
                );
            }
            else if (velocity_grid_type == VelocityGridType::Cartesian) {
                labelOnCartesianVelocityGrid(
                    ux, uy, uz, indices, bin_array, index_array, cell_start,
                    cell_stop
                );
            }
        }

        VelocityGridType velocity_grid_type;
        int n1, n2;
        amrex::ParticleReal dur, dutheta, duphi;
        amrex::ParticleReal dux, duy, duz;
        amrex::ParticleReal ux_min, uy_min, uz_min, ux_max, uy_max;
    };

    /**
     * \brief The exact merge of one velocity cluster in one cell
     * (``resampling_algorithm_exact``; 3D, linear particle shape).
     *
     * The cluster becomes two particles, of weights rho_0 W and rho_1 W at
     * c + s_k d, that keep its charges on the cell's 8 nodes, its momentum and
     * its kinetic energy: the merge moves no charge on the grid and needs no
     * current. Linear weighting is linear in each coordinate, so the node
     * charges of particles in one cell depend only on their total weight W,
     * centroid c and central moments C_xy, C_xz, C_yz and C_xyz (positions in
     * fractions of the cell). The pair keeps them with d_x d_y = C_xy,
     * d_x d_z = C_xz, d_y d_z = C_yz and the weight split set by C_xyz. It
     * exists when C_xy C_xz C_yz > 0 and both points lie in the cell. The
     * momenta U + a e and U - (rho_0 / rho_1) a e keep the cluster's momentum,
     * and both have the speed whose kinetic energy is the cluster's mean, which
     * keeps the energy (relativistically too) and gives the heavier particle
     * as much energy per weight as the lighter.
     *
     * If the whole cluster has no exact pair, any triple among its first 32
     * members that has one merges 3 -> 2 (at most 64 tries); otherwise the
     * cluster waits for the next resampling. A pair whose heavier particle
     * would weigh more than the cell's cap does not count.
     */
    struct ExactMerge {

        // A cluster's total weight, mean momentum per mass, the |u|^2 of its
        // mean kinetic energy, centroid (fractions of the cell), central cross
        // and triple moments, and whether every member lies in the cell.
        struct Cluster {
            double W, U[3], us2, c[3], cxy, cxz, cyz, cxyz;
            bool inside;
        };

        // An exact pair: weight fractions, positions (fractions of the cell),
        // the kick's length a and the cosine of the kick direction e with U.
        struct Pair {
            double rho[2], r[2][3], a, cosine;
        };

        /** Index in the tile box of the cell that holds position pos along d,
         *  as ParticleUtils::findParticlesInEachCell bins it. */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        int cellIndex (amrex::ParticleReal pos, int d) const
        {
            return amrex::Clamp(static_cast<int>((pos - plo[d]) * dxi[d] - lo[d]), 0, nbox[d] - 1);
        }

        /** Fraction of the cell ui of position pos along d, computed as the
         *  binning does: (pos - plo) dxi - lo lies in [ui, ui + 1), so
         *  subtracting ui is exact. */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        double fraction (amrex::ParticleReal pos, int d, const int ui[3]) const
        {
            return static_cast<double>((pos - plo[d]) * dxi[d] - lo[d]) - ui[d];
        }

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        amrex::ParticleReal position (double r, int d, const int ui[3]) const
        {
            return static_cast<amrex::ParticleReal>(plo[d] + (lo[d] + ui[d] + r) * dx[d]);
        }

        /** Moments of the cluster member(0), ..., member(n - 1), summed about
         *  the first member (no cancellation). */
        template <typename Member>
        AMREX_GPU_HOST_DEVICE
        Cluster moments (Member const& member, int n, const int ui[3]) const
        {
            const int p0 = member(0);
            const double ref[3] = {fraction(x[p0], 0, ui), fraction(y[p0], 1, ui),
                                   fraction(z[p0], 2, ui)};
            double W = 0, K = 0, P[3] = {0, 0, 0}, R[3] = {0, 0, 0};
            double sxy = 0, sxz = 0, syz = 0, sxyz = 0;
            bool inside = true;
            for (int k = 0; k < n; ++k) {
                const int p = member(k);
                const double wk = w[p];
                const double f[3] = {fraction(x[p], 0, ui), fraction(y[p], 1, ui),
                                     fraction(z[p], 2, ui)};
                const double r[3] = {f[0] - ref[0], f[1] - ref[1], f[2] - ref[2]};
                W += wk;
                K += wk * Algorithms::KineticEnergy<double>(
                    ux[p], uy[p], uz[p], static_cast<amrex::ParticleReal>(mass));
                P[0] += wk * ux[p];
                P[1] += wk * uy[p];
                P[2] += wk * uz[p];
                for (int a = 0; a < 3; ++a) {
                    R[a] += wk * r[a];
                    inside = inside && f[a] >= 0.0 && f[a] <= 1.0;
                }
                sxy += wk * r[0] * r[1];
                sxz += wk * r[0] * r[2];
                syz += wk * r[1] * r[2];
                sxyz += wk * r[0] * r[1] * r[2];
            }
            Cluster g;
            g.W = W;
            g.inside = inside;
            const double kbar = K / W;
            g.us2 = (kbar / mass) * (kbar / (mass * c2) + 2.0);
            const double m[3] = {R[0] / W, R[1] / W, R[2] / W};
            for (int a = 0; a < 3; ++a) {
                g.U[a] = P[a] / W;
                g.c[a] = ref[a] + m[a];
            }
            g.cxy = sxy / W - m[0] * m[1];
            g.cxz = sxz / W - m[0] * m[2];
            g.cyz = syz / W - m[1] * m[2];
            g.cxyz = sxyz / W - m[0] * syz / W - m[1] * sxz / W - m[2] * sxy / W
                + 2.0 * m[0] * m[1] * m[2];
            return g;
        }

        /** The exact pair of cluster g, if it exists. Both survivors have the
         *  speed u* of the mean kinetic energy: a^2 = (u*^2 - U^2) rho_1 / rho_0
         *  and e.U = -a (1 - rho_0 / rho_1) / 2, which needs |e.U| <= |U|. */
        AMREX_GPU_HOST_DEVICE
        static bool exactPair (Cluster const& g, Pair& e)
        {
            if (!(g.inside && g.W > 0.0 && g.cxy * g.cxz * g.cyz > 0.0)) { return false; }
            double d[3];
            d[0] = std::sqrt(g.cxy * g.cxz / g.cyz);
            d[1] = g.cxy / d[0];
            d[2] = g.cxz / d[0];
            const double gam = g.cxyz / (d[0] * d[1] * d[2]);
            e.rho[0] = 0.5 * (1.0 - gam / std::sqrt(gam * gam + 4.0));
            e.rho[1] = 1.0 - e.rho[0];
            if (!(e.rho[0] > 0.0 && e.rho[1] > 0.0)) { return false; }
            const double s[2] = {std::sqrt(e.rho[1] / e.rho[0]), -std::sqrt(e.rho[0] / e.rho[1])};
            for (int k = 0; k < 2; ++k) {
                for (int a = 0; a < 3; ++a) {
                    const double r = g.c[a] + s[k] * d[a];
                    if (!(r >= 0.0 && r < 1.0)) { return false; }
                    e.r[k][a] = r;
                }
            }
            const double U2 = g.U[0] * g.U[0] + g.U[1] * g.U[1] + g.U[2] * g.U[2];
            const double q = e.rho[0] / e.rho[1];
            e.a = std::sqrt(amrex::max(g.us2 - U2, 0.0) / q);
            const double along = -0.5 * e.a * (1.0 - q);
            if (!(along * along <= U2)) { return false; }
            e.cosine = U2 > 0.0 ? along / std::sqrt(U2) : 0.0;
            return true;
        }

        /** Particles s0 and s1 become the pair e of cluster g: the kick e makes
         *  its angle with U and has a random azimuth about it. */
        AMREX_GPU_HOST_DEVICE
        void placePair (int s0, int s1, Cluster const& g, Pair const& e, const int ui[3],
                        amrex::RandomEngine const& engine) const
        {
            const double U2 = g.U[0] * g.U[0] + g.U[1] * g.U[1] + g.U[2] * g.U[2];
            double n[3] = {0.0, 0.0, 1.0};
            if (U2 > 0.0) {
                for (int k = 0; k < 3; ++k) { n[k] = g.U[k] / std::sqrt(U2); }
            }
            const double h[3] = {std::abs(n[0]) < 0.9 ? 1.0 : 0.0,
                                 std::abs(n[0]) < 0.9 ? 0.0 : 1.0, 0.0};
            double e1[3] = {n[1] * h[2] - n[2] * h[1], n[2] * h[0] - n[0] * h[2],
                            n[0] * h[1] - n[1] * h[0]};
            const double l1 = std::sqrt(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]);
            for (int k = 0; k < 3; ++k) { e1[k] /= l1; }
            const double e2[3] = {n[1] * e1[2] - n[2] * e1[1], n[2] * e1[0] - n[0] * e1[2],
                                  n[0] * e1[1] - n[1] * e1[0]};
            const double psi = 2.0 * MathConst::pi * amrex::Random(engine);
            const double sn = std::sqrt(amrex::max(1.0 - e.cosine * e.cosine, 0.0));
            double dir[3];
            for (int k = 0; k < 3; ++k) {
                dir[k] = e.cosine * n[k] + sn * (std::cos(psi) * e1[k] + std::sin(psi) * e2[k]);
            }
            const int sv[2] = {s0, s1};
            const double amp[2] = {e.a, -(e.rho[0] / e.rho[1]) * e.a};
            for (int k = 0; k < 2; ++k) {
                const int p = sv[k];
                ux[p] = static_cast<amrex::ParticleReal>(g.U[0] + amp[k] * dir[0]);
                uy[p] = static_cast<amrex::ParticleReal>(g.U[1] + amp[k] * dir[1]);
                uz[p] = static_cast<amrex::ParticleReal>(g.U[2] + amp[k] * dir[2]);
                w[p] = static_cast<amrex::ParticleReal>(e.rho[k] * g.W);
                x[p] = position(e.r[k][0], 0, ui);
                y[p] = position(e.r[k][1], 1, ui);
                z[p] = position(e.r[k][2], 2, ui);
            }
        }

        /** Merges the cluster member(0), ..., member(n - 1) of cell ui exactly,
         *  with no particle heavier than cap. */
        template <typename Member>
        AMREX_GPU_HOST_DEVICE
        void operator() (Member const& member, int n, const int ui[3], double cap,
                         amrex::RandomEngine const& engine) const
        {
            Pair e;
            auto fits = [&] (Cluster const& h) {
                return exactPair(h, e) && amrex::max(e.rho[0], e.rho[1]) * h.W <= cap;
            };
            const Cluster g = moments(member, n, ui);
            if (fits(g)) {
                placePair(member(n - 1), member(n - 2), g, e, ui, engine);
                for (int k = 0; k < n - 2; ++k) {
                    idcpu[member(k)] = amrex::ParticleIdCpus::Invalid;
                }
                return;
            }
            const int nm = amrex::min(n, 32);
            std::uint32_t avail = nm == 32 ? 0xFFFFFFFFu : (1u << nm) - 1u;
            int tries = 0;
            for (int i = 0; i < nm && tries < 64; ++i) {
                for (int j = i + 1; j < nm && tries < 64 && ((avail >> i) & 1u); ++j) {
                    for (int k = j + 1; k < nm && tries < 64 && ((avail >> i) & 1u)
                             && ((avail >> j) & 1u); ++k) {
                        if (!((avail >> k) & 1u)) { continue; }
                        ++tries;
                        const int t3[3] = {member(i), member(j), member(k)};
                        const Cluster h = moments([&] (int q) { return t3[q]; }, 3, ui);
                        if (fits(h)) {
                            placePair(t3[0], t3[1], h, e, ui, engine);
                            idcpu[t3[2]] = amrex::ParticleIdCpus::Invalid;
                            avail &= ~((1u << i) | (1u << j) | (1u << k));
                        }
                    }
                }
            }
        }

        amrex::ParticleReal *x, *y, *z, *ux, *uy, *uz, *w;
        std::uint64_t *idcpu;
        amrex::GpuArray<amrex::Real, 3> plo, dx, dxi;
        int lo[3], nbox[3];  // the tile box's lower corner and size, in cells
        double mass, c2;
    };

private:
    VelocityGridType m_velocity_grid_type;

    int m_min_ppc = 1;
    int m_ntheta, m_nphi;
    amrex::ParticleReal m_delta_ur;
    amrex::Vector<amrex::ParticleReal> m_delta_u;
    amrex::ParticleReal m_cluster_weight = std::numeric_limits<amrex::ParticleReal>::max();
    bool m_exact = false;
    amrex::ParticleReal m_max_weight_fraction = 0;
};
#endif // WARPX_VELOCITY_COINCIDENCE_THINNING_H_
