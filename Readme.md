# QuantumInteract Engine
### Real-Time Electronic Structure Solver & GPU Volume Renderer

![C++](https://img.shields.io/badge/C++-17-blue.svg) ![Metal](https://img.shields.io/badge/Graphics-Metal-orange.svg) ![Eigen](https://img.shields.io/badge/Math-Eigen-red.svg) ![Platform](https://img.shields.io/badge/Platform-macOS-lightgrey.svg)

**QuantumInteract** is a high-performance quantum chemistry playground that combines rigorous molecular electronic structure theory with modern GPU-accelerated visualization. It enables users to build molecules atom-by-atom and solve for their electronic state in real-time using Hartree-Fock or Density Functional Theory, visualizing the resulting wavefunctions through 3D volume raymarching.

## 🚀 Key Features

### ⚛️ Quantum Physics & Solvers
*   **SCF Methods:** Supports Unrestricted Hartree-Fock (UHF) and Density Functional Theory (DFT) with LDA (Slater Exchange + VWN Correlation).
*   **Basis Sets:** Includes minimal **STO-3G** and split-valence **6-31G** sets.
*   **Higher Angular Momentum:** Native support for **Spherical D-Orbitals** (Pure 5-set) and Cartesian D-Orbitals (6-set) with automated transformation.
*   **Acceleration:** 
    *   **DIIS (Direct Inversion in the Iterative Subspace):** Significantly accelerates convergence of the Fock matrix.
    *   **Schwarz Screening:** $O(N^2)$ screening of four-center Two-Electron Repulsion Integrals (ERIs).
    *   **RI-J (Resolution of Identity):** Density fitting for the Coulomb (J) matrix using auxiliary basis sets.
*   **Numerical Integration:** Advanced **Becke Fuzzy-Voronoi partitioning** combined with **Lebedev-Laikov angular grids** for DFT exchange-correlation evaluation.

### 🎮 Real-Time Visualization
*   **GPU Voxelization:** A Metal compute kernel transforms analytical Gaussian basis functions into a high-resolution 3D voxel grid ($512^3$).
*   **Volume Raymarching:** Real-time rendering of:
    *   **Molecular Orbitals (MO):** View specific wavefunctions with phase-coded coloring (Cyan/Magenta).
    *   **Total Electron Density:** Visualize the physical "shape" of the molecule.
    *   **Atomic Orbitals (AO):** Inspect individual basis functions in situ.
*   **Performance:** Implements a dual-pass renderer with low-res raymarching upscaled to full resolution, maintaining high framerates even during complex SCF iterations.

---

## 🛠 Technical Architecture

### The Solver Pipeline
1.  **Integral Assembly:** Analytical calculation of Overlap ($S$), Kinetic ($T$), and Nuclear Attraction ($V$) matrices using McMurchie-Davidson recursion.
2.  **Initial Guess:** Fast Extended Hückel Theory (EHT) calculation to seed the Density Matrix.
3.  **SCF Loop:**
    *   Construct Fock/KS matrix ($F = H_{core} + J + K + V_{xc}$).
    *   Apply **DIIS** extrapolation to the Fock history.
    *   Diagonalize using Eigen's `SelfAdjointEigenSolver`.
    *   Update Density Matrix with damping or DIIS coefficients.
4.  **Convergence:** Monitored via $\Delta E$ and density RMSD.

### Graphics Pipeline
*   **Compute:** The `voxelize_comp` kernel evaluates the contracted Gaussians $ \phi(\mathbf{r}) = \sum d_i e^{-\alpha r^2} \times Y_{lm}(\theta, \phi) $ across the grid.
*   **Fragment:** The `fragment_main` shader performs a front-to-back alpha-composited raymarch. It includes a **dynamic clipping plane** to allow interior inspection of high-density regions.

---

## 📦 Requirements & Building

### Dependencies
*   **macOS:** Core graphics are built on the **Metal API**.
*   **GLFW:** Windowing and input handling.
*   **Eigen 3:** Linear algebra and generalized eigensolvers.
*   **ImGui:** Real-time UI controls.
*   **SIMD:** Uses Apple's `simd/simd.h` for math interop between C++ and Metal.

### Build Instructions
1. Clone the repository.
2. Ensure GLFW and Eigen are in your include paths (e.g., via Homebrew: `brew install glfw eigen`).
3. Compile the Metal shaders:
   ```bash
   xcrun -sdk macosx metal -c Shaders.metal -o Shaders.air
   xcrun -sdk macosx metallib Shaders.air -o default.metallib
   ```
4. Compile the C++/Objective-C++ source. (Ensure `.mm` files are treated as Objective-C++ to enable Metal interop).

---

## 🕹 Usage

1.  **Build a Molecule:** Use the "Camera & Scene" header to add Atoms (H, C, O, Kr).
2.  **Select Theory:** Toggle between **EHT** (instant) and **SCF** (accurate).
3.  **Choose View Mode:**
    *   **Density:** Shows the overall electronic cloud.
    *   **MO:** Cycle through the orbital energy levels to see bonding/anti-bonding patterns.
4.  **Manipulate Geometry:** Select an atom and use `W/A/S/D/Q/E` to move it. If **Auto-Solve** is enabled, the electronic structure will re-converge as you move the atom.
5.  **Clipping:** Enable the clipping plane to cut through the density and see the underlying orbital structure near the nuclei.

---

## 📚 Mathematical Notes

The engine solves the Roothaan-Hall equations:
$$ \mathbf{F}\mathbf{C} = \mathbf{S}\mathbf{C}\mathbf{\epsilon} $$

For DFT, the Exchange-Correlation potential $V_{xc}$ is integrated numerically:
$$ V_{xc, \mu\nu} = \sum_{p} w_p \cdot v_{xc}(\rho(\mathbf{r}_p)) \cdot \phi_\mu(\mathbf{r}_p)\phi_\nu(\mathbf{r}_p) $$
where $w_p$ are the Becke-partitioned weights.

The ERI ($ij|kl$) calculations utilize **Schwarz Inequality screening**:
$$ |(ij|kl)| \leq \sqrt{(ij|ij)} \sqrt{(kl|kl)} $$
This bypasses millions of negligible integrals, keeping the engine interactive.

---