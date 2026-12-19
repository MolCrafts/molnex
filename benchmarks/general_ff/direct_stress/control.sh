#!/usr/bin/env bash
# Build the unmodified binary first. Keep all objects outside the original tree.
set -euo pipefail
src=$(realpath "$1")
mpi=$(realpath "$2")
dest=$(realpath -m "$3")
test ! -e "$dest"
test "$(sha256sum "$src/amoeba_polar.cpp" | cut -c1-64)" = c032283107a658c3d57015498c00de684f69630f2c44a3df5af9ff79d2c9e125
cmp "$src/amoeba_polar.cpp" "$src/AMOEBA/amoeba_polar.cpp"
mkdir -p "$dest/work"
cp -a "$src/fmt" "$src/nlohmann" "$dest/"
cp "$src/"*.h "$src/amoeba_polar.cpp" "$dest/"
cd "$dest/work"
cp "$src/Obj_mnxmpi/main.o" "$src/liblammps_mnxmpi.a" .
build_virial_comparison() {
    g++ -O3 -march=native -std=c++17 -ffp-contract=off -DLAMMPS_GZIP -DLAMMPS_MEMALIGN=64 \
        -I"$mpi/include" -DFFT_FFTW3 -c ../amoeba_polar.cpp
    ar -rc liblammps_mnxmpi.a amoeba_polar.o
    g++ -O3 main.o -L"$mpi/lib" -Wl,-rpath,"$mpi/lib" -L. -llammps_mnxmpi \
        -lmpi -lfftw3 -ldl -o "../$1"
}
build_virial_comparison duplicate
cmp amoeba_polar.o "$src/Obj_mnxmpi/amoeba_polar.o"
cmp ../duplicate "$src/lmp_mnxmpi"
sha256sum "$src/amoeba_polar.cpp" main.o "$src/liblammps_mnxmpi.a" amoeba_polar.o ../duplicate
# The second convolution contains the induced-only structure factors.
# The pinned source has six contiguous accumulators in this branch.
test "$(sed -n '2029,2034p' ../amoeba_polar.cpp | grep -Ec '^ +v(xx|yy|zz|xy|yz|xz) \+= ')" -eq 6
sed -i '2029,2034s/+=/-=/' ../amoeba_polar.cpp
build_virial_comparison direct-test
cmp "$src/lmp_mnxmpi" ../duplicate
sha256sum ../amoeba_polar.cpp amoeba_polar.o ../direct-test
