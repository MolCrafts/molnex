#!/usr/bin/env bash
# Build from an unmodified LAMMPS 22 Jul 2025 Update 4 source tree.
set -euo pipefail
src=$(realpath "$1")
mpi=$(realpath "$2")
dest=$(realpath -m "$3")
jobs=$4
test ! -e "$dest"
test -f "$mpi/include/mpi.h" && test -f "$mpi/lib/libmpi.so.12"
test -f "$src/version.h"
grep -Fqx '#define LAMMPS_VERSION "22 Jul 2025"' "$src/version.h"
grep -Fqx '#define LAMMPS_UPDATE "Update 4"' "$src/version.h"
mkdir -p "$dest"
cp -a "$src" "$dest/src"
cd "$dest/src"
sed -E -e 's@^CCFLAGS[[:space:]]*=.*@CCFLAGS = -O3 -march=native -std=c++17 -ffp-contract=off@' \
    -e 's@^LINKFLAGS[[:space:]]*=.*@LINKFLAGS = -O3@' \
    -e "s@^MPI_INC[[:space:]]*=.*@MPI_INC = -I$mpi/include@" \
    -e "s@^MPI_PATH[[:space:]]*=.*@MPI_PATH = -L$mpi/lib -Wl,-rpath,$mpi/lib@" \
    -e 's@^MPI_LIB[[:space:]]*=.*@MPI_LIB = -lmpi@' \
    -e 's@^FFT_INC[[:space:]]*=.*@FFT_INC = -DFFT_FFTW3@' \
    -e 's@^FFT_LIB[[:space:]]*=.*@FFT_LIB = -lfftw3@' \
    MAKE/Makefile.serial > MAKE/MINE/Makefile.mnxmpi
grep -E '^(CC|CCFLAGS|LINKFLAGS|MPI_|FFT_)' MAKE/MINE/Makefile.mnxmpi
for pkg in molecule kspace rigid amoeba; do make "yes-$pkg"; done
make package-status > ../packages.txt
for pkg in MOLECULE KSPACE RIGID AMOEBA; do
    for f in "$src/$pkg"/*.cpp "$src/$pkg"/*.h; do
        if test -f "${f##*/}"; then cmp "${f##*/}" "$f"; fi
    done
done
make -j"$jobs" mnxmpi
sha256sum ./*.cpp ./*.h > ../source.sha256
cd ..
./src/lmp_mnxmpi -h > engine.txt
grep -E 'MPI v|FFT (engine|library|precision)' engine.txt
ldd ./src/lmp_mnxmpi > linkage.txt
grep -F 'FFT library = FFTW3' engine.txt
grep -F 'libmpi.so.12' linkage.txt
grep -F 'libfftw3.so.3' linkage.txt
sha256sum ./src/lmp_mnxmpi ./src/MAKE/MINE/Makefile.mnxmpi ./source.sha256 ./engine.txt
