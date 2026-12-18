#!/usr/bin/env bash
# Reproduce the unmodified, serial stable release for the engine checks.
set -euo pipefail
cd "$1"
printf '%s  %s\n' \
  56e6670161cc0e4c5a4816a95edc80c00c9507a98445d0756b9ad8b5eb29748e release.tar.gz \
  6e2ba7a5f25957be28c2e3b6e5584ab9eaf24cfb97ba54f93597ff743af37abe pair_hbond_dreiding_morse.cpp \
  b6cd6f037d5f79776bee3bd1bc5d1a227028808252504f78cf9d5ea347492552 version.h | sha256sum --check -
src=lammps-stable_30Sep2026
if ! test -e "$src"; then
    tar --no-same-owner --no-same-permissions -xzf release.tar.gz
fi
cmp version.h "$src/src/version.h"
cmp pair_hbond_dreiding_morse.cpp "$src/src/MOLECULE/pair_hbond_dreiding_morse.cpp"
cmake -G Ninja -S "$src/cmake" -B build \
  -D BUILD_MPI=OFF -D BUILD_OMP=OFF -D BUILD_SHARED_LIBS=OFF \
  -D CMAKE_BUILD_TYPE=Release -D CMAKE_CXX_FLAGS_RELEASE="-O3 -march=native -ffp-contract=off -DNDEBUG" \
  -D PKG_KSPACE=ON -D FFT=FFTW3 -D FFT_FFTW_THREADS=OFF -D PKG_MOLECULE=ON -D PKG_RIGID=ON -D PKG_AMOEBA=ON
cmake --version
c++ --version
