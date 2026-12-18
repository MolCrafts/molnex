#!/usr/bin/env bash
# Stage a local Ubuntu 24.04 compiler for the matching, minimal compute image.
set -euo pipefail
test -r /usr/libexec/gcc/x86_64-linux-gnu/13/cc1
dest="$(realpath "$1")"
tmp="$(mktemp -d)"
trap 'rm -rf -- "$tmp"' EXIT
home="$tmp/host"
lib="$home/usr/lib/x86_64-linux-gnu"
g=/usr/libexec/gcc/x86_64-linux-gnu/13
mkdir -p "$home/usr/bin" "$home$g" "$lib" "$home/deps" "$home/lib64"
cp -a /usr/include "$home/usr/"
cp -a /usr/lib/gcc "$home/usr/lib/"
cp -L "$g"/{cc1,cc1plus,collect2,liblto_plugin.so,lto-wrapper} "$home$g/"
cp -L /usr/bin/x86_64-linux-gnu-{gcc-13,g++-13} "$home/usr/bin/"
cp -L /usr/bin/as "$home/usr/bin/as"
cp -L /usr/bin/ld.bfd "$home/usr/bin/ld"
for libfile in $(ldd "$home/usr/bin/"* "$home$g/"* | awk '$2=="=>" && $3 ~ /^\// {print $3}' | sort -u); do
  case "$(basename "$libfile")" in
    libc.so.6|libm.so.6) ;;
    *) cp -L "$libfile" "$home/deps/" ;;
  esac
done
cp -L /usr/lib/x86_64-linux-gnu/{*crt*.o,libc.so,libm.so,libc.so.6,libc_nonshared.a,libm.so.6,libmvec.so.1,libgcc_s.so.1,libstdc++.so.6,libdl.a,libpthread.a,libpthread.so.0,librt.a,libgomp.so.1,libatomic.so.1} "$lib/"
cp -L /lib64/ld-linux-x86-64.so.2 "$home/lib64/"
ln -s usr/lib "$home/lib"
cat >"$home/cc" <<'EOF'
#!/bin/bash
set -eu
base="$(cd "$(dirname "$0")" && pwd)"
export LD_LIBRARY_PATH="$base/deps${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
case "$(basename "$0")" in
  g++|c++) compiler=g++ ;;
  *) compiler=gcc ;;
esac
exec "$base/usr/bin/x86_64-linux-gnu-$compiler-13" --sysroot="$base" -B"$base/usr/libexec/gcc/x86_64-linux-gnu/13/" -B"$base/usr/lib/gcc/x86_64-linux-gnu/13/" -B"$base/usr/bin/" -B"$base/usr/lib/x86_64-linux-gnu/" "$@"
EOF
chmod +x "$home/cc"
for name in gcc g++ c++; do ln -s cc "$home/$name"; done
echo '#include <stdint.h>
#include <math.h>
int main(void){return 0;}' | "$home/cc" -x c - -O3 -shared -fPIC -o "$tmp/test.so"
echo '#include <cstdio>
#include <cmath>
int main(){return 0;}' | "$home/g++" -x c++ - -O2 -o "$tmp/check"
"$tmp/check"
tar -C "$tmp" -cf "$dest/host.tar" host
sha256sum "$dest/host.tar"
