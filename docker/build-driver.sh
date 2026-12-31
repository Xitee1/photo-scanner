#!/bin/sh
# Builds the "epkowa" SANE backend from Epson's iscan sources (GPL).
set -eu

ISCAN_URL="https://sourceforge.net/projects/fabiololix-os-archive/files/src/iscan_2.30.4-2.tar.gz"
ISCAN_SHA256="597b9913de42d7a27f95bc82e533cbe778121ba13e3a03bc037f8d09a43447d5"
LIBDIR="/usr/lib/x86_64-linux-gnu"

fetch() {
    curl -fsSL --retry 3 -o "$3" "$1"
    echo "$2  $3" | sha256sum -c -
}

mkdir -p /build/work /out
cd /build/work

fetch "$ISCAN_URL" "$ISCAN_SHA256" iscan.tar.gz
tar -xzf iscan.tar.gz
cd iscan-2.30.4
patch -p1 -i /build/docker/epkowa.patch
cp /build/docker/v330.h backend/
ln -s libesmod-x86_64.c2.so non-free/libesmod-x86_64.so

# Only the backend is needed. The GTK variables keep configure from looking
# for GTK 2, which is used by Epson's own user interface only.
export CFLAGS="-O2 -std=gnu89" LDFLAGS="-ldl -lpng16" GTK_CFLAGS=" " GTK_LIBS=" "
./configure --prefix=/usr --libdir="$LIBDIR" --sysconfdir=/etc --localstatedir=/var \
    --enable-dependency-reduction --disable-frontend --disable-gimp
make -j"$(nproc)"

mkdir -p "/out$LIBDIR/sane"
cp -a backend/.libs/libsane-epkowa.so* "/out$LIBDIR/sane/"
cc -shared -fPIC -O2 /build/docker/scanner-usb.c -o "/out$LIBDIR/libscanner-usb.so" -lusb-1.0 -ldl

# Epson's plugin and firmware must not be distributed. The app downloads them to this folder.
PLUGIN_DIR="/config/epson"
mkdir -p /out/etc/sane.d/dll.d /out/var/lib/iscan /out/usr/share/doc/iscan
echo usb > /out/etc/sane.d/epkowa.conf
echo epkowa > /out/etc/sane.d/dll.d/epkowa
echo "interpreter usb 0x04b8 0x0142 $PLUGIN_DIR/libesci-interpreter-perfection-v330 $PLUGIN_DIR/esfwad.bin" \
    > /out/var/lib/iscan/interpreter
ln -s "$PLUGIN_DIR/iscan-data" /out/usr/share/iscan-data
# The plugin looks for the firmware only here, whenever the scanner was switched on.
mkdir -p /out/usr/share/esci
ln -s "$PLUGIN_DIR/esfwad.bin" /out/usr/share/esci/esfwad.bin
cp COPYING /out/usr/share/doc/iscan/
